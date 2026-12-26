"""Single-image inference with the released MedPLIB MoE and SAM-Med2D weights."""

import os
from copy import copy
from multiprocessing.connection import Connection
from pathlib import Path
import socket
import subprocess
import sys

import cv2
import numpy as np
import torch
from torch import nn


class MedPLIBModel(nn.Module):
    def __init__(self, checkpoint_path, device="cuda"):
        super().__init__()
        from deepspeed import init_distributed
        from deepspeed.moe.layer import MoE
        from model.MedPLIB import MedPLIBForCausalLM
        from model.medplib.model.language_model.medplib_moe_llama import (
            MedPLIBMoELlamaConfig,
        )
        from transformers import AutoTokenizer

        root = Path(checkpoint_path).resolve()
        self.device = torch.device(device)
        torch.cuda.set_device(self.device.index or 0)
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(
                "nccl", store=torch.distributed.HashStore(), rank=0, world_size=1
            )
        init_distributed(dist_init_required=False, auto_mpi_discovery=False)
        self.tokenizer = AutoTokenizer.from_pretrained(
            root, use_fast=False, local_files_only=True
        )
        config = MedPLIBMoELlamaConfig.from_pretrained(root)
        config.mm_vision_tower = config.vision_tower = str(
            root / "clip-vit-large-patch14-336"
        )
        seg_id = self.tokenizer.convert_tokens_to_ids("<SEG>")
        if seg_id == self.tokenizer.unk_token_id:
            raise ValueError("Checkpoint tokenizer is missing <SEG>")
        self.model, info = MedPLIBForCausalLM.from_pretrained(
            root,
            config=config,
            test_only=True,
            seg_token_idx=seg_id,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            local_files_only=True,
            output_loading_info=True,
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info[key]:
                raise ValueError(f"Incomplete MedPLIB checkpoint ({key}): {info[key]}")
        self.model.to(self.device).eval()
        for module in self.model.modules():
            if isinstance(module, MoE):
                module.set_deepspeed_parallelism()
        self.processor = self.model.get_model().get_vision_tower().image_processor

    @torch.inference_mode()
    def infer(self, image, prompt, request_seg_token=False, max_tokens=64):
        from model.medplib.conversation import conv_templates
        from model.medplib.mm_utils import tokenizer_image_token
        from model.segment_anything.utils.transforms import ResizeLongestSide

        rgb = np.asarray(image.convert("RGB"))
        sam_rgb = ResizeLongestSide(256).apply_image(rgb)
        h, w = sam_rgb.shape[:2]
        values = torch.from_numpy(sam_rgb.copy()).permute(2, 0, 1).float()
        mean = values.new_tensor([123.675, 116.28, 103.53])[:, None, None]
        std = values.new_tensor([58.395, 57.12, 57.375])[:, None, None]
        sam = values.new_zeros(3, 256, 256)
        y, x = (256 - h) // 2, (256 - w) // 2
        sam[:, y : y + h, x : x + w] = (values - mean) / std

        resized = ResizeLongestSide(336).apply_image(rgb)
        ch, cw = resized.shape[:2]
        canvas = np.empty((336, 336, 3), dtype=np.uint8)
        canvas[:] = (np.asarray(self.processor.image_mean) * 255).astype(np.uint8)
        cy, cx = (336 - ch) // 2, (336 - cw) // 2
        canvas[cy : cy + ch, cx : cx + cw] = resized
        clip = self.processor.preprocess(canvas, return_tensors="pt").pixel_values
        conv = conv_templates["v1"].copy()
        conv.append_message(conv.roles[0], "<im_start><image><im_end>\n" + prompt)
        conv.append_message(conv.roles[1], None)
        ids = tokenizer_image_token(
            conv.get_prompt(), self.tokenizer, return_tensors="pt"
        )[None].to(self.device)
        generation = copy(self.model.generation_config)
        if request_seg_token:
            # HF 4.31 uses absolute token positions. Only the task token is fixed.
            generation.forced_decoder_ids = [[ids.shape[1], self.model.seg_token_idx]]
        original = self.model.generation_config
        self.model.generation_config = generation
        try:
            output, masks = self.model.evaluate(
                clip.to(self.device, self.dtype),
                sam[None].to(self.device, self.dtype),
                ids,
                [(h, w)],
                [torch.empty(rgb.shape[:2], device="meta")],
                max_new_tokens=max_tokens,
                attention_mask=torch.ones_like(ids),
                inference_demo=True,
            )
        finally:
            self.model.generation_config = original
        tokens = output[0, ids.shape[1] :]
        text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        prob = masks[0][0].float().sigmoid().cpu().numpy() if masks else None
        if prob is not None and (
            prob.shape != rgb.shape[:2] or not np.isfinite(prob).all()
        ):
            raise ValueError("Invalid MedPLIB segmentation logits")
        return text, prob


class MedPLIBWrapper(nn.Module):
    """Keep the upstream Transformers 4.31 runtime separate from Qwen's runtime."""

    def __init__(
        self,
        checkpoint_path,
        enable_segmentation=True,
        device="cuda",
        source=None,
        runtime_python=None,
    ):
        super().__init__()
        checkpoint = Path(checkpoint_path).resolve()
        source = (
            Path(source).resolve() if source else Path(__file__).resolve().parents[1] / "third_party" / "MedPLIB-release"
        )
        self.enable_segmentation = enable_segmentation
        self.worker_args = [
            runtime_python or os.environ.get("MEDPLIB_PYTHON", sys.executable),
            str(Path(__file__).resolve()),
            str(source),
            str(checkpoint),
            str(device),
        ]
        self.process = None
        self.connection = None

    def _start(self):
        parent, child = socket.socketpair()
        try:
            self.process = subprocess.Popen(
                self.worker_args + [str(child.fileno())], pass_fds=(child.fileno(),)
            )
            self.connection = Connection(parent.detach())
        finally:
            child.close()
            parent.close()

    def infer(self, image, prompt, request_seg_token=False):
        if self.process is None:
            self._start()
        try:
            self.connection.send((image, prompt, request_seg_token))
            ok, result = self.connection.recv()
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            self.close()
            raise RuntimeError(
                "MedPLIB worker exited. See its startup or CUDA traceback."
            ) from exc
        if not ok:
            self.close()
            raise RuntimeError(result)
        return result

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            self.process.wait()
            self.process = None

    def for_image(self, image, question, segment_prompt):
        if not self.enable_segmentation:
            raise ValueError("The MedPLIB region expert requires segmentation")
        return MedPLIBImageExpert(self, image, question, segment_prompt)


class MedPLIBImageExpert:
    """Bind the query, mask, and answers to a single image for the GRN/CVS API."""

    def __init__(self, model, image, question, prompt):
        self.model = model
        self.question = question
        self.image = image
        self.segment_text, self.prob = model.infer(image, prompt)
        self.seg_token_requested = self.prob is None
        if self.seg_token_requested:
            self.segment_text, self.prob = model.infer(
                image, prompt, request_seg_token=True
            )
        if self.prob is None:
            raise ValueError(
                f"MedPLIB did not emit a segmentation token for {prompt!r}: {self.segment_text}"
            )
        # Same probability threshold as the released MedPLIB evaluation.
        self.mask = (self.prob > 0.1).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            self.mask, connectivity=8
        )
        self.regions = []
        for i in sorted(range(1, n), key=lambda j: -int(stats[j, cv2.CC_STAT_AREA])):
            x, y, w, h, area = map(int, stats[i])
            self.regions.append(
                dict(
                    bbox=[x, y, x + w, y + h],
                    pixels=area,
                    confidence=float(self.prob[labels == i].mean()),
                )
            )
        self.answer = None

    def detect_regions(self, image, prompt, max_regions):
        return {"regions": self.regions[:max_regions]}

    def analyze_region(self, image, bbox, prompt):
        crop = image.crop(bbox)
        text, _ = self.model.infer(crop, self.question)
        region = next(r for r in self.regions if r["bbox"] == bbox)
        return {
            "confidence": region["confidence"],
            "analysis": {"size": list(crop.size), "text": text},
        }

    def generate_answer(self, **state):
        if self.answer is None:
            self.answer, _ = self.model.infer(self.image, self.question)
        return self.answer


def _serve(source, checkpoint, device, fd):
    import traceback

    sys.path.insert(0, source)
    with Connection(int(fd)) as channel:
        backend = MedPLIBModel(checkpoint, device=device)
        while True:
            try:
                image, prompt, request_seg_token = channel.recv()
            except EOFError:
                torch.distributed.destroy_process_group()
                return
            try:
                result = backend.infer(
                    image, prompt, request_seg_token=request_seg_token
                )
            except Exception:
                channel.send((False, traceback.format_exc()))
            else:
                channel.send((True, result))


if __name__ == "__main__":
    _serve(*sys.argv[1:])
