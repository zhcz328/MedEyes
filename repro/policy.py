"""A bounded scan/drill policy on the real Qwen2.5-VL model; both streams share its action space."""

from dataclasses import dataclass
import re

import numpy as np
import torch
from PIL import ImageStat
from models.grn import ExplorationMode, GazeGuidedReasoningNavigator
from models.cvs import ConfidenceValueSampler, CVSConfig
from models.region_guide import RegionGuide
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


@dataclass
class Event:
    inputs: dict
    tokens: list
    focus: bool
    behavior: torch.Tensor  # sampled-token log probabilities, detached


def quadrants(box):
    left, top, right, bottom = box
    x, y = (left + right) // 2, (top + bottom) // 2
    return [
        (left, top, x, y),
        (x, top, right, y),
        (left, y, x, bottom),
        (x, y, right, bottom),
    ]


def proposal(image, mask, boxes, depth, paths=None, prefix=""):
    if paths is not None:
        # Expert traces are never supplied at evaluation. A deviation ends the guide.
        counts = torch.zeros(5)
        for path in paths:
            if path.startswith(prefix):
                counts["ABCDE".index((path[len(prefix) :] or "E")[0])] += 1
        if not counts.any():
            counts[4] = 1
        return counts / counts.sum()
    if mask is None:
        scores = [
            ImageStat.Stat(image.crop(b).convert("L")).stddev[0] / 64 for b in boxes
        ]
    else:
        scores = [float(np.asarray(mask.crop(b)).mean()) / 255 * 5 for b in boxes]
    # Stopping gains weight when no subregion is salient or after repeated drilling.
    p = torch.softmax(torch.tensor(scores + [0.5 + depth], dtype=torch.float32), 0)
    return p


def normalized(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


class Policy:
    def __init__(self, base, device, pixels, rank, adapter=None):
        from peft import LoraConfig, PeftModel, get_peft_model

        self.device = device
        self.processor = AutoProcessor.from_pretrained(
            base,
            local_files_only=True,
            use_fast=True,
            min_pixels=28**2,
            max_pixels=pixels,
        )
        # Keep optimizer state in FP32 via PEFT's trainable adapter casting.
        dtype = (
            torch.bfloat16
            if device.startswith("cuda") and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base, dtype=dtype, attn_implementation="sdpa", local_files_only=True
        )
        if adapter is not None:
            model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
        elif rank:
            model = get_peft_model(
                model,
                LoraConfig(
                    r=rank,
                    lora_alpha=rank * 2,
                    lora_dropout=0.0,
                    target_modules=["q_proj", "v_proj"],
                    task_type="CAUSAL_LM",
                ),
            )
        self.net = model.to(
            device
        ).eval()  # no dropout between sampling and likelihood replay
        tok = self.processor.tokenizer
        ids = [tok.encode(c, add_special_tokens=False) for c in "ABCDE"]
        if any(len(i) != 1 for i in ids) or len(set(i[0] for i in ids)) != 5:
            raise ValueError("Focus actions require distinct single-token A/B/C/D/E")
        self.actions = [i[0] for i in ids]
        self.eos = tok.convert_tokens_to_ids("<|im_end|>")
        self.blocked = sorted(set(tok.all_special_ids) - {self.eos})
        self.vocab_size = len(tok)

    def prompt(self, image, box, question, focus):
        full = (0, 0, *image.size)
        views = [image] if box == full else [image, image.crop(box)]
        instruction = (
            "Pick a quadrant of the last image to zoom: A top left, B top right, C bottom left, D bottom right, E answer now. Reply with one letter."
            if focus
            else "Answer the question in a short phrase using the images. Only output the answer."
        )
        vision = "<|vision_start|><|image_pad|><|vision_end|>" * len(views)
        prompt = f"<|im_start|>user\n{vision}\n{question}\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
        return self.processor(text=[prompt], images=views, return_tensors="pt").to(
            self.device
        )

    def scores(self, inputs, tokens, focus, replay=False):
        # In replay, score each response token from its preceding causal position.
        seq = dict(inputs)
        prefix = tokens[:-1] if replay else tokens
        if prefix:
            extra = seq["input_ids"].new_tensor([prefix])
            seq["input_ids"] = torch.cat([seq["input_ids"], extra], 1)
            seq["attention_mask"] = torch.cat(
                [seq["attention_mask"], torch.ones_like(extra)], 1
            )
        logits = (
            self.net(
                **seq, use_cache=False, logits_to_keep=len(tokens) if replay else 1
            )
            .logits[0]
            .float()
        )
        if focus:
            logits = logits[:, self.actions]
        else:
            logits = logits[:, : self.vocab_size].clone()
            logits[:, self.blocked] = -torch.inf
        return logits.log_softmax(-1)

    def log_probs(self, e):
        ids = [self.actions.index(t) for t in e.tokens] if e.focus else e.tokens
        lp = self.scores(e.inputs, e.tokens, e.focus, replay=True)
        return lp.gather(1, lp.new_tensor(ids, dtype=torch.long)[:, None]).flatten()

    @torch.no_grad()
    def rollout(
        self,
        image,
        question,
        mask,
        guide,
        greedy,
        depth,
        length,
        top_p,
        paths=None,
        use_cvs=True,
    ):
        box = (0, 0, *image.size)
        trace = []
        events = []
        quality = []
        navigator = GazeGuidedReasoningNavigator(n_regions=4) if depth else None
        sampler = (
            ConfidenceValueSampler(CVSConfig(nucleus_p=top_p))
            if guide and use_cvs
            else None
        )
        confident = False
        for step in range(depth):
            if min(box[2] - box[0], box[3] - box[1]) < 2:
                break
            inputs = self.prompt(image, box, question, True)
            boxes = quadrants(box)
            if greedy:  # Evaluation must not consult the external teacher or gold.
                raw = self.scores(inputs, [], True)[0].exp()
            else:
                raw = proposal(
                    image, mask, boxes, step, paths, "".join(t["action"] for t in trace)
                )
            provider = RegionGuide(boxes, raw[:4])
            # Each chosen crop defines a new field of view that needs its own scan.
            navigator.state.mode = ExplorationMode.SCANNING
            scan, _ = navigator(image, provider, question)
            if guide and sampler is not None and confident:
                idx = 4
                behavior_lp = torch.zeros(1, device=self.device)
            elif guide and sampler is not None:
                idx, selected_lp = sampler.draw(raw)
                behavior_lp = selected_lp.to(self.device).reshape(1)
            else:
                lp = (
                    raw.to(self.device).log()
                    if guide or greedy
                    else self.scores(inputs, [], True)[0]
                )
                idx = int(lp.argmax() if greedy else torch.multinomial(lp.exp(), 1))
                behavior_lp = lp[idx : idx + 1]
            if not greedy:
                quality.append(float(raw[idx] / raw.max()))
            events.append(Event(inputs, [self.actions[idx]], True, behavior_lp))
            item = dict(
                action="ABCDE"[idx],
                box=list(box),
                scan=[r["bbox"] for r in scan["regions"]],
            )
            trace.append(item)
            if idx == 4:
                break
            drill, state = navigator(image, provider, question, region_id=idx)
            box = drill["region"]["bbox"]
            item.update(box=list(box), drill=drill["analysis"])
            confident = sampler is not None and sampler.should_terminate(state)
        inputs = self.prompt(image, box, question, False)
        tokens = []
        old = []
        for _ in range(length):
            lp = self.scores(inputs, tokens, False)[0]
            t = int(lp.argmax() if greedy else torch.multinomial(lp.exp(), 1))
            old.append(lp[t])
            tokens.append(t)
            if t == self.eos:
                break
        events.append(Event(inputs, tokens, False, torch.stack(old)))
        answer = self.processor.tokenizer.decode(
            tokens, skip_special_tokens=True
        ).strip()
        return events, answer, trace, sum(quality) / max(len(quality), 1)
