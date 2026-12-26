"""Regression gates for gradients, sampling, checkpoint portability and split handling."""

import json

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from .data import load_split
from .fixture import build
from models.cvs import CVSConfig, ConfidenceValueSampler
from .policy import Policy, proposal, quadrants
from .run import group_backward, main, seed_all


def test_expert_sources():
    im = Image.new("L", (32, 32))
    mask = im.copy()
    mask.paste(255, (16, 16, 32, 32))
    boxes = quadrants((0, 0, 32, 32))
    q = ConfidenceValueSampler(CVSConfig(nucleus_p=0.7)).distribution(
        proposal(im, mask, boxes, 0)
    )
    assert q.tolist() == [0, 0, 0, 1, 0]
    paths = ["ACE", "ADE", "BE"]
    q = proposal(im, None, boxes, 1, paths, "A")
    assert q.tolist() == [0, 0, 0.5, 0.5, 0]
    q = proposal(im, None, boxes, 1, paths, "C")
    assert q.tolist() == [0, 0, 0, 0, 1]


def test_full_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    torch.set_num_threads(1)
    fix = tmp_path / "fixture"
    build(fix)
    data = fix / "data"
    base = fix / "base"
    run = tmp_path / "run"
    ev = tmp_path / "eval"

    def cli(*args):
        monkeypatch.setattr("sys.argv", ["repro", *map(str, args)])
        main()

    rows = load_split(data, "train")
    policy = Policy(base, "cpu", 3136, 4)
    image = Image.open(data / rows[0]["image"]).convert("RGB")
    seed_all(13)
    for guided in (False, True):
        group = []
        policy.net.zero_grad(set_to_none=True)
        for reward in (0.0, 1.0, 2.0):
            events, _, _, _ = policy.rollout(
                image, "is the image bright", None, guided, False, 1, 3, 0.9
            )
            for event in events:
                if not guided or not event.focus:
                    torch.testing.assert_close(
                        policy.log_probs(event).detach(),
                        event.behavior,
                        atol=3e-5,
                        rtol=1e-4,
                    )
            group.append((events, reward))
        group_backward(policy, group, 1.0, 0.2)
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in policy.net.parameters()
        )
    cli(
        "train",
        "--data",
        data,
        "--base",
        base,
        "--output",
        run,
        "--device",
        "cpu",
        "--warmup",
        1,
        "--length",
        3,
        "--lr",
        0.003,
        "--pixels",
        3136,
    )
    assert json.loads((run / "complete.json").read_text())["rl_updates"] == 2
    state = load_file(run / "adapter/adapter_model.safetensors")
    assert any(v.abs().max() > 0 for k, v in state.items() if "lora_B" in k)
    for dest in (ev, tmp_path / "eval2"):
        cli("eval", "--data", data, "--run", run, "--output", dest, "--device", "cpu")
        assert json.loads((dest / "metrics.json").read_text())["n"] == 3
    assert (ev / "predictions.jsonl").read_bytes() == (
        tmp_path / "eval2/predictions.jsonl"
    ).read_bytes()
    with pytest.raises(FileExistsError):
        cli("eval", "--data", data, "--run", run, "--output", ev, "--device", "cpu")
    with pytest.raises(ValueError, match="mask teacher"):
        cli(
            "train",
            "--data",
            data,
            "--base",
            base,
            "--output",
            tmp_path / "bad",
            "--teacher",
            "mask",
        )
    broken = json.loads((data / "train.json").read_text())
    broken[1]["id"] = broken[0]["id"]
    (data / "train.json").write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="Duplicate"):
        load_split(data, "train")
