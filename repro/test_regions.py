import json
from unittest.mock import patch

import pytest
import torch
from PIL import Image

from models import ConfidenceValueSampler, CVSConfig, GazeGuidedReasoningNavigator
from models.region_guide import RegionGuide


def test_nucleus_includes_crossing_candidate():
    cvs = ConfidenceValueSampler(CVSConfig(nucleus_p=0.75))
    actual = cvs.distribution(torch.tensor([0.60, 0.25, 0.15]))
    torch.testing.assert_close(actual, torch.tensor([0.60 / 0.85, 0.25 / 0.85, 0.0]))
    with pytest.raises(ValueError):
        cvs.distribution(torch.zeros(4))


def test_native_scan_drill_termination_and_dialog():
    im = Image.new("L", (12, 8))
    im.paste(180, (8, 0, 12, 8))
    boxes = [(0, 0, 8, 8), (8, 0, 12, 8)]
    guide = RegionGuide(boxes, [0.2, 0.7])
    grn = GazeGuidedReasoningNavigator()
    cvs = ConfidenceValueSampler(
        CVSConfig(nucleus_p=0.5, n_expert_trajectories=2, max_trajectory_length=3)
    )
    tracks = cvs.sample_trajectories(grn, im, guide, "q")
    for t in tracks:
        assert [s["action"]["action_type"] for s in t["steps"]] == [
            "scan",
            "drill",
            "scan",
        ]
        step = t["steps"][1]
        assert (
            step["action"]["region_id"] == 1
            and step["action"]["region"]["bbox"] == boxes[1]
        )
        assert step["feedback"] == dict(size=[4, 8], gray_mean=180.0)
        assert t["final_confidence"] == pytest.approx(0.7)
    dialogs = cvs.parse_trajectories(tracks)
    for step in dialogs[0]["dialog"]:
        if step["type"] == "action":
            assert json.loads(step["content"][8:-9])["name"] == "Gaze"
    for boxes_, scores in [([], []), (boxes, [0.95, 0.4])]:
        result = cvs.sample_trajectories(grn, im, RegionGuide(boxes_, scores), "q")[0]
        assert len(result["steps"]) == 1
    assert len(grn.state.confidences) == 2


def test_native_modules_reached_and_ablatable(tmp_path):
    from .fixture import build
    from .policy import Policy
    from .data import load_split

    torch.set_num_threads(1)
    build(tmp_path / "fx")
    root = tmp_path / "fx/data"
    row = load_split(root, "train")[0]
    image = Image.open(root / row["image"]).convert("RGB")
    p = Policy(tmp_path / "fx/base", "cpu", 3136, 2)
    with (
        patch.object(
            GazeGuidedReasoningNavigator,
            "forward",
            autospec=True,
            side_effect=GazeGuidedReasoningNavigator.forward,
        ) as nav,
        patch.object(
            ConfidenceValueSampler,
            "draw",
            autospec=True,
            side_effect=ConfidenceValueSampler.draw,
        ) as sampler,
    ):
        for depth, use_cvs, expect_nav, expect_cvs in [
            (2, True, True, True),
            (2, False, True, False),
            (0, True, False, False),
        ]:
            nav.reset_mock()
            sampler.reset_mock()
            p.rollout(image, "q", None, True, False, depth, 2, 0.9, use_cvs=use_cvs)
            assert nav.called == expect_nav and sampler.called == expect_cvs
        nav.reset_mock()
        sampler.reset_mock()
        p.rollout(image, "q", None, False, True, 2, 2, 0.9)
        assert nav.called and not sampler.called  # no external guide at evaluation
