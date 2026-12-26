import json

import torch
import torch.nn as nn
from typing import List, Dict
import numpy as np
from dataclasses import dataclass


@dataclass
class CVSConfig:
    """Configuration for Confidence Value Sampler"""

    nucleus_p: float = 0.9
    max_trajectory_length: int = 4
    n_expert_trajectories: int = 6
    termination_confidence: float = 0.85
    temperature: float = 1.0


class ConfidenceValueSampler(nn.Module):
    """
    Confidence Value Sampler (CVS) for generating expert trajectories
    """

    def __init__(self, config: CVSConfig):
        super().__init__()
        if (
            not 0 < config.nucleus_p <= 1
            or config.temperature <= 0
            or min(config.max_trajectory_length, config.n_expert_trajectories) < 1
        ):
            raise ValueError("Invalid CVS sampling settings")
        self.config = config
        self.trajectory_buffer = []

    def sample_trajectories(
        self,
        grn: nn.Module,
        image_features: torch.Tensor,
        expert_model: nn.Module,
        query: str,
    ) -> List[Dict]:
        """
        Sample multiple expert trajectories using nucleus sampling

        Args:
            grn: Gaze-guided Reasoning Navigator
            image_features: Image features
            expert_model: Expert model for region analysis
            query: Input query

        Returns:
            List of expert trajectories
        """
        trajectories = []

        for i in range(self.config.n_expert_trajectories):
            # Reset GRN state for each trajectory
            grn.reset_state()
            trajectory = self._sample_single_trajectory(
                grn, image_features, expert_model, query
            )
            trajectories.append(trajectory)

        return trajectories

    def _sample_single_trajectory(
        self,
        grn: nn.Module,
        image_features: torch.Tensor,
        expert_model: nn.Module,
        query: str,
    ) -> Dict:
        """Sample a single expert trajectory"""
        trajectory = {
            "query": query,
            "steps": [],
            "final_confidence": 0.0,
            "answer": None,
        }

        for t in range(self.config.max_trajectory_length):
            # Choose before analyzing: bbox, confidence and feedback must refer to one region.
            region_id = None
            if grn.state.mode.value == "drilling" and grn.state.regions:
                weights = torch.tensor(
                    [grn.state.confidences[r["region_id"]] for r in grn.state.regions],
                    dtype=torch.float32,
                )
                if not weights.any():
                    weights = torch.ones_like(weights)
                idx, _ = self.draw(weights)
                region_id = grn.state.regions[idx]["region_id"]
            action, state = grn(
                image_features, expert_model, query, region_id=region_id
            )

            # Add step to trajectory
            step = {
                "step_idx": t,
                "action": action,
                "state": {
                    "mode": "scanning"
                    if action["action_type"] == "scan"
                    else "drilling",
                    "n_regions": len(state.regions),
                    "avg_confidence": np.mean(list(state.confidences.values()))
                    if state.confidences
                    else 0,
                },
            }
            if action["action_type"] == "drill":
                step["feedback"] = action["analysis"]
            trajectory["steps"].append(step)

            # Check termination condition
            trajectory["final_confidence"] = max(
                state.confidences.values(), default=0.0
            )
            if not state.regions or self.should_terminate(state):
                break

        # Generate answer based on final state
        trajectory["answer"] = self._generate_answer(state, expert_model)

        return trajectory

    def distribution(self, weights: torch.Tensor) -> torch.Tensor:
        """Return the normalized nucleus, including the token crossing the threshold."""
        if (
            weights.ndim != 1
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or not (weights > 0).any()
        ):
            raise ValueError("Expected finite nonnegative weights with positive mass")
        probs = (weights.float().log() / self.config.temperature).softmax(0)
        values, order = probs.sort(descending=True)
        keep = values.cumsum(0) - values < self.config.nucleus_p
        truncated = torch.zeros_like(probs)
        truncated[order[keep]] = values[keep]
        return truncated / truncated.sum()

    def draw(self, weights: torch.Tensor):
        probs = self.distribution(weights)
        selected = int(torch.multinomial(probs, 1))
        return selected, probs[selected].log()

    def should_terminate(self, state) -> bool:
        """Check if trajectory should terminate"""
        if not state.confidences:
            return False

        # Terminate if maximum confidence exceeds threshold
        max_confidence = max(state.confidences.values())
        return max_confidence >= self.config.termination_confidence

    def _generate_answer(self, state, expert_model) -> str:
        """Generate answer based on final state"""
        if not state.regions:
            return "Insufficient region evidence"

        # Find most confident region
        best_region_id = max(state.confidences.items(), key=lambda x: x[1])[0]
        best_region = state.regions[best_region_id]

        # Generate answer using expert model
        with torch.no_grad():
            answer = expert_model.generate_answer(
                regions=state.regions,
                confidences=state.confidences,
                primary_region=best_region,
            )

        return answer

    def parse_trajectories(self, trajectories: List[Dict]) -> List[Dict]:
        """
        Parse raw trajectories into structured dialog sequences

        Args:
            trajectories: List of raw trajectories

        Returns:
            List of parsed dialog sequences
        """
        parsed_trajectories = []

        for traj in trajectories:
            dialog = []

            for step in traj["steps"]:
                # Add reasoning step
                reasoning = self._format_reasoning(step)
                dialog.append({"type": "reasoning", "content": reasoning})

                # Add action step
                action = self._format_action(step["action"])
                dialog.append({"type": "action", "content": action})

                # Add feedback (if available)
                if "feedback" in step:
                    dialog.append({"type": "feedback", "content": step["feedback"]})

            # Add final answer
            dialog.append({"type": "answer", "content": traj["answer"]})

            parsed_trajectories.append(
                {
                    "query": traj["query"],
                    "dialog": dialog,
                    "final_confidence": traj["final_confidence"],
                }
            )

        return parsed_trajectories

    def _format_reasoning(self, step: Dict) -> str:
        """Format reasoning step"""
        mode = step["state"]["mode"]
        n_regions = step["state"]["n_regions"]
        avg_conf = step["state"]["avg_confidence"]

        if mode == "scanning":
            return f"<reasoning>Scanning the image for abnormal regions. Found {n_regions} potential areas of interest.</reasoning>"
        else:
            return f"<reasoning>Drilling into specific region for detailed analysis. Current average confidence: {avg_conf:.2f}</reasoning>"

    def _format_action(self, action: Dict) -> str:
        """Format action step"""
        if action["action_type"] == "scan":
            payload = {
                "name": "Gaze",
                "coordinates": [r["bbox"] for r in action["regions"]],
                "bbox_format": "xyxy",
            }
        else:
            x1, y1, x2, y2 = action["region"]["bbox"]
            payload = {
                "name": "Gaze",
                "coordinate": [x1, y1, x2 - x1, y2 - y1],
                "bbox_format": "xywh",
            }
        return f"<action>{json.dumps(payload)}</action>"
