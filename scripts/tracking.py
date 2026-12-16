"""用手工标记的外观核对 SAM 3 提议的目标，不把未确认的位置当成观测。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from .models import REPO_DIR, TrackPoint

DINO_REPO = REPO_DIR / "third_party" / "dinov3"
DINO_CHECKPOINT = REPO_DIR / "checkpoints" / "dinov3_vits16.pth"


class DinoMatcher:
    def __init__(self, repo: Path, checkpoint: Path, device: str):
        import torch

        if not (repo / "dinov3").is_dir():
            raise FileNotFoundError(f"找不到 DINOv3 源码 {repo}")
        if str(repo.resolve()) not in sys.path:
            sys.path.insert(0, str(repo.resolve()))
        from dinov3.hub.backbones import dinov3_vits16

        self.model = dinov3_vits16(pretrained=False)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights)
        self.model.eval().requires_grad_(False).to(device)
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device)[:, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device)[:, None, None]
        self.templates = {}
        self.ball_colors = []

    def _features(self, rgb, observations):
        import cv2
        import numpy as np
        import torch

        crops = []
        for point, mask in observations:
            crop = region(rgb, point).copy()
            crop[~mask] = (124, 116, 104)
            crops.append(cv2.resize(crop, (224, 224)))
        pixels = (
            torch.from_numpy(np.stack(crops)).to(self.mean.device).permute(0, 3, 1, 2)
        )
        batch = (pixels / 255.0 - self.mean) / self.std
        tokens = self.model.forward_features(batch)["x_norm_clstoken"].float()
        return torch.nn.functional.normalize(tokens)

    def remember(self, rgb, observations):
        features = self._features(rgb, observations.values())
        for target, feature in zip(observations, features):
            self.templates.setdefault(target, []).append(feature)
        if "ball" in observations:
            point, mask = observations["ball"]
            self.ball_colors.append(region(rgb, point)[mask].mean(axis=0))

    def verify(self, rgb, checks):
        """One DINO forward and one host synchronization for all due candidates."""
        import torch

        features = self._features(rgb, [obs for _, obs, _ in checks])
        scores = torch.stack(
            [
                (torch.stack(self.templates[target]) @ feature).max()
                for (target, _, _), feature in zip(checks, features)
            ]
        ).tolist()
        for (target, (point, mask), strict), score in zip(checks, scores):
            point.identity_score = score
            threshold = 0.65 if strict else 0.50
            if target == "ball" and not strict and score < threshold:
                color = region(rgb, point)[mask].mean(axis=0)
                if 0.55 <= mask.mean() <= 0.92 and any(
                    abs(color - c).max() <= 45 for c in self.ball_colors
                ):
                    threshold = 0.18
            if score < threshold:
                point.visible = False


def region(rgb, point):
    x1, y1, x2, y2 = map(int, point.bbox)
    return rgb[y1 : y2 + 1, x1 : x2 + 1]


def _change(point, previous):
    """Compare shape, scale and displacement with the last accepted frame."""
    x1, y1, x2, y2 = point.bbox
    a, b, c, d = previous.bbox
    width = (x2 - x1 + 1) / (c - a + 1)
    height = (y2 - y1 + 1) / (d - b + 1)
    move = math.dist(point.center, previous.center) / max(c - a + 1, d - b + 1)
    return move, max(
        width, height, 1 / width, 1 / height, width * height, 1 / (width * height)
    )


class FrameMatcher:
    """Regular checks plus immediate verification after gaps and sudden changes."""

    def __init__(self, dino):
        self.dino = dino
        self.previous = {}
        self.last_check = {}
        self.checks = 0

    def select(self, i, rgb, player, balls, report):
        checks = []
        options = {"player": [player] if player else [], "ball": balls}
        for target, period in (("player", 10), ("ball", 5)):
            previous = self.previous.get(target)
            for observation in options[target]:
                point, _ = observation
                if point.anchored:
                    self.last_check[target] = i
                    continue
                strict = previous is None
                unusual = point.confidence < 0.55
                if previous is not None:
                    move, scale = _change(point, previous)
                    strict = move > (2.0 if target == "ball" else 0.45)
                    unusual |= (
                        scale > 1.7 or point.confidence < previous.confidence - 0.22
                    )
                due = abs(i - self.last_check.get(target, i)) >= period
                if self.dino and (strict or unusual or due or len(options[target]) > 1):
                    checks.append((target, observation, strict))
                    self.last_check[target] = i
        if checks:
            report({target for target, _, _ in checks})
            self.dino.verify(rgb, checks)
            self.checks += 1
        result = {}
        for target, observations in options.items():
            previous = self.previous.pop(target, None)
            valid = [(p, m) for p, m in observations if p.visible]
            if not valid:
                rejected = next(
                    (
                        p.identity_score
                        for p, _ in observations
                        if p.identity_score is not None
                    ),
                    None,
                )
                result[target] = (TrackPoint(i, identity_score=rejected), None)
                continue

            def rank(obs):
                point = obs[0]
                movement = min(3, _change(point, previous)[0]) if previous else 0
                return point.confidence + (point.identity_score or 0) - 0.18 * movement

            result[target] = max(valid, key=rank)
            self.previous[target] = result[target][0]
        return result
