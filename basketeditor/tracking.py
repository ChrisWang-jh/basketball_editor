"""用手工标记的外观核对 SAM2 提议的目标，不把未确认的位置当成观测。"""

from __future__ import annotations

import sys
from pathlib import Path

from .models import REPO_DIR

DINO_REPO = REPO_DIR / "third_party" / "dinov2"
DINO_CHECKPOINT = REPO_DIR / "checkpoints" / "dinov2_vits14_pretrain.pth"


class DinoMatcher:
    def __init__(self, repo: Path, checkpoint: Path, device: str):
        import torch

        if not checkpoint.is_file():
            raise FileNotFoundError(f"找不到 DINO 权重 {checkpoint}")
        if str(repo.resolve()) not in sys.path:
            sys.path.insert(0, str(repo.resolve()))
        if (repo / "dinov3").is_dir():
            from dinov3.hub.backbones import dinov3_vits16 as build
        elif (repo / "dinov2").is_dir():
            from dinov2.hub.backbones import dinov2_vits14 as build
        else:
            raise FileNotFoundError(f"找不到 DINO 源码 {repo}")
        self.model = build(pretrained=False)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights)
        self.model.eval().requires_grad_(False).to(device)
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device)[:, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device)[:, None, None]
        self.templates = {}
        self.ball_colors = []

    def feature(self, rgb, mask, bbox):
        import cv2
        import torch

        x1, y1, x2, y2 = map(int, bbox)
        region = slice(y1, y2 + 1), slice(x1, x2 + 1)
        crop = rgb[region].copy()
        crop[~mask[region]] = (124, 116, 104)
        crop = cv2.resize(crop, (224, 224))
        pixels = torch.from_numpy(crop).to(self.mean.device).permute(2, 0, 1)
        batch = ((pixels / 255.0 - self.mean) / self.std).unsqueeze(0)
        token = self.model.forward_features(batch)["x_norm_clstoken"].float()
        return torch.nn.functional.normalize(token)[0]

    def remember(self, target, rgb, mask, bbox):
        feature = self.feature(rgb, mask, bbox)
        self.templates.setdefault(target, []).append(feature)
        if target == "ball":
            self.ball_colors.append(rgb[mask].mean(axis=0))

    def match(self, target, rgb, mask, bbox, *, after_gap):
        import torch

        feature = self.feature(rgb, mask, bbox)
        score = (torch.stack(self.templates[target]) @ feature).max().item()
        threshold = 0.65 if after_gap else 0.50
        if target == "ball" and score < threshold:
            # Small or motion-blurred balls lose texture. Relax the DINO gate only
            # if the foreground color and silhouette still support a ball.
            x1, y1, x2, y2 = bbox
            w, h = x2 - x1 + 1, y2 - y1 + 1
            fill = mask.sum() / (w * h)
            if 0.60 <= w / h <= 1.65 and 0.55 <= fill <= 0.92:
                color = rgb[mask].mean(axis=0)
                if any(abs(color - c).max() <= 45 for c in self.ball_colors):
                    threshold = 0.30 if after_gap else 0.18
        return score, score >= threshold
