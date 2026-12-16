"""跨模块共享的数据模型与配置。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent

TARGET_IDS = {"player": 1, "ball": 3}
TARGET_NAMES = {"player": "球员", "ball": "篮球"}
ID_TO_TARGET = {value: key for key, value in TARGET_IDS.items()}
COLORS = {
    "player": (52, 211, 80),
    "ball": (255, 210, 50),
}


@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration: float
    frame_times: list[float] | None = None

    def frame_time(self, frame_idx: int, end: bool = False) -> float:
        index = frame_idx + int(end)
        if self.frame_times and 0 <= index < len(self.frame_times):
            return self.frame_times[index]
        return (
            min(self.duration, index / self.fps)
            if not self.frame_times
            else self.duration
        )


@dataclass
class TrackPoint:
    frame_idx: int
    bbox: tuple[float, float, float, float] | None = None
    center: tuple[float, float] | None = None
    visible: bool = False
    confidence: float = 0.0
    anchored: bool = False
    identity_score: float | None = None


@dataclass(frozen=True)
class Clip:
    """Inclusive source frame indices."""

    start_frame: int
    end_frame: int
