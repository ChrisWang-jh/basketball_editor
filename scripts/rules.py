"""用球员和篮球在同一镜头内的持续接近估计持球片段。"""

from __future__ import annotations

import math
from collections import deque
from itertools import pairwise

from .models import Clip, TrackPoint, VideoInfo

POSSESSION_DISTANCE = 0.18  # fraction of the player's bounding box height
WINDOW_SECONDS = 1 / 3
CONFIRM_SECONDS = 0.16
PRE_SECONDS = 1.0
POST_SECONDS = 1.8


def _near_player(player: TrackPoint, ball: TrackPoint) -> bool:
    if not (player.visible and player.bbox and ball.visible and ball.center):
        return False
    if min(player.confidence, ball.confidence) < 0.55:
        return False
    x, y = ball.center
    x1, y1, x2, y2 = player.bbox
    distance = math.hypot(max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2))
    return distance < POSSESSION_DISTANCE * (y2 - y1)


def possession_clips(
    tracks: dict[str, list[TrackPoint]], info: VideoInfo, scene_cuts: list[int]
) -> list[Clip]:
    """Confirm with observed frames only. Merge overlapping padding within a shot."""
    window = max(1, round(WINDOW_SECONDS * info.fps))
    required = max(1, round(CONFIRM_SECONDS * info.fps))
    pre, post = math.ceil(PRE_SECONDS * info.fps), math.ceil(POST_SECONDS * info.fps)
    clips = []
    for begin, end in pairwise([0, *scene_cuts, info.frame_count]):
        hits = deque()
        for i in range(begin, end):
            if not _near_player(tracks["player"][i], tracks["ball"][i]):
                continue
            hits.append(i)
            while hits[0] <= i - window:
                hits.popleft()
            if len(hits) < required:
                continue
            start = max(begin, hits[0] - pre)
            stop = min(end - 1, i + post)
            if clips and start <= clips[-1].end_frame:
                start = clips.pop().start_frame
            clips.append(Clip(start, stop))
    return clips
