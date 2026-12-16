"""从球员和篮球的提示点直接生成持球片段。"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from .annotations import validate_annotations
from .models import REPO_DIR, TrackPoint, VideoInfo
from .replay import export_replay
from .rules import possession_clips
from .sam2 import run_sam2_tracking
from .tracking import DINO_CHECKPOINT, DINO_REPO
from .video import cut_clips, extract_tracking_frames, read_frame_timestamps


def run_pipeline(
    info: VideoInfo,
    annotations: list[dict[str, Any]],
    checkpoint: Path,
    model_config: str,
    device: str,
    sam2_repo: Path | None,
    np: Any,
    cv2: Any,
    progress: Any = None,
    output_root: Path | None = None,
    dino_repo: Path = DINO_REPO,
    dino_checkpoint: Path = DINO_CHECKPOINT,
) -> tuple[Path, dict[str, list[TrackPoint]], list[str]]:
    info = replace(info)
    annotations = validate_annotations(annotations, info)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"找不到 SAM2 权重 {checkpoint}")
    for binary in ("ffmpeg", "ffprobe"):
        if shutil.which(binary) is None:
            raise RuntimeError(f"请先安装 {binary}。")

    if progress:
        progress(0.05, desc="读取视频")
    with tempfile.TemporaryDirectory(prefix="basketedit-") as temp:
        frames_dir = Path(temp)
        scene_cuts = extract_tracking_frames(info, frames_dir, cv2)
        if any(p["frame_idx"] >= info.frame_count for p in annotations):
            raise ValueError("标注帧超出实际解码的视频范围。")
        read_frame_timestamps(info)
        if progress:
            progress(0.15, desc="加载 SAM2 和 DINO")
        masks_dir = frames_dir / "masks"
        tracks = run_sam2_tracking(
            frames_dir,
            info,
            annotations,
            checkpoint,
            model_config,
            device,
            sam2_repo,
            np,
            masks_dir,
            cv2,
            scene_cuts,
            progress,
            dino_repo,
            dino_checkpoint,
        )
        timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        output_root = output_root or REPO_DIR / "outputs"
        output_dir = output_root / f"{Path(info.path).stem}_{timestamp}"
        output_dir.mkdir(parents=True)
        replay = output_dir / "debug_tracking.mp4"
        export_replay(info, tracks, frames_dir, masks_dir, replay, np, cv2, progress)

    if progress:
        progress(0.95, desc="裁剪持球片段")
    clips = possession_clips(tracks, info, scene_cuts)
    return replay, tracks, [str(path) for path in cut_clips(info, clips, output_dir)]
