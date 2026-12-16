"""从球员和篮球的提示点直接生成持球片段。"""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Any

from .annotations import validate_annotations
from .models import REPO_DIR, TrackPoint, VideoInfo
from .replay import ReplayWriter
from .rules import possession_clips
from .sam3 import Sam3Segmenter
from .tracking import DINO_REPO
from .video import cut_clips, read_frame_timestamps, scan_video


def progress_reporter(callback=None):
    """Forward the same stage and counters to Gradio and the terminal."""
    printed = {}

    def report(fraction, desc):
        stage = desc.partition(" · ")[0]
        now = monotonic()
        if now - printed.get(stage, -1) >= 1 or fraction == 1:
            print(f"[{fraction:5.1%}] {desc}", flush=True)
            printed[stage] = now
        if callback is not None:
            callback(fraction, desc=desc)

    return report


def run_pipeline(
    info: VideoInfo,
    annotations: list[dict[str, Any]],
    segmenter: Sam3Segmenter,
    np: Any,
    cv2: Any,
    progress: Any = None,
    output_root: Path | None = None,
    dino_repo: Path = DINO_REPO,
    dino_checkpoint: Path | None = None,
) -> tuple[Path, dict[str, list[TrackPoint]], list[str]]:
    report = progress_reporter(progress)
    annotations = validate_annotations(annotations, info)
    if not segmenter.checkpoint.is_file():
        raise FileNotFoundError(f"找不到 SAM 3 权重 {segmenter.checkpoint}")
    for binary in ("ffmpeg", "ffprobe"):
        if shutil.which(binary) is None:
            raise RuntimeError(f"请先安装 {binary}。")

    started = monotonic()
    report(0, f"准备 SAM 3 与读取视频 · {Path(info.path).name} · {info.frame_count} 帧")
    with ThreadPoolExecutor(max_workers=1) as pool:
        models = pool.submit(segmenter.prepare, info.frame_count)
        scene_cuts = scan_video(info, cv2, report)
        if any(p["frame_idx"] >= info.frame_count for p in annotations):
            raise ValueError("标注帧超出实际解码的视频范围。")
        report(0.10, f"ffprobe 读取时间戳 · 已解码 {info.frame_count} 帧")
        read_frame_timestamps(info)
        report(0.11, "准备 SAM 3 多帧编码与全图检测")
        workers = models.result()
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    output_root = output_root or REPO_DIR / "outputs"
    output_dir = output_root / f"{Path(info.path).stem}_{timestamp}"
    output_dir.mkdir(parents=True)
    replay = output_dir / "debug_tracking.mp4"
    with ReplayWriter(info, replay, segmenter.device, np, cv2) as writer:
        tracks = segmenter.track(
            info,
            annotations,
            scene_cuts,
            writer,
            workers,
            report,
            dino_repo,
            dino_checkpoint,
        )
        report(0.94, f"FFmpeg 完成追踪回放 · {writer.codec[1]} · {info.frame_count} 帧")
    report(0.95, f"判断球员持球区间 · 共 {info.frame_count} 帧")
    clips = possession_clips(tracks, info, scene_cuts)
    files = cut_clips(info, clips, output_dir, report, writer.codec)
    report(
        1,
        f"处理完成 · {info.frame_count} 帧 · {len(files)} 段持球 · {monotonic() - started:.1f} 秒",
    )
    return replay, tracks, [str(path) for path in files]
