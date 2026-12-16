"""视频读取、标注绘制和片段导出。"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path
from typing import Any

from .models import COLORS, Clip, VideoInfo

VIDEO_EXTENSIONS = {
    ".avi",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".webm",
}


def discover_videos(directory: Path) -> list[Path]:
    """递归查找目录中的视频，并按相对路径稳定排序。"""
    directory = directory.expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f"Video directory not found: {directory}")
    videos = [
        path.resolve()
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    videos.sort(key=lambda path: path.relative_to(directory).as_posix().casefold())
    if not videos:
        supported = ", ".join(sorted(VIDEO_EXTENSIONS))
        raise FileNotFoundError(
            f"No videos found below {directory}. Supported extensions: {supported}"
        )
    return videos


def read_video_info(video_path: Path, cv2: Any) -> VideoInfo:
    """读取视频元数据，不修改原始视频。"""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if (
        not math.isfinite(fps)
        or fps <= 0
        or frame_count <= 0
        or width <= 0
        or height <= 0
    ):
        raise RuntimeError(
            "Invalid video metadata; verify that OpenCV supports this codec."
        )
    return VideoInfo(
        str(video_path.resolve()), fps, frame_count, width, height, frame_count / fps
    )


def read_frame(info: VideoInfo, frame_idx: float, cv2: Any) -> Any:
    """按帧号读取单帧，用于网页中的交互式点选。"""
    frame_idx = max(0, min(info.frame_count - 1, round(frame_idx)))
    capture = cv2.VideoCapture(info.path)
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, image = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_idx}.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def draw_annotations(
    image: Any, frame_idx: int, annotations: list[dict[str, Any]], cv2: Any
) -> Any:
    """将当前帧的标注画回图像：前景点画圆，排除点画叉。"""
    result = image.copy()
    for point in annotations:
        if int(point["frame_idx"]) != int(frame_idx):
            continue
        x, y = round(float(point["x"])), round(float(point["y"]))
        color = COLORS[point["target"]]
        if "box" in point:
            x1, y1, x2, y2 = map(round, point["box"])
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            continue
        if int(point["label"]) == 1:
            cv2.circle(result, (x, y), 8, color, -1, cv2.LINE_AA)
            cv2.circle(result, (x, y), 11, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.line(result, (x - 9, y - 9), (x + 9, y + 9), color, 3, cv2.LINE_AA)
            cv2.line(result, (x - 9, y + 9), (x + 9, y - 9), color, 3, cv2.LINE_AA)
    return result


def overlay_masks(
    image: Any,
    masks: dict[str, Any],
    np: Any,
    cv2: Any,
    alpha: float = 0.35,
) -> Any:
    """以半透明颜色叠加 SAM 3 当前帧分割结果，并绘制边界。"""
    result = image.copy()
    for target in COLORS:
        mask = masks.get(target)
        if mask is None:
            continue
        mask_array = np.squeeze(np.asarray(mask)).astype(bool)
        if mask_array.ndim != 2 or mask_array.shape != result.shape[:2]:
            continue
        color = COLORS[target]
        blended = (1.0 - alpha) * image[mask_array] + alpha * np.asarray(color)
        result[mask_array] = np.clip(blended, 0, 255).astype(np.uint8)
        contours, _ = cv2.findContours(
            mask_array.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(result, contours, -1, color, 2, cv2.LINE_AA)
    return result


def draw_annotations_and_masks(
    image: Any,
    frame_idx: int,
    annotations: list[dict[str, Any]],
    masks: dict[str, Any],
    np: Any,
    cv2: Any,
) -> Any:
    """先画 SAM 3 掩码，再把正/负提示点画在最上层。"""
    return draw_annotations(
        overlay_masks(image, masks, np, cv2), frame_idx, annotations, cv2
    )


def scan_video(info: VideoInfo, cv2: Any, progress=None) -> list[int]:
    """Find shot boundaries and verify the frame count without writing JPEGs."""
    capture = cv2.VideoCapture(info.path)
    written = 0
    previous = None
    cuts = []
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            small = cv2.resize(image, (64, 36))
            histogram = cv2.calcHist(
                [cv2.cvtColor(small, cv2.COLOR_BGR2HSV)],
                [0, 1],
                None,
                [24, 16],
                [0, 180, 0, 256],
            )
            cv2.normalize(histogram, histogram)
            if previous is not None:
                difference = float(cv2.absdiff(previous[0], small).mean()) / 255
                histogram_change = cv2.compareHist(
                    previous[1], histogram, cv2.HISTCMP_BHATTACHARYYA
                )
                if difference > 0.25 and histogram_change > 0.55:
                    cuts.append(written)
            previous = small, histogram
            written += 1
            if progress and (written == 1 or written % 10 == 0):
                progress(
                    0.1 * min(1, written / info.frame_count),
                    desc=f"OpenCV 解码与切镜检测 · {written}/{info.frame_count} 帧",
                )
    finally:
        capture.release()
    if written == 0:
        raise RuntimeError("视频未解码出任何画面。")
    # Container frame counts can be estimates, especially for VFR. The subsequent
    # ffprobe timestamp check verifies the decoded count against actual frames.
    info.frame_count = written
    info.duration = written / info.fps
    return cuts


def video_frames(info, order, cv2):
    """Stream chronological ranges. For backwards reads only seek once per block."""
    cap = cv2.VideoCapture(info.path)
    next_frame = 0
    try:
        for frames in order:
            steps = range(0, len(frames), 64) if frames.step < 0 else [0]
            for offset in steps:
                block = frames[offset : offset + 64] if frames.step < 0 else frames
                if not block:
                    continue
                start = min(block[0], block[-1])
                if next_frame != start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
                    raise RuntimeError(f"无法定位第 {start} 帧")
                next_frame = start
                buffered = []
                for i in range(start, start + len(block)):
                    ok, bgr = cap.read()
                    if not ok:
                        raise RuntimeError(f"无法解码第 {i} 帧")
                    next_frame += 1
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if block.step > 0:
                        yield i, rgb
                    else:
                        buffered.append((i, rgb))
                yield from reversed(buffered)
    finally:
        cap.release()


def video_encoder(device, width, height):
    """Probe the actual output size once. FFmpeg can list NVENC without a driver."""
    software = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "6"]
    if not device.startswith("cuda"):
        return software
    gpu = device.partition(":")[2] or "0"
    # FFmpeg inherits CUDA_VISIBLE_DEVICES and uses the same logical indices.
    hardware = [
        "-c:v",
        "h264_nvenc",
        "-gpu",
        gpu,
        "-preset",
        "p3",
        "-rc",
        "vbr",
        "-cq",
        "18",
        "-b:v",
        "0",
    ]
    probe = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=size={width}x{height}",
            "-frames:v",
            "1",
            *hardware,
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
    )
    return hardware if probe.returncode == 0 else software


def read_frame_timestamps(info: VideoInfo) -> None:
    """Use presentation timestamps for exact clipping, including variable-FPS input."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe was not found. Install FFmpeg including ffprobe.")
    # Packet PTS avoids decoding the movie a third time. Reorder B-frames
    # for presentation, and use decoded timestamps for unusual containers.
    for kind, field in (
        ("packet", "pts_time"),
        ("frame", "best_effort_timestamp_time"),
    ):
        entries = f"{kind}={field}" + (",flags" if kind == "packet" else "")
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-threads",
                "12",
                "-select_streams",
                "v:0",
                "-show_entries",
                entries,
                "-of",
                "json",
                info.path,
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            if kind == "packet":
                continue
            raise RuntimeError(
                f"Could not read video timestamps: {result.stderr[-500:]}"
            )
        rows = json.loads(result.stdout).get(kind + "s", [])
        if len(rows) != info.frame_count:
            continue
        try:
            times = [float(row[field]) for row in rows]
        except (KeyError, TypeError, ValueError):
            continue
        if kind == "packet":
            if any(
                "D" in row["flags"] or "C" in row["flags"]
                for row in rows
                if "flags" in row
            ):
                continue
            times.sort()
        if all(math.isfinite(t) for t in times) and all(
            a < b for a, b in pairwise(times)
        ):
            break
    else:
        raise RuntimeError("视频时间戳缺失或不递增，请先将视频转为固定帧率后重新标注。")
    origin = times[0]
    info.frame_times = [t - origin for t in times]
    last_delta = times[-1] - times[-2] if len(times) > 1 else 1 / info.fps
    info.duration = info.frame_times[-1] + last_delta


def cut_clips(
    info: VideoInfo, clips: list[Clip], output_dir: Path, progress=None, encoder=None
) -> list[Path]:
    """根据事件时间戳，调用 FFmpeg 从原视频裁剪片段。"""
    if clips and shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg was not found. Install it and add it to PATH.")
    output_files: list[Path] = []
    for index, current in enumerate(clips, 1):
        if progress:
            progress(
                0.96 + 0.04 * (index - 1) / len(clips),
                desc=f"FFmpeg 裁剪持球片段 · 第 {index}/{len(clips)} 段",
            )
        start_time = info.frame_time(current.start_frame)
        end_time = info.frame_time(current.end_frame, end=True)
        output = output_dir / f"attack_{index:03d}.mp4"
        partial = output.with_name(f".{output.stem}.encoding.mp4")
        command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{start_time:.6f}",
            "-i",
            info.path,
            "-t",
            f"{end_time - start_time:.6f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            *(encoder or ["-c:v", "libx264"]),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(partial),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"Clip {index} export failed: {result.stderr[-500:]}")
        if not partial.is_file() or partial.stat().st_size == 0:
            raise RuntimeError(f"Clip {index} export produced an empty file")
        partial.replace(output)
        output_files.append(output)
    return output_files
