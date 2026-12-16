"""逐帧叠加最终用于剪辑的掩码。回放与原视频按帧号一一对应。"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .models import COLORS, TARGET_NAMES, TrackPoint
from .video import overlay_masks


def describe(target: str, point: TrackPoint, chinese: bool = True) -> str:
    name = TARGET_NAMES[target] if chinese else target.upper()
    if not point.visible:
        if point.identity_score is None:
            status = "未检出" if chinese else "MISSING"
        else:
            status = "未选中 · 未通过外观核验" if chinese else "REJECTED"
        return f"{name}  {status}"
    x, y = map(round, point.center)
    if point.anchored:
        status = "手动标记" if chinese else "MARK"
    else:
        status = "已选中" if chinese else "MATCH"
    return f"{name}  {status}  ({x}, {y})"


def export_replay(info, tracks, frames_dir, masks_dir, output, np, cv2, progress=None):
    width = info.width
    size = max(10, min(width // 24, info.height // 16, 56))
    line_height = round(1.55 * size)
    band = 3 * line_height
    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    chinese = font_path.is_file()
    font = (
        ImageFont.truetype(str(font_path), size, index=2)
        if chinese
        else ImageFont.load_default(size=size)
    )
    partial = output.with_suffix(".encoding.mp4")
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{info.height + band}",
        "-r",
        str(info.fps),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-threads",
        "4",
        "-g",
        "12",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for i in range(info.frame_count):
                bgr = cv2.imread(str(frames_dir / f"{i:08d}.jpg"))
                masks = {}
                for target in TARGET_NAMES:
                    if tracks[target][i].visible:
                        path = masks_dir / target / f"{i:08d}.png"
                        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                        if mask is None or mask.shape != bgr.shape[:2]:
                            raise RuntimeError(f"分割掩码损坏 {path}")
                        masks[target] = mask
                frame = overlay_masks(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), masks, np, cv2
                )
                ball = tracks["ball"][i]
                if ball.visible:
                    x1, y1, x2, y2 = ball.bbox
                    center = tuple(map(round, ball.center))
                    radius = max(size, round(math.hypot(x2 - x1, y2 - y1) / 2) + 5)
                    cv2.circle(frame, center, radius, (40, 33, 13), 5, cv2.LINE_AA)
                    cv2.circle(frame, center, radius, COLORS["ball"], 3, cv2.LINE_AA)

                footer = Image.new("RGB", (width, band), (17, 25, 36))
                draw = ImageDraw.Draw(footer)
                lines = [
                    (
                        f"#{i} / {info.frame_count - 1}     {info.frame_time(i):.3f} s",
                        (225, 234, 242),
                    )
                ]
                for target in TARGET_NAMES:
                    point = tracks[target][i]
                    color = COLORS[target] if point.visible else (255, 137, 130)
                    lines.append((describe(target, point, chinese), color))
                for row, (text, color) in enumerate(lines):
                    draw.text(
                        (size // 2, (row + 0.5) * line_height),
                        text,
                        font=font,
                        fill=color,
                        anchor="lm",
                    )
                encoder.stdin.write(frame.tobytes())
                encoder.stdin.write(footer.tobytes())
                if progress and i % 10 == 0:
                    progress(
                        0.8 + 0.15 * i / info.frame_count,
                        desc=f"生成追踪回放 · 第 {i} 帧",
                    )
        if encoder.returncode:
            raise RuntimeError("FFmpeg 生成追踪回放失败。")
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
