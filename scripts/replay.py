"""逐帧叠加最终用于剪辑的掩码。回放与原视频按帧号一一对应。"""

from __future__ import annotations

import math
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .models import COLORS, TARGET_NAMES, TrackPoint
from .video import video_encoder, video_frames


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
    elif target == "ball":
        status = "全图检出" if chinese else "DETECTED"
    else:
        status = "已选中" if chinese else "MATCH"
    return f"{name}  {status}  ({x}, {y})"


class ReplayWriter:
    """Encode in order on a CPU thread. Only reverse ranges need a mask buffer."""

    def __init__(self, info, output, device, np, cv2):
        self.info, self.output, self.np, self.cv2 = info, output, np, cv2
        self.partial = output.with_suffix(".encoding.mp4")
        self.size = max(10, min(info.width // 24, info.height // 16, 56))
        self.line = round(1.55 * self.size)
        self.height = info.height + 3 * self.line
        path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        self.chinese = path.is_file()
        self.font = (
            ImageFont.truetype(str(path), self.size, index=2)
            if self.chinese
            else ImageFont.load_default(size=self.size)
        )
        self.codec = video_encoder(
            device, info.width + info.width % 2, self.height + self.height % 2
        )
        self.next_index = 0
        self.pending = {}
        self.tasks = deque()

    def __enter__(self):
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.info.width}x{self.height}",
            "-r",
            str(self.info.fps),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            *self.codec,
            "-g",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.partial),
        ]
        self.encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=1024 * 1024)
        self.pool = ThreadPoolExecutor(max_workers=1)
        return self

    def __exit__(self, kind, exc, tb):
        try:
            self.pool.shutdown(wait=True)
            try:
                if exc is None:
                    for task in self.tasks:
                        task.result()
            finally:
                try:
                    self.encoder.stdin.close()
                finally:
                    self.encoder.wait()
            if exc is None:
                if self.encoder.returncode or self.next_index != self.info.frame_count:
                    raise RuntimeError("追踪回放编码失败或帧数不完整。")
                self.partial.replace(self.output)
        finally:
            self.partial.unlink(missing_ok=True)

    def add(self, i, rgb, results):
        # Forward frames go straight to FFmpeg. Never hold a raw backwards prefix.
        if i != self.next_index:
            self.pending[i] = {
                t: (point, None if mask is None else self.np.packbits(mask, axis=1))
                for t, (point, mask) in results.items()
            }
            return
        if len(self.tasks) >= 6:
            self.tasks.popleft().result()
        self.tasks.append(self.pool.submit(self._draw, i, rgb, results))
        self.next_index += 1
        if self.pending:
            start = self.next_index
            while self.next_index in self.pending:
                self.next_index += 1
            frames = range(start, self.next_index)
            pending = {j: self.pending.pop(j) for j in frames}
            self.tasks.append(self.pool.submit(self._reverse, frames, pending))

    def _reverse(self, frames, pending):
        for i, rgb in video_frames(self.info, [frames], self.cv2):
            results = {}
            for target, (point, packed) in pending.pop(i).items():
                mask = None
                if packed is not None:
                    width = int(point.bbox[2] - point.bbox[0]) + 1
                    mask = self.np.unpackbits(packed, axis=1, count=width)
                results[target] = (point, mask)
            self._draw(i, rgb, results)

    def _draw(self, i, rgb, results):
        cv2, np = self.cv2, self.np
        footer = Image.new("RGB", (self.info.width, self.line * 3), (17, 25, 36))
        draw = ImageDraw.Draw(footer)
        lines = [
            (
                f"#{i} / {self.info.frame_count - 1}     {self.info.frame_time(i):.3f} s",
                (225, 234, 242),
            )
        ]
        for target in TARGET_NAMES:
            point, mask = results[target]
            color = COLORS[target] if point.visible else (255, 137, 130)
            lines.append((describe(target, point, self.chinese), color))
            if not point.visible:
                continue
            x1, y1, x2, y2 = map(int, point.bbox)
            region = rgb[y1 : y2 + 1, x1 : x2 + 1]
            mask = mask.astype(np.uint8, copy=False)
            tint = cv2.addWeighted(region, 0.65, np.full_like(region, color), 0.35, 0)
            cv2.copyTo(tint, mask, region)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(rgb, contours, -1, color, 2, cv2.LINE_AA, offset=(x1, y1))
            if target == "ball":
                center = tuple(map(round, point.center))
                radius = max(self.size, round(math.hypot(x2 - x1, y2 - y1) / 2) + 5)
                cv2.circle(rgb, center, radius, (40, 33, 13), 5, cv2.LINE_AA)
                cv2.circle(rgb, center, radius, color, 3, cv2.LINE_AA)
        for row, (text, color) in enumerate(lines):
            draw.text(
                (self.size // 2, (row + 0.5) * self.line),
                text,
                font=self.font,
                fill=color,
                anchor="lm",
            )
        self.encoder.stdin.write(memoryview(rgb))
        self.encoder.stdin.write(footer.tobytes())
