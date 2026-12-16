import json
import shutil
import subprocess

import pytest

from basketeditor.models import Clip
from basketeditor.stitch import stitch_clips
from basketeditor.video import (
    cut_clips,
    read_frame_timestamps,
    read_video_info,
)

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)


def probe(path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def make_video(path, audio=False):
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=161x121:rate=15",
    ]
    if audio:
        command += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]
    command += ["-t", "1", "-c:v", "ffv1", "-pix_fmt", "bgr0", str(path)]
    subprocess.run(command, check=True, capture_output=True)


def test_exact_clip_frames_audio_and_odd_dimensions(tmp_path):
    cv2 = pytest.importorskip("cv2")
    source = tmp_path / "odd.mkv"
    make_video(source, audio=True)
    info = read_video_info(source, cv2)
    read_frame_timestamps(info)
    event = Clip(2, 6)
    clips = cut_clips(info, [event], tmp_path)
    data = probe(clips[0])
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    assert int(video["nb_frames"]) == 5
    assert video["width"] == 162 and video["height"] == 122
    assert video["pix_fmt"] == "yuv420p"
    assert any(s["codec_type"] == "audio" for s in data["streams"])
    assert not list(tmp_path.glob("*.encoding.mp4"))


def test_stitch_audio_and_silent_clips_in_order(tmp_path):
    first, second = tmp_path / "first.mkv", tmp_path / "second.mkv"
    make_video(first, True)
    make_video(second, False)
    output = stitch_clips([first, second], tmp_path)
    data = probe(output)
    assert abs(float(data["format"]["duration"]) - 2) < 0.15
    assert {s["codec_type"] for s in data["streams"]} == {"video", "audio"}
    assert output.name.startswith("stitched_")


def test_variable_frame_timestamps_control_clip_duration(tmp_path):
    cv2 = pytest.importorskip("cv2")
    source = tmp_path / "variable.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=30:duration=1",
            "-vf",
            r"setpts=if(lt(N\,10)\,N*2\,N+10)/(30*TB)",
            "-vsync",
            "vfr",
            "-c:v",
            "ffv1",
            str(source),
        ],
        check=True,
        capture_output=True,
    )
    info = read_video_info(source, cv2)
    # Container frame counts for VFR may be estimates; the pipeline reconciles them.
    info.frame_count = len(
        [
            f
            for f in json.loads(
                subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_frames",
                        "-of",
                        "json",
                        str(source),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            )["frames"]
            if f.get("media_type") == "video"
        ]
    )
    read_frame_timestamps(info)
    assert info.frame_time(5) > 5 / 30 + 0.1
    assert info.frame_time(10) > info.frame_time(5)
    assert info.frame_time(info.frame_count - 1, end=True) == info.duration


def test_replay_keeps_missing_frames_and_does_not_reuse_ball(tmp_path):
    import cv2
    import numpy as np

    from basketeditor.models import TrackPoint, VideoInfo
    from basketeditor.replay import describe, export_replay

    info = VideoInfo("test.mp4", 25, 3, 480, 200, 3 / 25)
    tracks = {t: [TrackPoint(i) for i in range(3)] for t in ("player", "ball")}
    tracks["ball"][0] = TrackPoint(0, (90, 90, 110, 110), (100, 100), True, 1, True)
    tracks["ball"][2].identity_score = 0.1
    masks = tmp_path / "masks"
    (masks / "ball").mkdir(parents=True)
    mask = np.zeros((200, 480), np.uint8)
    mask[90:111, 90:111] = 255
    cv2.imwrite(str(masks / "ball" / "00000000.png"), mask)
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i:08d}.jpg"), np.zeros_like(mask))
    path = tmp_path / "replay.mp4"
    export_replay(info, tracks, tmp_path, masks, path, np, cv2)
    cap = cv2.VideoCapture(str(path))
    try:
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        assert cap.read()[1][100, 100, 2] > 60
        for _ in range(2):
            assert cap.read()[1][:160].max() < 10
    finally:
        cap.release()
    assert "未检出" in describe("ball", tracks["ball"][1])
    assert "未通过" in describe("ball", tracks["ball"][2])
