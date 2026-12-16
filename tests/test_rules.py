import pytest

from basketeditor.models import Clip, TrackPoint, VideoInfo
from basketeditor.rules import possession_clips


def sample(fps, near_frames):
    info = VideoInfo("game.mp4", fps, 6 * fps, 400, 300, 6)
    player = [
        TrackPoint(i, (50, 100, 100, 200), (75, 150), True, 1)
        for i in range(info.frame_count)
    ]
    ball = [
        TrackPoint(
            i,
            center=(110 if i in near_frames else 220, 150),
            visible=True,
            confidence=1,
        )
        for i in range(info.frame_count)
    ]
    return info, {"player": player, "ball": ball}


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_only_player_and_ball_needed_and_short_gaps_do_not_duplicate_video(fps):
    info, tracks = sample(fps, range(2 * fps, 4 * fps))
    tracks["ball"][3 * fps] = TrackPoint(3 * fps)
    assert possession_clips(tracks, info, []) == [
        Clip(fps, 4 * fps - 1 + round(1.8 * fps))
    ]


def test_one_flyby_or_missing_player_is_not_possession():
    info, tracks = sample(30, range(60, 90))
    for i in range(61, 90):
        tracks["player"][i] = TrackPoint(i)
    assert possession_clips(tracks, info, []) == []


def test_cut_resets_evidence_and_stops_padding():
    info, tracks = sample(30, range(87, 93))
    assert possession_clips(tracks, info, [90]) == []
    info, tracks = sample(30, range(80, 100))
    assert possession_clips(tracks, info, [90]) == [Clip(50, 89), Clip(90, 153)]
