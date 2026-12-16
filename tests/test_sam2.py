from types import SimpleNamespace

import numpy as np
import pytest

from basketeditor import sam2
from basketeditor.models import VideoInfo


def test_thread_defaults_bound_loaded_libraries_and_respect_explicit_settings(
    monkeypatch,
):
    import os
    import sys

    calls = {}
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(set_num_threads=lambda n: calls.update(torch=n)),
    )
    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(setNumThreads=lambda n: calls.update(cv2=n))
    )
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(key, raising=False)
    sam2.configure_cpu_threads()
    assert calls == {"torch": 4, "cv2": 4}
    assert os.environ["OPENBLAS_NUM_THREADS"] == "4"
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    sam2.configure_cpu_threads()
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    sam2.configure_cpu_threads(2)
    assert calls == {"torch": 2, "cv2": 2}
    assert os.environ["OPENBLAS_NUM_THREADS"] == "2"
    with pytest.raises(ValueError, match="positive"):
        sam2.configure_cpu_threads(0)


def test_grouped_tracking_respects_prompts_direction_and_cuts(tmp_path):
    import cv2

    info = VideoInfo("test", 30, 10, 64, 64, 1 / 3)
    annotations = [
        {"target": name, "frame_idx": frame, "x": 20.0, "y": 20.0, "label": 1}
        for name, frame in [("player", 2), ("ball", 2), ("ball", 4), ("ball", 8)]
    ]

    class Model:
        def set_image(self, rgb):
            self.shape = rgb.shape[:2]

        def predict(self, **kwargs):
            mask = np.zeros(self.shape, bool)
            mask[16:25, 16:25] = True
            return [mask], [1.0], None

        def reset_state(self, state):
            state.clear()
            self.ids = {}

        def add_new_mask(self, state, i, oid, mask):
            self.ids[oid] = mask

        def propagate_in_video(
            self, state, start_frame_idx, max_frame_num_to_track, reverse
        ):
            runs.append(
                (tuple(self.ids), start_frame_idx, max_frame_num_to_track, reverse)
            )
            for offset in range(max_frame_num_to_track + 1):
                index = start_frame_idx + (-offset if reverse else offset)
                yield index, list(self.ids), list(self.ids.values())

    runs = []
    for i in range(info.frame_count):
        cv2.imwrite(str(tmp_path / f"{i:08d}.jpg"), np.zeros((64, 64, 3), np.uint8))
    model = Model()
    tracks = sam2._track_prompted(
        model,
        model,
        {},
        tmp_path,
        info,
        annotations,
        tmp_path / "masks",
        np,
        cv2,
        [6],
        None,
        SimpleNamespace(
            remember=lambda *args: None, match=lambda *args, **kwargs: (1.0, True)
        ),
    )
    assert runs == [
        ((1,), 2, 3, False),
        ((1, 3), 2, 2, True),
        ((3,), 2, 1, False),
        ((3,), 4, 1, False),
        ((3,), 8, 1, False),
        ((3,), 8, 2, True),
    ]
    assert set(tracks) == {"player", "ball"}
    assert all(p.visible == (i < 6) for i, p in enumerate(tracks["player"]))
    assert all(p.visible for p in tracks["ball"])
    assert [p.frame_idx for p in tracks["ball"] if p.anchored] == [2, 4, 8]


def test_ball_crop_maps_clicks_and_mask_back_to_source():
    def predict(point_coords, point_labels, **kwargs):
        assert point_coords.tolist() == [[64, 64], [74, 75]]
        assert point_labels.tolist() == [1, 0]
        mask = np.zeros((140, 139), dtype=bool)
        mask[60:69, 60:69] = True
        return [mask], [1], None

    model = SimpleNamespace(set_image=lambda im: None, predict=predict)
    points = [
        {"x": 240, "y": 110, "label": 1, "target": "ball"},
        {"x": 250, "y": 121, "label": 0, "target": "ball"},
    ]
    mask = sam2._prompt_mask(model, np.zeros((270, 480, 3), np.uint8), points, np)
    assert mask.shape == (270, 480)
    assert mask[110, 240] and not mask[121, 250]


def test_lazy_frames_match_official_normalization_and_bound_cache(tmp_path):
    torch = pytest.importorskip("torch")
    from PIL import Image

    for i in range(7):
        Image.new("RGB", (15, 10), (100 + i, 80, 50)).save(tmp_path / f"{i:08d}.jpg")
    frames = sam2.LazyVideoFrames(tmp_path, 7, 32, torch, np)
    for i in range(7):
        result = frames[i]
        assert result.shape == (3, 32, 32)
    assert len(frames.cache) == 4
    with Image.open(tmp_path / "00000006.jpg") as image:
        expected = torch.from_numpy(
            np.array(image.resize((32, 32)), dtype=np.float32) / 255
        ).permute(2, 0, 1)
    expected = (
        expected - torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    ) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    assert torch.allclose(result, expected)
    with pytest.raises(IndexError):
        frames[7]


@pytest.mark.parametrize("index", [40, 160])
def test_temporal_memory_is_bounded_in_both_directions_without_losing_anchors(index):
    anchors = {0: object(), 199: object()}
    state = {
        "output_dict_per_obj": {
            0: {
                "cond_frame_outputs": anchors.copy(),
                "non_cond_frame_outputs": dict.fromkeys(range(200)),
            }
        },
        "frames_tracked_per_obj": {0: dict.fromkeys(range(200))},
    }
    sam2._prune_state(state, index)
    bank = state["output_dict_per_obj"][0]
    assert bank["cond_frame_outputs"] == anchors
    assert set(bank["non_cond_frame_outputs"]) == set(range(index - 32, index + 33))
    assert set(state["frames_tracked_per_obj"][0]) == set(
        bank["non_cond_frame_outputs"]
    )


def test_component_uses_clicked_object_instead_of_mask_union():
    cv2 = pytest.importorskip("cv2")
    mask = np.full((100, 100), -10, dtype=np.float32)
    mask[10:15, 10:15] = 6
    mask[40:95, 40:95] = 9
    selected = sam2.select_component(mask, np, cv2, [{"x": 12, "y": 12, "label": 1}])
    result = sam2.mask_to_track_point(0, selected, np)
    assert result.bbox == (10, 10, 14, 14)


def test_empty_and_invalid_masks():
    assert not sam2.mask_to_track_point(0, np.zeros((5, 5)), np).visible
    with pytest.raises(RuntimeError):
        sam2.mask_to_track_point(0, np.zeros((2, 3, 4)), np)
