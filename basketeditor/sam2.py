"""SAM2 模型加载、静态帧预览和整段视频追踪。"""

from __future__ import annotations

import gc
import importlib
import os
import sys
import tempfile
from collections import OrderedDict
from contextlib import nullcontext, suppress
from itertools import pairwise
from pathlib import Path
from typing import Any

from .models import ID_TO_TARGET, TARGET_IDS, TARGET_NAMES, TrackPoint, VideoInfo
from .tracking import DINO_CHECKPOINT, DINO_REPO, DinoMatcher


def configure_cpu_threads(threads: int | None = None) -> None:
    """Bound per-process CPU work; call before NumPy/Torch imports when possible."""
    explicit = threads is not None
    threads = (
        int(os.environ.get("OMP_NUM_THREADS", "4")) if threads is None else threads
    )
    if threads < 1:
        raise ValueError("CPU threads must be positive")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if explicit or name not in os.environ:
            os.environ[name] = str(threads)
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(threads)
    if "cv2" in sys.modules:
        sys.modules["cv2"].setNumThreads(threads)


def select_device(torch: Any, requested_device: str) -> str:
    """未显式指定设备时优先使用 CUDA，其次 MPS，最后 CPU。"""
    if requested_device != "auto":
        return requested_device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(getattr(torch.backends, "mps", None), "is_available", lambda: False)():
        return "mps"
    return "cpu"


def _configure_sam2_repo(sam2_repo: Path | None) -> None:
    if sam2_repo is None:
        return
    if not sam2_repo.is_dir():
        raise FileNotFoundError(f"SAM2 repository not found: {sam2_repo}")
    repo_path = str(sam2_repo.resolve())
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)


def _load_torch(sam2_repo: Path | None) -> Any:
    _configure_sam2_repo(sam2_repo)
    try:
        configure_cpu_threads()
        torch = importlib.import_module("torch")
        configure_cpu_threads()
        return torch
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Could not import torch. See the setup instructions."
        ) from exc


def _device_scope(torch, device):
    # SAM2 also creates positional encodings on the current CUDA device.
    return torch.cuda.device(device) if device.startswith("cuda") else nullcontext()


def _autocast(torch: Any, device: str) -> Any:
    if device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dtype)
    return nullcontext()


def mask_to_track_point(frame_idx: int, mask: Any, np: Any) -> TrackPoint:
    """将 SAM2 掩码转换成规则层使用的外接框和中心点。"""
    if hasattr(mask, "detach"):
        mask = mask.detach()
    if hasattr(mask, "float"):
        mask = mask.float()
    if hasattr(mask, "cpu"):
        mask = mask.cpu()
    if hasattr(mask, "numpy"):
        mask = mask.numpy()
    array = np.squeeze(np.asarray(mask))
    if array.ndim != 2:
        raise RuntimeError(f"SAM2 returned an invalid mask shape: {array.shape}")
    y, x = np.nonzero(array > 0.0)
    if x.size < 4:
        return TrackPoint(frame_idx)
    x1, y1, x2, y2 = (
        float(x.min()),
        float(y.min()),
        float(x.max()),
        float(y.max()),
    )
    foreground_values = np.clip(array[array > 0.0], -60.0, 60.0)
    confidence = float((1.0 / (1.0 + np.exp(-foreground_values))).mean())
    return TrackPoint(
        frame_idx,
        (x1, y1, x2, y2),
        ((x1 + x2) / 2, (y1 + y2) / 2),
        True,
        confidence,
    )


def _numpy_mask(mask: Any, np: Any) -> Any:
    if hasattr(mask, "detach"):
        mask = mask.detach().float().cpu().numpy()
    return np.squeeze(np.asarray(mask))


def select_component(
    raw_mask: Any,
    np: Any,
    cv2: Any,
    points: list[dict],
    previous: TrackPoint | None = None,
) -> Any:
    """Keep a single coherent component, preferentially the one the user clicked."""
    array = _numpy_mask(raw_mask, np)
    if array.ndim != 2:
        raise RuntimeError(f"Invalid SAM2 mask dimensions: {array.shape}")
    if cv2 is None:
        return array
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        (array > 0).astype(np.uint8), 8
    )
    if count <= 1:
        return array
    positive = [p for p in points if p["label"] == 1 and "box" not in p]
    votes = {}
    for point in positive:
        x, y = round(point["x"]), round(point["y"])
        component = int(
            labels[min(y, labels.shape[0] - 1), min(x, labels.shape[1] - 1)]
        )
        if component:
            votes[component] = votes.get(component, 0) + 1
    if votes:
        chosen = max(votes, key=lambda c: (votes[c], stats[c, cv2.CC_STAT_AREA]))
    else:
        boxes = [p["box"] for p in points if "box" in p]
        reference = (
            ((boxes[-1][0] + boxes[-1][2]) / 2, (boxes[-1][1] + boxes[-1][3]) / 2)
            if boxes
            else (previous.center if previous and previous.visible else None)
        )

        def rank(component: int) -> float:
            area = float(stats[component, cv2.CC_STAT_AREA])
            if reference is None:
                return area
            distance = float(np.linalg.norm(centers[component] - np.asarray(reference)))
            return area**0.5 / (1 + distance)

        chosen = max(range(1, count), key=rank)
    return np.where(labels == chosen, array, -32.0)


class LazyVideoFrames:
    """SAM2-compatible indexed frames with a bounded CPU cache (no full-video tensor)."""

    def __init__(self, directory: Path, count: int, size: int, torch: Any, np: Any):
        self.directory, self.count, self.size = directory, count, size
        self.torch, self.np = torch, np
        self.cache: OrderedDict = OrderedDict()

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Any:
        if not 0 <= index < self.count:
            raise IndexError(index)
        if index not in self.cache:
            from PIL import Image

            with Image.open(self.directory / f"{index:08d}.jpg") as image:
                array = (
                    self.np.array(
                        image.convert("RGB").resize((self.size, self.size)),
                        dtype=self.np.float32,
                    )
                    / 255.0
                )
            tensor = self.torch.from_numpy(array).permute(2, 0, 1)
            mean = self.torch.tensor((0.485, 0.456, 0.406))[:, None, None]
            std = self.torch.tensor((0.229, 0.224, 0.225))[:, None, None]
            self.cache[index] = (tensor - mean) / std
            if len(self.cache) > 4:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]


def init_lazy_state(
    predictor: Any, frames_dir: Path, info: VideoInfo, torch: Any, np: Any
) -> Any:
    # Initialize the official state on one frame, then provide its public indexed
    # image store. Model/state initialization stays owned by the installed SAM2.
    with tempfile.TemporaryDirectory(
        prefix="sam2_init_", dir=frames_dir.parent
    ) as temp:
        (Path(temp) / "00000000.jpg").symlink_to(
            (frames_dir / "00000000.jpg").resolve()
        )
        state = predictor.init_state(
            video_path=temp, offload_video_to_cpu=True, offload_state_to_cpu=False
        )
    state["images"] = LazyVideoFrames(
        frames_dir, info.frame_count, predictor.image_size, torch, np
    )
    state["num_frames"] = info.frame_count
    return state


def _prune_state(state, frame_idx, keep=32):
    """Bound GPU temporal memory in either direction; preserve manual anchors."""
    for output in state.get("output_dict_per_obj", {}).values():
        bank = output.get("non_cond_frame_outputs", {})
        for i in list(bank):
            if abs(i - frame_idx) > keep:
                bank.pop(i)
    for bank in state.get("frames_tracked_per_obj", {}).values():
        for i in list(bank):
            if abs(i - frame_idx) > keep:
                bank.pop(i)


def _prompt_mask(predictor, rgb, points, np):
    """Use the same prompt and crop for a preview and a video anchor."""
    height, width = rgb.shape[:2]
    clicks = [p for p in points if "box" not in p]
    coords = np.asarray([[p["x"], p["y"]] for p in clicks], np.float32).reshape(-1, 2)
    labels = np.asarray([p["label"] for p in clicks], np.int32)
    boxes = [p["box"] for p in points if "box" in p]
    left, top, right, bottom = 0, 0, width, height
    if points[0]["target"] == "ball" and not boxes:
        # Give a tiny ball more encoder pixels. Include all correction clicks.
        left, top = np.maximum(0, coords.min(axis=0).astype(int) - 64)
        right, bottom = np.minimum((width, height), coords.max(axis=0).astype(int) + 65)
        coords -= (left, top)
    predictor.set_image(rgb[top:bottom, left:right])
    masks, scores, _ = predictor.predict(
        point_coords=coords if clicks else None,
        point_labels=labels if clicks else None,
        box=np.asarray(boxes[-1], np.float32) if boxes else None,
        multimask_output=len(clicks) == 1 and not boxes,
    )
    mask = np.zeros((height, width), dtype=bool)
    mask[top:bottom, left:right] = masks[int(np.argmax(scores))]
    return mask


def _track_prompted(
    predictor,
    image_predictor,
    state,
    frames_dir,
    info,
    annotations,
    masks_dir,
    np,
    cv2,
    scene_cuts,
    progress,
    matcher,
):
    def read_rgb(i):
        bgr = cv2.imread(str(frames_dir / f"{i:08d}.jpg"))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    groups = {}
    for p in annotations:
        groups.setdefault((p["target"], p["frame_idx"]), []).append(p)
    tracks = {t: [TrackPoint(i) for i in range(info.frame_count)] for t in TARGET_IDS}
    for target in tracks:
        (masks_dir / target).mkdir(parents=True, exist_ok=True)

    # Each new user click resets that object's temporal memory. Only the first
    # click in a shot runs backwards, up to the start of that shot.
    anchors = {}
    for (target, i), points in groups.items():
        if not any(p["label"] for p in points):
            continue
        rgb = read_rgb(i)
        mask = (
            select_component(
                _prompt_mask(image_predictor, rgb, points, np), np, cv2, points
            )
            > 0
        )
        point = mask_to_track_point(i, mask, np)
        if not point.visible:
            raise ValueError(f"第 {i} 帧未分割出{TARGET_NAMES[target]}，请调整标注。")
        point.anchored = True
        tracks[target][i] = point
        anchors[target, i] = mask
        matcher.remember(target, rgb, mask, point.bbox)

    runs = {}
    for begin, end in pairwise([0, *scene_cuts, info.frame_count]):
        for target in tracks:
            indices = sorted(i for t, i in anchors if t == target and begin <= i < end)
            for start, stop in pairwise([*indices, end]):
                runs.setdefault((start, stop - 1), []).append(target)
            if indices and indices[0] > begin:
                runs.setdefault((indices[0], begin), []).append(target)

    done = 0
    for (start, stop), targets in runs.items():
        predictor.reset_state(state)
        for target in targets:
            predictor.add_new_mask(
                state, start, TARGET_IDS[target], anchors[target, start]
            )
        reverse = start > stop
        for i, ids, masks in predictor.propagate_in_video(
            state,
            start_frame_idx=start,
            max_frame_num_to_track=abs(stop - start),
            reverse=reverse,
        ):
            if reverse and i == start:
                continue
            rgb = None
            for object_id, raw in zip(ids, masks):
                target = ID_TO_TARGET[int(object_id)]
                if i == start:
                    mask = anchors[target, i]
                    point = tracks[target][i]
                else:
                    previous = tracks[target][i + 1 if reverse else i - 1]
                    logits = select_component(raw, np, cv2, [], previous)
                    point = mask_to_track_point(i, logits, np)
                    mask = logits > 0
                    if point.visible:
                        if rgb is None:
                            rgb = read_rgb(i)
                        score, accepted = matcher.match(
                            target,
                            rgb,
                            mask,
                            point.bbox,
                            after_gap=not previous.visible,
                        )
                        if not accepted:
                            point = TrackPoint(i)
                        point.identity_score = score
                    tracks[target][i] = point
                done += 1
                if point.visible:
                    path = masks_dir / target / f"{i:08d}.png"
                    if not cv2.imwrite(str(path), mask.astype(np.uint8) * 255):
                        raise RuntimeError(f"写入分割结果失败 {path}")
            _prune_state(state, i)
            if progress:
                names = "、".join(TARGET_NAMES[t] for t in targets)
                progress(
                    0.15 + 0.65 * done / (info.frame_count * len(tracks)),
                    desc=f"SAM2 + DINO 追踪{names} · 第 {i} 帧 / 共 {info.frame_count} 帧",
                )
    return tracks


def run_sam2_tracking(
    frames_dir: Path,
    info: VideoInfo,
    annotations: list[dict[str, Any]],
    checkpoint: Path,
    model_config: str,
    device_setting: str,
    sam2_repo: Path | None,
    np: Any,
    masks_dir: Path,
    cv2: Any,
    scene_cuts: list[int],
    progress: Any = None,
    dino_repo: Path = DINO_REPO,
    dino_checkpoint: Path = DINO_CHECKPOINT,
) -> dict[str, list[TrackPoint]]:
    """Track only the requested targets with a single shared SAM2 model."""
    torch = _load_torch(sam2_repo)
    builder = importlib.import_module("sam2.build_sam").build_sam2_video_predictor
    image_class = importlib.import_module(
        "sam2.sam2_image_predictor"
    ).SAM2ImagePredictor
    device = select_device(torch, device_setting)
    with _device_scope(torch, device):
        matcher = DinoMatcher(dino_repo, dino_checkpoint, device)
        predictor = builder(model_config, str(checkpoint.resolve()), device=device)
    with _device_scope(torch, device), torch.inference_mode(), _autocast(torch, device):
        state = init_lazy_state(predictor, frames_dir, info, torch, np)
        return _track_prompted(
            predictor,
            image_class(predictor),
            state,
            frames_dir,
            info,
            annotations,
            masks_dir,
            np,
            cv2,
            scene_cuts,
            progress,
            matcher,
        )


class Sam2Preview:
    """懒加载并复用 SAM2 静态图像预测器。"""

    def __init__(
        self,
        checkpoint: Path,
        model_config: str,
        device_setting: str,
        sam2_repo: Path | None,
        np: Any,
    ) -> None:
        self.checkpoint = checkpoint
        self.model_config = model_config
        self.device_setting = device_setting
        self.sam2_repo = sam2_repo
        self.np = np
        self.predictor: Any = None
        self.torch: Any = None
        self.device: str | None = None

    def _ensure_predictor(self) -> tuple[Any, Any, str]:
        if self.predictor is not None:
            return self.predictor, self.torch, self.device
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"SAM2 checkpoint not found: {self.checkpoint}")
        torch = _load_torch(self.sam2_repo)
        try:
            build_sam2 = importlib.import_module("sam2.build_sam").build_sam2
            predictor_class = importlib.import_module(
                "sam2.sam2_image_predictor"
            ).SAM2ImagePredictor
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "Could not import SAM2ImagePredictor. Install the official SAM2 package."
            ) from exc
        device = select_device(torch, self.device_setting)
        try:
            with _device_scope(torch, device):
                model = build_sam2(
                    self.model_config,
                    str(self.checkpoint.resolve()),
                    device=device,
                )
                predictor = predictor_class(model)
        except Exception as exc:
            raise RuntimeError(
                f"Could not build the SAM2 image predictor. Check model config "
                f"{self.model_config!r} and checkpoint."
            ) from exc
        self.predictor, self.torch, self.device = predictor, torch, device
        return predictor, torch, device

    def release(self) -> None:
        """释放预览模型，避免与视频 predictor 同时占用显存。"""
        predictor, torch = self.predictor, self.torch
        if predictor is not None:
            with suppress(Exception):
                predictor.reset_predictor()
        self.predictor = self.torch = self.device = None
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def predict(
        self,
        frame: Any,
        frame_idx: int,
        annotations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """为当前帧有正提示点的目标生成预览掩码。"""
        current = [
            point for point in annotations if int(point["frame_idx"]) == int(frame_idx)
        ]
        if not any(int(point["label"]) == 1 for point in current):
            return {}
        predictor, torch, device = self._ensure_predictor()
        masks = {}
        with (
            _device_scope(torch, device),
            torch.inference_mode(),
            _autocast(torch, device),
        ):
            for target in TARGET_IDS:
                points = [p for p in current if p["target"] == target]
                if any(p["label"] == 1 for p in points):
                    masks[target] = _prompt_mask(predictor, frame, points, self.np)
        return masks
