"""SAM 3 模型加载、静态帧预览和整段视频追踪。"""

from __future__ import annotations

import os
import sys
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from typing import Any

from .encoder import Encoder, devices_for, encoded_frames
from .models import TARGET_IDS, TARGET_NAMES, TrackPoint
from .tracking import DINO_REPO, DinoMatcher, FrameMatcher, region
from .video import read_frame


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


def mask_to_track_point(frame_idx: int, mask: Any, np: Any) -> TrackPoint:
    """将 SAM 3 掩码转换成规则层使用的外接框和中心点。"""
    array = _numpy_mask(mask, np)
    if array.ndim != 2:
        raise RuntimeError(f"SAM 3 returned an invalid mask shape: {array.shape}")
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
        raise RuntimeError(f"Invalid SAM 3 mask dimensions: {array.shape}")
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


def _prune_state(state, frame_idx, keep=32):
    """Drop old per-object views and the shared tensors backing them."""
    outputs = [state["output_dict"], *state["output_dict_per_obj"].values()]
    for i in list(state["frames_already_tracked"]):
        if abs(i - frame_idx) > keep:
            state["frames_already_tracked"].pop(i)
            for output in outputs:
                output["non_cond_frame_outputs"].pop(i, None)


def _prompt_mask(predictor, rgb, points, np, cached=None):
    """Use the same prompt and crop for a preview and a video anchor."""
    height, width = rgb.shape[:2]
    clicks = [p for p in points if "box" not in p]
    coords = np.asarray([[p["x"], p["y"]] for p in clicks], np.float32).reshape(-1, 2)
    labels = np.asarray([p["label"] for p in clicks], np.int32)
    boxes = [p["box"] for p in points if "box" in p]
    left, top, right, bottom = 0, 0, width, height
    if points[0]["target"] == "ball" and not boxes:
        # A far-away exclusion click should not shrink the ball in the crop.
        positive = coords[labels == 1]
        left, top = np.maximum(0, positive.min(axis=0).astype(int) - 64)
        right, bottom = np.minimum(
            (width, height), positive.max(axis=0).astype(int) + 65
        )
        inside = ((coords >= (left, top)) & (coords < (right, bottom))).all(axis=1)
        coords, labels = coords[inside] - (left, top), labels[inside]
    if cached is None:
        predictor.set_image(rgb[top:bottom, left:right])
    else:
        # Same tensors as SAM3InteractiveImagePredictor.set_image without
        # running its image encoder a second time for a manual player click.
        fpn = cached[1]["backbone_fpn"]
        predictor._features = {
            "image_embed": fpn[-1] + predictor.model.no_mem_embed.reshape(1, -1, 1, 1),
            "high_res_feats": fpn[:-1],
        }
        predictor._orig_hw = [(height, width)]
        predictor._is_image_set = True
    box = np.asarray(boxes[-1], np.float32) if boxes else None
    positive = labels == 1
    masks, scores, logits = predictor.predict(
        point_coords=coords[positive] if positive.any() else None,
        point_labels=labels[positive] if positive.any() else None,
        box=box,
        multimask_output=positive.sum() == 1 and not boxes,
    )
    best = int(np.argmax(scores))
    selected = masks[best]
    # Refine the selected object only when an exclusion hits its foreground.
    x, y = coords[~positive].astype(int).T
    if selected[y, x].any():
        masks, _, _ = predictor.predict(
            point_coords=coords,
            point_labels=labels,
            box=box,
            mask_input=logits[best : best + 1],
            multimask_output=False,
        )
        selected = masks[0]
    mask = np.zeros((height, width), dtype=bool)
    mask[top:bottom, left:right] = selected
    return mask


class Sam3Segmenter:
    """Share SAM 3 weights across UI callbacks. Each video gets a fresh state."""

    def __init__(self, checkpoint: Path, device: str, np: Any, cv2: Any):
        self.checkpoint = checkpoint
        self.request = device
        self.device = device
        self.np, self.cv2 = np, cv2
        self.predictor = None
        self.workers = []
        self.prompt_cache = OrderedDict()

    def _load(self):
        from sam3.model.sam1_task_predictor import SAM3InteractiveImagePredictor

        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"找不到 SAM 3 权重 {self.checkpoint}")
        self.devices = devices_for(self.request)
        self.device = self.devices[0]
        self.primary = Encoder(self.checkpoint, self.device)
        self.predictor = SAM3InteractiveImagePredictor(self.primary.tracker)

    @contextmanager
    def _inference(self):
        import torch

        if self.predictor is None:
            self._load()
        with (
            torch.cuda.device(self.device),
            torch.inference_mode(),
            torch.autocast("cuda", dtype=self.primary.dtype),
        ):
            try:
                yield self.predictor
            finally:
                self.predictor.reset_predictor()

    def prepare(self, frame_count):
        """Reserve a primary device for sequential tracking in multi-GPU mode."""
        if self.predictor is None:
            self._load()
        if len(self.devices) == 1 or (self.request == "auto" and frame_count < 128):
            return [self.primary]
        if not self.workers:
            with ThreadPoolExecutor(max_workers=len(self.devices) - 1) as pool:
                self.workers = list(
                    pool.map(lambda d: Encoder(self.checkpoint, d), self.devices[1:])
                )
        return self.workers

    def _segment_prompts(self, rgb, points):
        """Share recent preview embeddings and unchanged masks with the video run."""
        # Key only annotated frames. Identical frame numbers in different videos
        # and files replaced in place must never reuse a different image.
        key = rgb.shape, sha256(self.np.ascontiguousarray(rgb)).digest()
        cache = self.prompt_cache.setdefault(key, {})
        self.prompt_cache.move_to_end(key)
        if len(self.prompt_cache) > 8:
            self.prompt_cache.popitem(last=False)
        masks = {}
        for target in TARGET_IDS:
            prompts = [p for p in points if p["target"] == target]
            if not any(p["label"] for p in prompts):
                continue
            if target not in cache or cache[target][0] != prompts:
                features = None
                if target == "player" or any("box" in p for p in prompts):
                    if "encoded" not in cache:
                        pixels = self.predictor._transforms(rgb)[None].to(self.device)
                        cache["encoded"] = next(
                            self.primary.unpack(self.primary.encode(pixels))
                        )
                    features = cache["encoded"][0]
                mask = _prompt_mask(self.predictor, rgb, prompts, self.np, features)
                mask = select_component(mask, self.np, self.cv2, prompts) > 0
                cache[target] = (prompts, mask)
            masks[target] = cache[target][1]
        return masks, cache.get("encoded")

    def predict(self, frame, frame_idx, annotations):
        """Preview the same foreground, exclusion and box prompts used for tracking."""
        current = [p for p in annotations if p["frame_idx"] == frame_idx]
        if not any(p["label"] == 1 for p in current):
            return {}
        with self._inference():
            masks, _ = self._segment_prompts(frame, current)
            return masks

    def _anchors(self, info, annotations, dino, progress):
        groups = {}
        for p in annotations:
            groups.setdefault(p["frame_idx"], []).append(p)
        anchors, prepared = {}, {}
        for i, points in groups.items():
            targets = {p["target"] for p in points if p["label"]}
            if not targets:
                continue
            names = "、".join(TARGET_NAMES[t] for t in TARGET_IDS if t in targets)
            progress(0.13, desc=f"SAM 3 分割标记帧 · {names} · 原片 #{i}")
            rgb = read_frame(info, i, self.cv2)
            masks, encoded = self._segment_prompts(rgb, points)
            if encoded is not None:
                prepared[i] = encoded
            for target, mask in masks.items():
                point = mask_to_track_point(i, mask, self.np)
                if not point.visible:
                    raise ValueError(
                        f"第 {i} 帧未分割出{TARGET_NAMES[target]}，请调整标注。"
                    )
                point.anchored = True
                anchors[target, i] = (point, region(mask, point).copy())
            if dino:
                progress(0.13, desc=f"DINOv3 建立外观模板 · {names} · 原片 #{i}")
                dino.remember(rgb, {t: anchors[t, i] for t in masks})
        self.predictor.reset_predictor()
        return anchors, prepared

    def track(
        self,
        info,
        annotations,
        scene_cuts,
        replay,
        workers,
        progress,
        dino_repo=DINO_REPO,
        dino_checkpoint=None,
    ):
        with self._inference():
            dino = None
            if dino_checkpoint is not None:
                progress(0.12, desc="加载 DINOv3 外观核验模型")
                dino = DinoMatcher(dino_repo, dino_checkpoint, self.device)
            anchors, prepared = self._anchors(info, annotations, dino, progress)
            jobs = _tracking_order(anchors, scene_cuts, info.frame_count)
            tracks = {t: [None] * info.frame_count for t in TARGET_IDS}
            hits = dict.fromkeys(TARGET_IDS, 0)
            done = checks = 0
            mode = "SAM 3 球员追踪与篮球全图检测"
            progress(
                0.15,
                desc=f"{mode} · 主卡 {self.device} · 编码卡 {','.join(w.device for w in workers)}",
            )
            source = encoded_frames(
                info,
                [order for _, order in jobs],
                self.primary,
                workers,
                prepared,
                self.np,
                self.cv2,
            )
            try:
                for start, order in jobs:
                    match = FrameMatcher(dino)
                    player = None
                    if start is not None:
                        player = _player_run(
                            self.primary.tracker,
                            info,
                            start,
                            order,
                            anchors["player", start],
                            prepared[start][0],
                            self.np,
                        )
                    direction = "反向" if order.step < 0 else "正向"
                    for expected in order:
                        i, rgb, (features, scores, masks) = next(source)
                        if i != expected:
                            raise RuntimeError("解码顺序与追踪帧号不一致")
                        status = f"{done}/{info.frame_count} 帧 · {direction} #{i}"
                        person = anchors.get(("player", i))
                        if player is not None and person is None:
                            logits = player(features)
                            person = _observation(
                                i,
                                logits,
                                info,
                                self.np,
                                self.cv2,
                                match.previous.get("player"),
                            )
                        ball = anchors.get(("ball", i))
                        balls = (
                            [ball]
                            if ball
                            else _basketballs(
                                i,
                                scores,
                                masks,
                                info,
                                self.np,
                                self.cv2,
                                dino is not None,
                            )
                        )

                        def verify(targets):
                            names = "、".join(
                                TARGET_NAMES[t] for t in TARGET_IDS if t in targets
                            )
                            progress(
                                0.15 + 0.78 * done / info.frame_count,
                                desc=f"DINOv3 核验{names} · {status}",
                            )

                        results = match.select(i, rgb, person, balls, verify)
                        for target, (point, _) in results.items():
                            tracks[target][i] = point
                            hits[target] += int(point.visible)
                        replay.add(i, rgb, results)
                        done += 1
                        progress(
                            0.15 + 0.78 * done / info.frame_count,
                            desc=f"{mode} · {done}/{info.frame_count} 帧 · {direction} #{i} · 选中球员 {hits['player']} 帧、篮球 {hits['ball']} 帧",
                        )
                    checks += match.checks
            finally:
                source.close()
            progress(0.93, desc=f"追踪完成 · {done} 帧 · DINOv3 核验 {checks} 批")
            return tracks


def _tracking_order(anchors, cuts, count):
    """Every frame appears once. Only the prefix before the first click goes backwards."""
    jobs = []
    for begin, end in pairwise([0, *cuts, count]):
        clicks = sorted(
            i for target, i in anchors if target == "player" and begin <= i < end
        )
        if not clicks:
            jobs.append((None, range(begin, end)))
            continue
        if clicks[0] > begin:
            jobs.append((clicks[0], range(clicks[0] - 1, begin - 1, -1)))
        jobs.extend((i, range(i, j)) for i, j in pairwise([*clicks, end]))
    return jobs


def _player_run(tracker, info, start, order, anchor, features, np):
    """Supply each pre-encoded frame to SAM 3's native memory tracker."""
    import torch

    state = tracker.init_state(
        video_height=info.height,
        video_width=info.width,
        num_frames=info.frame_count,
        cached_features={start: features},
        offload_video_to_cpu=True,
    )
    mask = np.zeros((info.height, info.width), dtype=bool)
    region(mask, anchor[0])[:] = anchor[1]
    tracker.add_new_mask(state, start, TARGET_IDS["player"], torch.from_numpy(mask))
    iterator = tracker.propagate_in_video(
        state,
        start_frame_idx=start,
        max_frame_num_to_track=abs(order[-1] - start),
        reverse=order.step < 0,
        propagate_preflight=True,
        tqdm_disable=True,
    )
    next(iterator)  # the manual anchor has already been segmented
    indices = iter(order)
    if order.step > 0:
        next(indices)

    def advance(cached):
        i = next(indices)
        state["cached_features"] = {i: cached}
        frame_idx, _, low, _, _ = next(iterator)
        if frame_idx != i:
            raise RuntimeError(f"SAM 3 帧号不匹配 {frame_idx} / {i}")
        _prune_state(state, i)
        return low[0, 0].float().cpu().numpy()

    return advance


def _observation(i, logits, info, np, cv2, previous=None, score=None):
    """Extract only the foreground ROI, keeping coordinates in source pixels."""
    h, w = logits.shape
    sx, sy = info.width / w, info.height / h
    ref = None
    if previous is not None:
        ref = TrackPoint(
            i, center=(previous.center[0] / sx, previous.center[1] / sy), visible=True
        )
    logits = select_component(logits, np, cv2, [], ref)
    x, y, bw, bh = cv2.boundingRect((logits > 0).astype(np.uint8))
    if not bw or not bh:
        return None
    left, top = max(0, int((x - 1) * sx)), max(0, int((y - 1) * sy))
    right, bottom = (
        min(info.width, round((x + bw + 1) * sx)),
        min(info.height, round((y + bh + 1) * sy)),
    )
    warp = np.array(
        [[1 / sx, 0, (left + 0.5) / sx - 0.5], [0, 1 / sy, (top + 0.5) / sy - 0.5]],
        dtype=np.float32,
    )
    mask = (
        cv2.warpAffine(
            logits,
            warp,
            (right - left, bottom - top),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        > 0
    )
    dx, dy, mw, mh = cv2.boundingRect(mask.view(np.uint8))
    if mw * mh < 4 or mask.sum() < 4:
        return None
    if score is None:
        score = float((1 / (1 + np.exp(-np.clip(logits[logits > 0], 0, 60)))).mean())
    x1, y1 = left + dx, top + dy
    box = (x1, y1, x1 + mw - 1, y1 + mh - 1)
    point = TrackPoint(i, box, (x1 + (mw - 1) / 2, y1 + (mh - 1) / 2), True, score)
    return point, mask[dy : dy + mh, dx : dx + mw].copy()


def _basketballs(i, scores, masks, info, np, cv2, has_dino):
    candidates = []
    for score, logits in zip(scores, masks):
        if score < (0.30 if has_dino else 0.70):
            break
        obs = _observation(i, logits, info, np, cv2, score=score)
        if obs is None:
            continue
        h, w = obs[1].shape
        if 0.50 <= w / h <= 2 and max(w, h) <= min(info.width, info.height) / 4:
            candidates.append(obs)
    return candidates
