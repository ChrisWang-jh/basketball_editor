"""Batch SAM 3 image encoding and text detection, independent of tracker memory."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import islice

from .video import video_frames


def devices_for(request):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("SAM 3 需要 NVIDIA GPU。")
    if request == "auto":
        # Leave busy cards alone and retain headroom for the grounding decoder.
        available = [
            (torch.cuda.mem_get_info(i)[0], i) for i in range(torch.cuda.device_count())
        ]
        available.sort(key=lambda x: -x[0])
        free = [f"cuda:{i}" for size, i in available if size >= 16 * 2**30]
        return free[:4] or [f"cuda:{available[0][1]}"]
    devices = []
    for spec in request.split(","):
        spec = spec.strip()
        if spec.isdigit():
            spec = f"cuda:{spec}"
        if spec == "cuda":
            spec = f"cuda:{torch.cuda.current_device()}"
        if (
            not spec.startswith("cuda:")
            or not spec[5:].isdigit()
            or int(spec[5:]) >= torch.cuda.device_count()
        ):
            raise ValueError(f"无效设备 {spec}，请指定 cuda:0 或 cuda:0,1,2。")
        devices.append(f"cuda:{int(spec[5:])}")
    return list(dict.fromkeys(devices))


class Encoder:
    def __init__(self, checkpoint, device):
        import torch
        from sam3.model_builder import build_sam3_video_model

        self.device = device
        with torch.cuda.device(device):
            video = build_sam3_video_model(
                checkpoint_path=str(checkpoint.resolve()),
                load_from_HF=False,
                device=device,
            )
            # SAM 3 enters thread-local autocast in its constructor. Gradio and
            # the frame workers instead enter it explicitly on each call.
            video.tracker.bf16_context.__exit__(None, None, None)
            video.eval().requires_grad_(False)
            self.detector = video.detector
            self.tracker = video.tracker
            self.tracker.backbone = self.detector.backbone
            self.dtype = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
        self.text = None
        self.position = None

    def encode(self, images, *, offload=False):
        """The detector and video tracker use different necks on the same backbone."""
        import torch
        from sam3.model.data_misc import FindStage

        with (
            torch.cuda.device(self.device),
            torch.inference_mode(),
            torch.autocast("cuda", dtype=self.dtype),
        ):
            if self.text is None:
                self.text = self.detector.backbone.forward_text(
                    ["basketball"], device=self.device
                )
            if not torch.is_tensor(images):
                images = (
                    torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2).float()
                )
                images.div_(127.5).sub_(1)
            features = self.detector.backbone.forward_image(images)
            # This is the upstream SAM 3 name for the video tracker's branch.
            tracking = features.pop("sam2_backbone_out")
            fpn = tracking["backbone_fpn"]
            decoder = self.tracker.sam_mask_decoder
            fpn[0] = decoder.conv_s0(fpn[0])
            fpn[1] = decoder.conv_s1(fpn[1])
            if self.position is None and not offload:
                self.position = [pos[:1].clone() for pos in tracking["vision_pos_enc"]]
            n = len(images)
            ids = torch.arange(n, device=self.device)
            query = FindStage(
                img_ids=ids,
                text_ids=torch.zeros_like(ids),
                input_boxes=None,
                input_boxes_mask=None,
                input_boxes_label=None,
                input_points=None,
                input_points_mask=None,
            )
            output = self.detector.forward_grounding(
                backbone_out={**features, **self.text},
                find_input=query,
                geometric_prompt=self.detector._get_dummy_prompt(n),
                find_target=None,
            )
            probs = (
                output["pred_logits"].squeeze(-1).sigmoid()
                * output["presence_logit_dec"].sigmoid()
            )
            scores, indices = probs.topk(5, dim=1)
            masks = output["pred_masks"][ids[:, None], indices]
            # Copy only the projected pyramid, not the large positional maps.
            # Staging in host RAM also works on PCIe pairs without peer access.
            if offload:
                images = images.to(self.dtype).cpu()
                fpn = [x.cpu() for x in fpn]
            return images, fpn, scores.tolist(), masks.float().cpu().numpy()

    def unpack(self, encoded):
        images, fpn, scores, masks = encoded
        images = images.to(self.device)
        fpn = [x.to(self.device) for x in fpn]
        for j in range(len(images)):
            cached = (
                images[j : j + 1],
                {
                    "backbone_fpn": [x[j : j + 1] for x in fpn],
                    "vision_pos_enc": self.position,
                },
            )
            yield cached, scores[j], masks[j]


def encoded_frames(info, order, primary, workers, prepared, np, cv2):
    """Bounded decode and GPU prefetch. Deliver results in propagation order."""
    size = primary.tracker.image_size
    batch = 8
    frames = video_frames(info, order, cv2)

    def read():
        return list(islice(frames, batch))

    def compute(worker, future):
        block = future.result()
        pixels = [
            cv2.resize(
                rgb,
                (size, size),
                interpolation=cv2.INTER_AREA if info.width > size else cv2.INTER_LINEAR,
            )
            for i, rgb in block
            if i not in prepared
        ]
        return (
            worker.encode(np.stack(pixels), offload=worker is not primary)
            if pixels
            else None
        )

    with ExitStack() as stack:
        stack.callback(frames.close)
        reader = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        pools = [
            stack.enter_context(ThreadPoolExecutor(max_workers=1)) for _ in workers
        ]
        pending = deque()

        def emit():
            raw, future = pending.popleft()
            data = future.result()
            items = primary.unpack(data) if data is not None else iter(())
            for i, rgb in raw.result():
                yield i, rgb, prepared[i] if i in prepared else next(items)

        for index in range((info.frame_count + batch - 1) // batch):
            slot = index % len(workers)
            raw = reader.submit(read)
            pending.append((raw, pools[slot].submit(compute, workers[slot], raw)))
            if len(pending) > len(workers):
                yield from emit()
        while pending:
            yield from emit()
