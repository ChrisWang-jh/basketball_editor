"""视频标注、追踪和回放工作台。"""

from __future__ import annotations

from dataclasses import replace
from itertools import groupby
from pathlib import Path
from time import monotonic
from typing import Any

from .annotations import load_annotations, save_annotations
from .models import REPO_DIR, TARGET_NAMES
from .pipeline import progress_reporter, run_pipeline
from .replay import describe
from .sam3 import Sam3Segmenter
from .stitch_ui import create_clip_workspace
from .theme import blocks, header, page_heading
from .tracking import DINO_REPO
from .video import (
    draw_annotations_and_masks,
    read_frame,
    read_video_info,
)


def ball_review(info, ball):
    """List every gap, with long gaps first. Use source timestamps even for VFR."""
    urgent, brief = [], []
    for visible, group in groupby(ball, key=lambda p: p.visible):
        if visible:
            continue
        start = end = next(group).frame_idx
        for point in group:
            end = point.frame_idx
        begin = info.frame_time(start)
        finish = info.frame_time(end, end=True)
        duration = finish - begin
        long = duration > 2.0 + 1e-6
        label = ("优先复查 · " if long else "") + (
            f"{begin:.2f}–{finish:.2f} 秒 · 缺球 {duration:.2f} 秒 · 第 {start}–{end} 帧"
        )
        (urgent if long else brief).append((label, start))
    return urgent + brief, len(urgent)


def create_interface(
    video_paths: list[Path],
    video_root: Path,
    checkpoint: Path,
    device: str,
    np: Any,
    cv2: Any,
    gr: Any,
    output_root: Path | None = None,
    dino_repo: Path = DINO_REPO,
    dino_checkpoint: Path | None = None,
) -> Any:
    if not video_paths:
        raise ValueError("At least one video is required.")
    paths = [str(p.resolve()) for p in video_paths]
    indexes = {p: i for i, p in enumerate(paths)}
    info_cache = {}
    output_root = output_root or REPO_DIR / "outputs"
    mode = (
        "SAM 3 + DINOv3" if dino_checkpoint is not None else "SAM 3（未启用外观核验）"
    )
    segmenter = Sam3Segmenter(checkpoint, device, np, cv2)
    # All callbacks that touch the shared predictor use the same concurrency group.
    serial = {"concurrency_id": "basketedit-model", "concurrency_limit": 1}

    def get_info(path):
        if path not in indexes:
            raise ValueError("未知视频。")
        if path not in info_cache:
            info_cache[path] = read_video_info(Path(path), cv2)
        return info_cache[path]

    def get_annotations(state, path):
        if path in (state or {}):
            return list(state[path])
        try:
            return load_annotations(output_root, get_info(path))
        except (ValueError, OSError, KeyError) as exc:
            gr.Warning(f"未载入旧标注：{exc}")
            return []

    def commit(state, path, annotations):
        updated = {**(state or {}), path: annotations}
        try:
            save_annotations(output_root, get_info(path), annotations)
        except OSError as exc:
            gr.Warning(f"标注已保留在当前会话，但磁盘保存失败：{exc}")
        return updated

    def metadata(path):
        info = get_info(path)
        return f"{info.duration:.1f} 秒　·　{info.width} × {info.height}　·　{info.fps:.2f} FPS"

    def ready(annotations):
        return {
            p["target"] for p in annotations if p["label"] == 1
        } >= TARGET_NAMES.keys()

    def start_state(annotations):
        complete = ready(annotations)
        return gr.update(
            interactive=complete,
            value="追踪并剪辑" if complete else "先标记球员和篮球",
        )

    def annotation_progress(annotations):
        rows = []
        completed = 0
        for target, name in TARGET_NAMES.items():
            frames = {
                p["frame_idx"]
                for p in annotations
                if p["target"] == target and p["label"] == 1
            }
            completed += bool(frames)
            status = f"已标记 · {len(frames)} 帧" if frames else "待标记"
            rows.append(
                f'<div class="be-target-status {"is-ready" if frames else ""}">'
                f'<span class="be-target-dot"></span><span>{name}</span>'
                f"<strong>{status}</strong></div>"
            )
        return (
            f'<div class="be-readiness"><span>标记进度</span><b>{completed} / {len(TARGET_NAMES)}</b></div>'
            + "".join(rows)
        )

    def hint(target, operation):
        if operation == "negative":
            return "点一下不需要的区域，排除误选部分。"
        return {
            "player": "点球员躯干。绿色只覆盖局部时，在同一帧未选中的身体部位再点一下。",
            "ball": "点篮球中心作为外观参考。SAM 3 会在每一帧全图找球。",
        }[target]

    def render(path, index, state, show_preview=True):
        info = get_info(path)
        index = max(0, min(info.frame_count - 1, round(index)))
        annotations = get_annotations(state, path)
        frame = read_frame(info, index, cv2)
        masks = {}
        if show_preview:
            try:
                masks = segmenter.predict(frame, index, annotations)
            except Exception as exc:
                # A failed model preview must never discard the user's click.
                gr.Warning(f"分割预览暂不可用，标注仍已保留：{exc}")
        annotated = sorted({p["frame_idx"] for p in annotations})
        choices = [(f"第 {i} 帧 · {i / info.fps:.2f}s", i) for i in annotated]
        return (
            draw_annotations_and_masks(frame, index, annotations, masks, np, cv2),
            index,
            path,
            annotation_progress(annotations),
            f"{index / info.fps:05.2f}s / {info.duration:.2f}s　 ·　第 {index} 帧",
            gr.update(choices=choices, value=None),
            start_state(annotations),
        )

    initial_path = paths[0]
    info = get_info(initial_path)
    initial_annotations = get_annotations({}, initial_path)
    initial_state = {initial_path: initial_annotations}
    initial_view = render(initial_path, 0, initial_state, False)

    def change_frame(path, index, state, enabled):
        return (
            *render(path, index, state, enabled),
            "标记自动保存，可随时切换工作区。",
        )

    def step_frame(offset, path, index, state, enabled):
        index = max(0, min(get_info(path).frame_count - 1, round(index) + offset))
        return (index, *change_frame(path, index, state, enabled))

    def switch_video(path, state, enabled):
        annotations = get_annotations(state, path)
        state = {**(state or {}), path: annotations}
        current = get_info(path)
        return (
            metadata(path),
            gr.update(minimum=0, maximum=max(1, current.frame_count - 1), value=0),
            state,
            *change_frame(path, 0, state, enabled),
            "",
            *empty_results(),
        )

    def click_image(
        target, operation, state, path, index, enabled, evt, progress=gr.Progress()
    ):
        if operation not in {"positive", "negative"}:
            raise gr.Error("请选择前景点或排除点。")
        x, y = (float(v) for v in evt.index)
        annotations = get_annotations(state, path)
        if operation == "negative" and not any(
            p["frame_idx"] == index and p["target"] == target and p["label"] == 1
            for p in annotations
        ):
            raise gr.Error("请先在同一帧选中目标，再排除误选区域。")
        point = {
            "target": target,
            "frame_idx": int(index),
            "x": x,
            "y": y,
            "label": int(operation == "positive"),
        }
        state = commit(state, path, [*annotations, point])
        report = progress_reporter(progress)
        if enabled:
            report(0, f"SAM 3 分割预览 · {TARGET_NAMES[target]} · 原片 #{index}")
        view = render(path, index, state, enabled)
        if enabled:
            report(1, f"标注画面已更新 · {TARGET_NAMES[target]} · 原片 #{index}")
        return view[0], state, view[3], "标注已自动保存。", view[5], view[6]

    click_image.__annotations__["evt"] = gr.SelectData

    def remove_points(state, path, index, target, enabled, all_current=False):
        annotations = get_annotations(state, path)
        matching = [
            i
            for i, p in enumerate(annotations)
            if p["frame_idx"] == index and p["target"] == target
        ]
        remove = set(matching if all_current else matching[-1:])
        annotations = [p for i, p in enumerate(annotations) if i not in remove]
        state = commit(state, path, annotations)
        view = render(path, index, state, enabled)
        return view[0], state, view[3], "当前帧的标注已更新。", view[5], view[6]

    def empty_results():
        return (
            gr.update(visible=False),
            None,
            None,
            gr.update(choices=[], value=None, visible=False),
            None,
            0,
            "",
            0,
            gr.update(visible=False),
            [],
            None,
            gr.update(choices=[], value=None),
            "",
        )

    def inspect_frame(replay, index, offset=0):
        if replay is None or index is None:
            return (gr.skip(),) * 4
        video, tracks = replay
        i = min(max(round(index) + offset, 0), video.frame_count - 1)
        stats = "　·　".join(describe(t, tracks[t][i]) for t in TARGET_NAMES)
        return (
            read_frame(video, i, cv2),
            i,
            f"**第 {i} 帧**　·　{stats}",
            gr.update(maximum=max(1, video.frame_count - 1), value=i),
        )

    def next_miss(replay, index):
        ball = replay[1]["ball"]
        for i in range(index + 1, len(ball)):
            if ball[i - 1].visible and not ball[i].visible:
                return inspect_frame(replay, i)
        gr.Info("之后没有新的篮球未选中区间。")
        return (gr.skip(),) * 4

    def analyze(path, state, progress=gr.Progress()):
        annotations = get_annotations(state, path)
        try:
            info = replace(get_info(path))
            started = monotonic()
            output, tracks, clips = run_pipeline(
                info,
                annotations,
                segmenter,
                np,
                cv2,
                progress,
                output_root,
                dino_repo,
                dino_checkpoint,
            )
            elapsed = monotonic() - started
            video = read_video_info(output, cv2)
            replay = (video, tracks)
            gaps, urgent = ball_review(info, tracks["ball"])
            counts = "，".join(
                f"{name}选中 {sum(p.visible for p in tracks[target])} 帧"
                for target, name in TARGET_NAMES.items()
            )
            summary = (
                f"共 {video.frame_count} 帧，耗时 {elapsed:.1f} 秒"
                f"（{video.frame_count / elapsed:.1f} 帧/秒）。{counts}。篮球使用逐帧全图检测。"
            )
            summary += (
                f"已裁剪 {len(clips)} 段持球片段。"
                if clips
                else "未找到持球片段，仍可查看全片回放。"
            )
            if gaps:
                summary += (
                    f"\n\n**请复查 {len(gaps)} 段缺球画面**，可在回放中选择区间定位。"
                )
            if urgent:
                warning = f"其中 {urgent} 段连续缺球超过 2 秒，请优先复查。"
                gr.Warning(warning)
                summary += f" **{warning}**"
            videos = [(f"片段 {i}", clip) for i, clip in enumerate(clips, 1)]
            first = clips[0] if clips else None
            return (
                summary,
                gr.update(visible=True),
                str(output),
                replay,
                gr.update(choices=gaps, value=None, visible=bool(gaps)),
                *inspect_frame(replay, 0),
                gr.update(visible=bool(clips)),
                clips,
                first,
                gr.update(choices=videos, value=first),
                f"保存在 `{output.parent}`",
                start_state(annotations),
            )
        except Exception as exc:
            print(f"处理未完成。{exc}", flush=True)
            return (f"处理未完成。{exc}", *empty_results(), start_state(annotations))

    with blocks(gr, "BasketEdit · 篮球视频工作台") as demo:
        gr.HTML(header())
        annotation_state = gr.State(initial_state)
        displayed_frame = gr.State(0)
        displayed_video = gr.State(initial_path)

        def page_indicator(page):
            return (
                f'<div class="be-page-count" role="status" aria-live="polite" aria-label="第 {page} 页，共 2 页">'
                f"<b>0{page}</b><span> / 02</span></div>"
            )

        with gr.Row(elem_id="be-pager"):
            previous_page = gr.Button(
                "← 上一页", interactive=False, scale=0, min_width=104
            )
            page_count = gr.HTML(page_indicator(1), elem_id="be-page-count")
            next_page = gr.Button("下一页 →", scale=0, min_width=104)

        with gr.Column(elem_id="be-editor") as editor:
            gr.HTML(
                page_heading(
                    "追踪与裁剪",
                    f"选中球员和篮球，查看逐帧回放并剪出持球片段。当前使用 {mode}。",
                )
            )
            with gr.Row(equal_height=False, elem_classes=["be-workspace-row"]):
                with gr.Column(scale=7, min_width=340, elem_classes=["be-panel"]):
                    video_selector = gr.Dropdown(
                        choices=[
                            (
                                str(Path(p).relative_to(video_root.resolve()))
                                if Path(p).is_relative_to(video_root.resolve())
                                else Path(p).name,
                                p,
                            )
                            for p in paths
                        ],
                        value=initial_path,
                        label="选择视频",
                        interactive=True,
                        elem_id="be-source",
                    )
                    video_meta = gr.Markdown(
                        metadata(initial_path), elem_classes=["be-subtle"]
                    )
                    image = gr.Image(
                        value=initial_view[0],
                        label="点击画面标记目标",
                        show_label=False,
                        interactive=False,
                        type="numpy",
                        format="png",
                        height=370,
                        show_download_button=False,
                        elem_id="be-frame",
                    )
                    frame_caption = gr.Markdown(
                        initial_view[4], elem_id="be-frame-caption"
                    )
                    frame_slider = gr.Slider(
                        0,
                        max(1, info.frame_count - 1),
                        value=0,
                        step=1,
                        label="拖动定位画面",
                        show_label=False,
                    )
                    with gr.Row(elem_classes=["be-frame-controls"]):
                        prev_second = gr.Button("−1 秒", size="sm", min_width=55)
                        prev_frame = gr.Button("← 1 帧", size="sm", min_width=55)
                        next_frame = gr.Button("1 帧 →", size="sm", min_width=55)
                        next_second = gr.Button("+1 秒", size="sm", min_width=55)
                    with gr.Accordion(
                        "查看已标记的画面", open=False, elem_classes=["be-accordion"]
                    ):
                        with gr.Row():
                            jump_selector = gr.Dropdown(
                                choices=initial_view[5].get("choices", []),
                                label="已标记的帧",
                                interactive=True,
                                scale=4,
                            )
                            jump_button = gr.Button("跳转 ↗", scale=1, min_width=65)
                    gr.HTML(
                        '<p class="be-note">球员和篮球可以分帧标记。球员按标记双向追踪，篮球逐帧全图检测。若有误选，可在清晰帧补标后重新运行。</p>'
                    )

                with gr.Column(
                    scale=3,
                    min_width=290,
                    elem_classes=["be-panel"],
                    elem_id="be-controls",
                ):
                    gr.HTML(
                        '<div class="be-section">选择目标<small>点击左侧画面，标记当前目标。</small></div>'
                    )
                    target_selector = gr.Radio(
                        [(name, key) for key, name in TARGET_NAMES.items()],
                        value="player",
                        label="追踪目标",
                        show_label=False,
                        container=False,
                        elem_id="be-targets",
                    )
                    annotation_hint = gr.Markdown(
                        hint("player", "positive"), elem_classes=["be-subtle"]
                    )
                    operation = gr.Radio(
                        [("选中目标 +", "positive"), ("排除区域 −", "negative")],
                        value="positive",
                        label="标记方式",
                        show_label=False,
                        container=False,
                        elem_id="be-operation",
                    )
                    with gr.Row():
                        undo_button = gr.Button("撤销", size="sm", min_width=70)
                        clear_button = gr.Button(
                            "清除此帧标记", size="sm", min_width=120
                        )
                    stats = gr.HTML(initial_view[3], elem_id="be-stats")
                    annotation_status = gr.Markdown(
                        "标记自动保存，可随时切换工作区。", elem_classes=["be-subtle"]
                    )
                    preview_enabled = gr.Checkbox(value=True, label="显示即时分割预览")
                    start_button = gr.Button(
                        "追踪并剪辑"
                        if ready(initial_annotations)
                        else "先标记球员和篮球",
                        variant="primary",
                        interactive=ready(initial_annotations),
                        elem_id="be-start",
                    )
                    run_status = gr.Markdown(
                        "", elem_id="be-run-status", elem_classes=["be-subtle"]
                    )

            with gr.Column(
                visible=False, elem_classes=["be-panel"], elem_id="be-results"
            ) as results_panel:
                gr.HTML(
                    '<div class="be-section">全片追踪回放<small>绿色为球员，黄色为篮球。坐标取分割框中心，原点在原片左上角。暂停回放可定位到对应帧。</small></div>'
                )
                replay_state = gr.State(None)
                inspected_index = gr.State(0)
                gap_selector = gr.Dropdown(
                    label="篮球缺失区间 · 选择后跳转到起始帧",
                    elem_id="be-ball-gaps",
                    choices=[],
                    interactive=True,
                    visible=False,
                )
                with gr.Row():
                    replay_video = gr.Video(
                        label=mode,
                        interactive=False,
                        height=480,
                        elem_id="be-replay",
                        show_download_button=True,
                    )
                    with gr.Column(min_width=300):
                        replay_image = gr.Image(
                            label="逐帧查看",
                            interactive=False,
                            height=370,
                            format="png",
                            show_download_button=False,
                        )
                        replay_caption = gr.Markdown("", elem_id="be-replay-caption")
                        replay_slider = gr.Slider(
                            0, 1, value=0, step=1, label="回放帧号", interactive=True
                        )
                        with gr.Row(elem_classes=["be-frame-controls"]):
                            back = gr.Button("上一帧", min_width=62)
                            forward = gr.Button("下一帧", min_width=62)
                            missing = gr.Button("下一段漏球", min_width=94)
                        correct = gr.Button("回到原片补标此帧", variant="primary")
                with gr.Column(visible=False) as clip_panel:
                    with gr.Row():
                        result_selector = gr.Dropdown(
                            choices=[], label="持球片段", interactive=True
                        )
                        result_to_stitch = gr.Button(
                            "下一步拼接 →", scale=0, min_width=145
                        )
                    result_video = gr.Video(
                        label="片段预览", interactive=False, height=360
                    )
                    result_files = gr.File(label="下载持球片段", file_count="multiple")
                result_details = gr.Markdown("")

        with gr.Column(visible=False, elem_id="be-stitcher") as stitcher:
            gr.HTML(
                page_heading("拼接集锦", "挑选已有片段，排好播放顺序，合成一支集锦。")
            )
            library = create_clip_workspace(output_root, gr, allow_edit=True)
        gr.HTML(
            '<footer class="be-footer"><span>BasketEdit</span><span>每一次出手，都值得留下。</span></footer>'
        )

        def navigate(mode):
            return (
                gr.update(visible=mode == "edit"),
                gr.update(visible=mode == "stitch"),
                page_indicator(1 if mode == "edit" else 2),
                gr.update(interactive=mode == "stitch"),
                gr.update(interactive=mode == "edit"),
            )

        navigation_outputs = [editor, stitcher, page_count, previous_page, next_page]
        for button, mode in (
            (previous_page, "edit"),
            (next_page, "stitch"),
            (result_to_stitch, "stitch"),
            (library.edit_button, "edit"),
        ):
            event = button.click(
                lambda mode=mode: navigate(mode),
                outputs=navigation_outputs,
                queue=False,
            )
            event.then(
                fn=None, js="() => { window.scrollTo(0, 0); return []; }", queue=False
            )
            if mode == "stitch":
                library.refresh_on(event.then)

        frame_outputs = [
            image,
            displayed_frame,
            displayed_video,
            stats,
            frame_caption,
            jump_selector,
            start_button,
            annotation_status,
        ]
        inspect_outputs = [replay_image, inspected_index, replay_caption, replay_slider]
        result_outputs = [
            run_status,
            results_panel,
            replay_video,
            replay_state,
            gap_selector,
            *inspect_outputs,
            clip_panel,
            result_files,
            result_video,
            result_selector,
            result_details,
        ]
        switch_outputs = [
            video_meta,
            frame_slider,
            annotation_state,
            *frame_outputs,
            *result_outputs,
        ]
        video_selector.input(
            switch_video,
            [video_selector, annotation_state, preview_enabled],
            switch_outputs,
            **serial,
        )
        frame_slider.release(
            change_frame,
            [video_selector, frame_slider, annotation_state, preview_enabled],
            frame_outputs,
            **serial,
        )
        for button, offset in (
            (prev_frame, -1),
            (next_frame, 1),
            (prev_second, -30),
            (next_second, 30),
        ):

            def step(path, index, state, enabled, offset=offset):
                delta = (
                    offset
                    if abs(offset) == 1
                    else round(get_info(path).fps) * (1 if offset > 0 else -1)
                )
                return step_frame(delta, path, index, state, enabled)

            button.click(
                step,
                [displayed_video, displayed_frame, annotation_state, preview_enabled],
                [frame_slider, *frame_outputs],
                **serial,
            )
        jump_button.click(
            lambda path, index, state, enabled: (
                int(index or 0),
                *change_frame(path, int(index or 0), state, enabled),
            ),
            [video_selector, jump_selector, annotation_state, preview_enabled],
            [frame_slider, *frame_outputs],
            **serial,
        )
        annotation_outputs = [
            image,
            annotation_state,
            stats,
            annotation_status,
            jump_selector,
            start_button,
        ]
        image.select(
            click_image,
            [
                target_selector,
                operation,
                annotation_state,
                displayed_video,
                displayed_frame,
                preview_enabled,
            ],
            annotation_outputs,
            show_progress_on=annotation_status,
            **serial,
        )
        undo_button.click(
            remove_points,
            [
                annotation_state,
                displayed_video,
                displayed_frame,
                target_selector,
                preview_enabled,
            ],
            annotation_outputs,
            **serial,
        )
        clear_button.click(
            lambda state, path, index, target, enabled: remove_points(
                state, path, index, target, enabled, True
            ),
            [
                annotation_state,
                displayed_video,
                displayed_frame,
                target_selector,
                preview_enabled,
            ],
            annotation_outputs,
            **serial,
        )
        for control in (operation, target_selector):
            control.input(
                hint,
                [target_selector, operation],
                annotation_hint,
                queue=False,
            )
        preview_enabled.change(
            change_frame,
            [displayed_video, displayed_frame, annotation_state, preview_enabled],
            frame_outputs,
            **serial,
        )
        analysis_event = start_button.click(
            lambda: ("正在准备追踪…", *empty_results(), gr.update(interactive=False)),
            outputs=[*result_outputs, start_button],
            show_progress="hidden",
            **serial,
        ).then(
            analyze,
            [video_selector, annotation_state],
            [*result_outputs, start_button],
            show_progress_on=run_status,
            **serial,
        )
        gap_selector.input(
            inspect_frame,
            [replay_state, gap_selector],
            inspect_outputs,
            show_progress="hidden",
            **serial,
        )
        replay_slider.input(
            inspect_frame,
            [replay_state, replay_slider],
            inspect_outputs,
            trigger_mode="always_last",
            show_progress="hidden",
            **serial,
        )
        for button, callback in (
            (back, lambda replay, index: inspect_frame(replay, index, -1)),
            (forward, lambda replay, index: inspect_frame(replay, index, 1)),
            (missing, next_miss),
        ):
            button.click(
                callback,
                [replay_state, inspected_index],
                inspect_outputs,
                show_progress="hidden",
                **serial,
            )
        replay_video.pause(
            lambda replay, seconds: (
                inspect_frame(replay, int(seconds * replay[0].fps))
                if replay
                else (gr.skip(),) * 4
            ),
            [replay_state, gr.Number(0, visible=False)],
            inspect_outputs,
            js="(state, _) => [state, document.querySelector('#be-replay video')?.currentTime || 0]",
            show_progress="hidden",
            **serial,
        )
        correct.click(
            lambda path, i, state, enabled: (i, *change_frame(path, i, state, enabled)),
            [displayed_video, inspected_index, annotation_state, preview_enabled],
            [frame_slider, *frame_outputs],
            **serial,
        ).then(
            fn=None,
            js="() => { document.getElementById('be-frame').scrollIntoView({block:'center'}); }",
            queue=False,
        )
        library.refresh_on(analysis_event.then)
        library.refresh_on(demo.load)
        result_selector.input(lambda value: value, result_selector, result_video)
        demo.load(
            lambda: switch_video(initial_path, {}, False),
            outputs=switch_outputs,
            show_progress="hidden",
            **serial,
        )
    return demo
