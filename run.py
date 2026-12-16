"""启动本地标注、追踪和剪辑工作台。"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

from scripts.models import REPO_DIR
from scripts.network import configure_local_proxy_bypass
from scripts.sam3 import configure_cpu_threads
from scripts.tracking import DINO_CHECKPOINT, DINO_REPO
from scripts.ui import create_interface
from scripts.video import discover_videos


def load_runtime_libraries(cpu_threads: int = 4) -> tuple[Any, Any, Any]:
    """加载可选运行依赖，并在缺失时提供明确提示。"""
    configure_cpu_threads(cpu_threads)
    missing: list[str] = []
    loaded: dict[str, Any] = {}
    for name, package_name in (
        ("numpy", "numpy"),
        ("cv2", "opencv-python"),
        ("gradio", "gradio"),
    ):
        try:
            loaded[name] = importlib.import_module(name)
        except (ImportError, OSError):
            missing.append(package_name)
    if missing:
        raise RuntimeError(
            f"Missing runtime dependencies: {', '.join(missing)}. "
            "Run uv sync --locked before starting the application."
        )
    configure_cpu_threads()
    return loaded["numpy"], loaded["cv2"], loaded["gradio"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track the selected player and ball and export possession clips."
    )
    parser.add_argument(
        "video_dir",
        type=Path,
        nargs="?",
        default=REPO_DIR / "assets",
        help="Directory recursively containing basketball videos (default: assets)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_DIR / "checkpoints" / "sam3.pt",
        help="SAM 3 checkpoint path",
    )
    parser.add_argument("--dino-repo", type=Path, default=DINO_REPO)
    parser.add_argument(
        "--dino-checkpoint",
        type=Path,
        default=DINO_CHECKPOINT if DINO_CHECKPOINT.is_file() else None,
        help="Optional DINOv3 ViT-S/16 checkpoint for appearance matching",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cuda:N, or comma-separated devices such as cuda:0,1,2",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
        help="CPU worker threads per library (default: 4)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Server address")
    parser.add_argument("--port", type=int, default=16666, help="Server port")
    parser.add_argument(
        "--share", action="store_true", help="Create a temporary public Gradio link"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_local_proxy_bypass(args.host)
    try:
        np, cv2, gr = load_runtime_libraries(args.cpu_threads)
        video_root = args.video_dir.expanduser().resolve()
        video_paths = discover_videos(video_root)
        dino_checkpoint = (
            args.dino_checkpoint.expanduser() if args.dino_checkpoint else None
        )
        if dino_checkpoint is not None and not dino_checkpoint.is_file():
            raise FileNotFoundError(f"找不到 DINOv3 权重 {dino_checkpoint}")
        demo = create_interface(
            video_paths=video_paths,
            video_root=video_root,
            checkpoint=args.checkpoint.expanduser(),
            device=args.device,
            np=np,
            cv2=cv2,
            gr=gr,
            dino_repo=args.dino_repo.expanduser(),
            dino_checkpoint=dino_checkpoint,
        )
        demo.queue(default_concurrency_limit=1).launch(
            server_name=args.host,
            server_port=args.port,
            share=args.share,
            **demo.basketedit_launch_kwargs,
        )
    except (FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as exc:
        print(f"Startup failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
