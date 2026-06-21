#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr


def build_demo(viewer_dir: Path) -> tuple[gr.Blocks, str]:
    viewer_dir = viewer_dir.resolve()
    index_path = viewer_dir / "index.html"
    if not index_path.exists():
        raise FileNotFoundError(f"Viewer index not found: {index_path}")

    version = int(index_path.stat().st_mtime)
    iframe_src = f"/gradio_api/file={index_path.as_posix()}?v={version}"
    css = """
    .gradio-container {
      max-width: none !important;
      padding: 0 !important;
    }
    #viewer-frame {
      width: 100%;
      height: 100vh;
      border: 0;
      display: block;
    }
    footer {
      display: none !important;
    }
    """

    with gr.Blocks(title="Lattice Event Viewer") as demo:
        gr.HTML(f'<iframe id="viewer-frame" src="{iframe_src}"></iframe>')
    return demo, css


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish the static event viewer through Gradio.")
    parser.add_argument(
        "--viewer",
        type=Path,
        default=Path("output_movie1_0710/event_viewer"),
        help="Directory containing index.html, app.js, viewer_data.js, and assets.",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Local host passed to Gradio.")
    parser.add_argument("--port", type=int, default=7860, help="Local port passed to Gradio.")
    parser.add_argument("--share", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    viewer_dir = args.viewer.resolve()
    demo, css = build_demo(viewer_dir)
    _, local_url, share_url = demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        allowed_paths=[str(viewer_dir)],
        show_error=True,
        css=css,
        prevent_thread_lock=True,
    )
    share_record = Path(".gradio") / "viewer_share_url.txt"
    share_record.parent.mkdir(parents=True, exist_ok=True)
    share_record.write_text(f"local_url={local_url}\nshare_url={share_url}\n")
    print(f"LOCAL_URL={local_url}", flush=True)
    print(f"SHARE_URL={share_url}", flush=True)
    demo.block_thread()


if __name__ == "__main__":
    main()
