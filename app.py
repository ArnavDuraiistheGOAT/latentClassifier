"""Gradio web demo: upload a study video, get a blurred focus timeline.

Run locally:        python app.py
Hosted for free on: Hugging Face Spaces (see README).

Reuses the same pipeline as the CLI (extractors -> math_core -> HMM -> visualize).
"""
from __future__ import annotations

import tempfile
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import Any, Iterator

import cv2
import gradio as gr

from config import FOCUS_THRESHOLD, MAX_UPLOAD_SECONDS, SAMPLE_INTERVAL_SEC
from extractors import iter_frame_features
from main import build_backend, run_pipeline
from visualize import render_demo

_INTRO = f"""
# Latent Active Focus Classifier

Upload a study video (up to {MAX_UPLOAD_SECONDS:.0f} seconds) and get back a blurred
timeline of when you looked focused and when you looked idle.

**Privacy note:** this hosted demo uploads your clip to a server to analyze it, and
temporary copies can remain there until the server restarts. Use a clip you are
comfortable sharing. To keep everything on your own machine, run the code locally.
"""


def _duration_seconds(path: str) -> float | None:
    """Best-effort video length; None if the container doesn't report it."""
    cap = cv2.VideoCapture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps and fps > 0 and frames and frames > 0:
            return float(frames / fps)
        return None
    finally:
        cap.release()


def analyze(video_path: str | None, progress: gr.Progress = gr.Progress()):
    """Run the pipeline on one uploaded video. Returns (video, gif, summary)."""
    if not video_path:
        raise gr.Error("Upload a video first.")

    duration = _duration_seconds(video_path)
    if duration is not None and duration > MAX_UPLOAD_SECONDS:
        raise gr.Error(
            f"This video is {duration:.0f} s long; the demo accepts up to "
            f"{MAX_UPLOAD_SECONDS:.0f} s. Trim it, or run the code locally."
        )

    expected = max(1, int((duration or MAX_UPLOAD_SECONDS) / SAMPLE_INTERVAL_SEC))
    max_frames = int(MAX_UPLOAD_SECONDS / SAMPLE_INTERVAL_SEC) + 1  # hard cap if duration unknown
    out_path = Path(tempfile.mkdtemp(prefix="focus_")) / "focus_timeline.mp4"
    stats = {"frames": 0, "focused": 0}

    def counted(records: Iterator[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        for rec in records:
            stats["frames"] += 1
            stats["focused"] += int(rec["smoothed_prob"] >= FOCUS_THRESHOLD)
            progress(min(stats["frames"] / expected, 1.0), desc="Analyzing video")
            yield rec

    frames = iter_frame_features(video_path, include_preview=True)
    try:
        with closing(frames):
            records = counted(run_pipeline(islice(frames, max_frames), build_backend(mock=False)))
            written = render_demo(records, out_path)
    except (FileNotFoundError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc

    pct = 100.0 * stats["focused"] / max(1, stats["frames"])
    summary = (
        f"**{pct:.0f}%** of {stats['frames']} sampled moments "
        f"(one every {SAMPLE_INTERVAL_SEC:g} s) were classified as focused."
    )
    if written.suffix.lower() == ".gif":  # ffmpeg missing: render_demo fell back to GIF
        return (gr.update(value=None, visible=False),
                gr.update(value=str(written), visible=True), summary)
    return (gr.update(value=str(written), visible=True),
            gr.update(value=None, visible=False), summary)


with gr.Blocks(title="Latent Active Focus Classifier") as demo:
    gr.Markdown(_INTRO)
    with gr.Row():
        with gr.Column():
            video_in = gr.Video(label="Study video", sources=["upload"])
            run_btn = gr.Button("Analyze video", variant="primary")
        with gr.Column():
            summary_out = gr.Markdown()
            video_out = gr.Video(label="Focus timeline (blurred)", visible=False)
            gif_out = gr.Image(label="Focus timeline (blurred)", visible=False)
    run_btn.click(analyze, inputs=video_in, outputs=[video_out, gif_out, summary_out])

demo.queue(max_size=8, default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(max_file_size="200mb")
