---
title: Latent Active Focus Classifier
emoji: 🎯
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.50.0
python_version: "3.10"
app_file: app.py
pinned: false
---

# Latent Active Focus Classifier (prototype)

On-device, privacy-first focus detection for a study timelapse app. Samples a
video once per second, extracts motion (optical flow) and posture (MediaPipe
Pose) features, and smooths a per-frame focus probability with a 2-state HMM.

![Demo of the focus classifier on synthetic data](docs/demo.gif)

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py --mock
```

Run on your own video:

```bash
python main.py --video study.mp4 --output output_demo.mp4
```

## Files

| File | Purpose |
|------|---------|
| `config.py` | Constants: sampling interval, resize width, ROI, HMM matrix, dummy weights |
| `extractors.py` | Video sampling, Farneback optical flow, MediaPipe landmarks, desk ROI mask |
| `math_core.py` | The math: motion energy, head pose angle, emission probability, HMM step |
| `visualize.py` | Blurred 2-panel demo renderer (MP4, GIF fallback) |
| `main.py` | CLI + `--mock` mode with placeholder math |
| `app.py` | Gradio web demo (upload a video in the browser) |
| `packages.txt` | System packages (ffmpeg, libGL) for Hugging Face Spaces |

## Web demo (upload a video in the browser)

```bash
python app.py        # opens http://127.0.0.1:7860
```

To host it for free on Hugging Face Spaces:

1. Create a Space at huggingface.co/new-space: SDK **Gradio**, hardware **CPU basic**, any name (for example `latent-focus-classifier`).
2. Push this repo to it. The Space starts with a placeholder commit, so the first push needs `--force`:

```bash
git remote add space https://huggingface.co/spaces/YOUR-USERNAME/latent-focus-classifier
git push space main --force
```

   When asked for a password, paste a Hugging Face access token with write permission.
3. Wait a few minutes for the build. The Space's URL is `https://YOUR-USERNAME-latent-focus-classifier.hf.space`.
4. Put that URL in the `<iframe>` in `docs/index.html` so the landing page embeds the demo.

The hosted demo uploads clips to a server. For fully on-device use, run the CLI locally.

## Website

`docs/` is a static landing page. To publish it with GitHub Pages: repo **Settings → Pages → Build and deployment → Deploy from a branch**, choose `main` and the `/docs` folder, then save. Before publishing, replace `YOUR-USERNAME` in `docs/index.html` with your GitHub username (two links).

To regenerate the demo GIF: `python main.py --mock --output docs/demo.gif`

## Notes

- `mediapipe` is pinned to `<=0.10.21`: newer releases removed the legacy `mediapipe.solutions` API.
- The first run on a real video downloads MediaPipe's small pose model (needs internet once).
- `--mock` needs no video and no model download.

## Privacy

Raw frames are never written to disk or kept in a history. Demo output is
Gaussian-blurred before it is drawn.
