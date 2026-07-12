<p align="center">
  <img src="banner.png" alt="Lemurian 2.0 Studio" width="100%">
</p>

<h1 align="center">Lemurian 2.0 Studio</h1>

<p align="center">
  <b>Multi-face detection • Per-face assignment swap • Object recreate • Training-data assist</b><br>
  A desktop studio for swapping many faces in a single shot — each detected face gets its own reference.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img src="https://img.shields.io/badge/platform-Windows-lightgrey">
  <img src="https://img.shields.io/badge/UI-Tkinter-green">
  <img src="https://img.shields.io/badge/license-see%20below-orange">
</p>

---

## Author

**Vincent Ilagan**

---

## What it is

Lemurian 2.0 Studio is a **multi-face swap workstation**. Point it at a video with
several people, and it detects **every** face, groups them per person, and lets you
assign a **different reference** to each one. Faces you don't assign are left
untouched. It also has an object/head "Recreate" mode connected to an LTX video
pipeline.

<p align="center">
  <img src="screenshot.png" alt="Lemurian 2.0 Studio screenshot" width="90%">
</p>

## Why it's powerful

- **True multi-face, not one-at-a-time.** Most tools swap a single face per pass.
  Lemurian scans the whole clip, clusters faces by identity (embeddings, not
  per-frame guessing), and shows a gallery: *Face 1 → this*, *Face 2 → that*,
  *Face 3 → keep original*. Three people in a car? Swap two, keep one — in one run.

- **Per-face reference control.** Upload a reference image/video per face, or let it
  match from your training-data library. Each identity is handled independently, so
  a crowd scene is a single job instead of many.

- **Identity-aware tracking.** Faces are matched across frames by their identity
  fingerprint, so the right face keeps getting the right replacement even as people
  move, turn, or the camera shakes.

- **Object / head Recreate (LTX-connected).** Build a tracked guide + mask and hand
  it to a real LTX video model for AI repaint — the 1.0 hallucination bug (LTX
  conditioned on the raw source without a reference) is fixed here by conditioning
  on the guide video + mask + reference image.

- **Training-data assist.** Turn on the checkbox and matching training identities are
  injected as prompt memory / visual references automatically.

- **GPU aware.** Auto / GPU / CPU selector — runs detection and swapping on an NVIDIA
  GPU (CUDA) when available, falls back to CPU otherwise.

- **Keeps the original audio** (optional ffmpeg remux) and previews the real output.

## Quick start (Windows)

```bat
:: 1. Install (creates a local venv and pulls dependencies)
install.bat

:: 2. Run
run_windows.bat
```

Then in the app: **Upload Video → Detect Faces → assign a reference to each face → Swap.**

### Multi Face Swap tab
1. **Upload Video**
2. **Detect Faces** — every detected face appears as a gallery
3. Per face: **Upload Ref**, **Training Match**, or **Keep Original**
4. **Swap Sample** (first 80 frames, quick test) or **Swap Full Video**

### Recreate tab (object / head swap)
1. Upload source, pick the part (Head/Face, Weapon, Background, …), add a reference
2. **Build Recreate Guide + Mask** — tracked paste + mask video
3. **Generate AI Repaint (LTX)** — LTX refines the guide into a real render

## Requirements

Installed automatically by `install.bat` (see `requirements.txt`):

- `insightface`, `onnxruntime` (or `onnxruntime-gpu`) — detection, embeddings, swapper
- `opencv-python`, `numpy`, `Pillow` — video/image processing and previews
- `tkinter` — ships with Python on Windows

**Face-swap models:** InsightFace auto-downloads the `buffalo_l` detector/embedding
pack on first run. Place the swapper at
`models/insightface/models/inswapper_128/inswapper_128.onnx`.

**Object/head Recreate (optional, heavy):** needs a local LTX-2 runtime + LTX-2.3 and
Gemma models. The multi-face swap works without these.

## Project layout

```
Lemurian 2.0/
  install.bat                 <- one-click dependency install
  run_windows.bat / .ps1      <- launcher
  requirements.txt
  lemurian2/
    studio_tk.py              <- the full UI (Generate / Multi Face Swap / Recreate)
    face_multi_swap.py        <- detect + cluster + per-identity swap engine
    face_identity_swap.py     <- single-face engine (fallback)
    head_object_recreate.py   <- guide/mask builder for Recreate
    datasets.py               <- training-data indexing/matching
    visual_search.py          <- visual similarity ranking
    config.py                 <- paths / settings
  data/                       <- uploads, face galleries, settings
```

## ⚠️ Commercial use — read this

The **software in this repository is yours to use**, but the **face-swap models it
relies on are not licensed for commercial use**:

- **InsightFace** models (`buffalo_l`, `inswapper_128`) are released for
  **non-commercial research purposes only**.

So this version is great for **research, testing, and personal projects**, but using
it in a **paid/commercial production requires a proper license** for those models —
contact InsightFace for commercial licensing, or swap in models with
commercial-friendly terms.

> A separate, fully commercial-clean build (MediaPipe + an own mesh/neural swapper,
> no InsightFace) is in development. This repository is the InsightFace-based version.

If the faces you swap **in** are of real, identifiable people, you also need their
consent/release (right of publicity) — a software license is not the same as
likeness rights.

## License

- **Code:** © Vincent Ilagan.
- **Model weights** (not included): governed by their own licenses — InsightFace
  (non-commercial), LTX-2 (Lightricks Community License), Gemma (Google Gemma Terms).
  You are responsible for complying with those before any commercial use.
