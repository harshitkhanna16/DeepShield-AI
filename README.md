# DeepShield-AI

Multimodal Deepfake Detection web app and PyTorch training/inference pipelines for **Images**, **Audio**, and **Video**.

## Architecture Overview

1. **Image Detection (`model.py`, `train.py`, `predict.py`)**
   - Input: `224 × 224 × 3` RGB images normalized to `[-1, 1]`.
   - Model: 4-block `DeepfakeCNN` (`32 → 64 → 128 → 128` Conv2d + ReLU + MaxPool2d) → Flatten → Dense(`256`) + ReLU + Dropout(`0.5`) → `1`-logit output (`Sigmoid`: `≥ 0.5` Original / `< 0.5` Fake).

2. **Audio Detection (`audio_model.py`, `train_audio.py`, `predict_audio.py`)**
   - Preprocessing: Converts `.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`, or `.webm` to normalized `16,000 Hz` mono audio, computes STFT Mel-Spectrograms (`128 × 128`), and renders a Matplotlib spectrogram image.
   - Model: 3-block `AudioDeepfakeCNN` (`32 → 64 → 128`) → Flatten → Dense(`128`) + ReLU + Dropout(`0.3`) → `1`-logit output (`Original = 1`, `Fake = 0`).
   - Training dataset: `garystafford/deepfake-audio-detection` (with `DFBench/DFBench_Speech25` inference/CSV export supported via `predict_audio.py --dfbench`).

3. **Video Detection (`video_model.py`, `train_video.py`, `predict_video.py`)**
   - Preprocessing: Samples 8 evenly spaced frames via OpenCV and crops detected faces via MediaPipe `FaceLandmarker` (`224 × 224` RGB).
   - 5 Spatial Analyses per frame:
     - **Pixel-Level**: Intensity stats and Laplacian noise residual std.
     - **Facial Landmarks**: MediaPipe 478-point landmark symmetry, eye/mouth ratios, and 3D depth spread.
     - **Edge & Boundary**: OpenCV Canny edge density and border-to-center ratio.
     - **Frequency (FFT)**: NumPy 2D FFT high-frequency energy ratio and magnitude.
     - **Color & Lighting**: OpenCV HSV color distribution and illumination contrast.
   - Model (`VideoDeepfakeClassifier`): Fuses `EfficientNet-B0` (`1280`-dim) + 5-analysis (`15`-dim) features per frame, computes frame-to-frame temporal deltas, and classifies via `GRU` + linear head (`Sigmoid`).

4. **Multimodal Web UI (`app.py`, `static/index.html`)**
   - FastAPI backend (`GET /`, `GET /health`, `POST /predict`, `POST /predict/audio`, `POST /predict/video`) with a minimal single-page upload UI supporting **Upload Image**, **Upload Audio**, and **Upload Video**.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

## CLI Inference

```bash
# Image
python predict.py path/to/image.jpg

# Audio
python predict_audio.py path/to/audio.wav

# Video
python predict_video.py path/to/video.mp4
```
