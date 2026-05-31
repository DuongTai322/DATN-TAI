from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Optional

import cv2
import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from torch import nn
from torchvision.models import resnext50_32x4d

BASE_DIR = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD = 0.5


class DeepFakeDetector(nn.Module):
    def __init__(self, hidden_size: int = 512, num_layers: int = 1, dropout: float = 0.3) -> None:
        super().__init__()

        # Use weights=None to avoid downloading pretrained weights at runtime.
        resnext = resnext50_32x4d(weights=None)

        self.cnn = nn.Sequential(*list(resnext.children())[:-2], nn.AdaptiveAvgPool2d((1, 1)))
        self.cnn_fc = nn.Linear(2048, hidden_size)
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, video_tensor: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, channels, height, width = video_tensor.shape

        frames = video_tensor.view(batch_size * seq_len, channels, height, width)
        cnn_out = self.cnn(frames).view(batch_size * seq_len, -1)
        frame_features = self.cnn_fc(cnn_out).view(batch_size, seq_len, -1)

        lstm_out, _ = self.lstm(frame_features)
        final_output = self.dropout(lstm_out[:, -1, :])
        return self.fc(final_output)


def _checkpoint_candidates() -> list[Path]:
    return [
        BASE_DIR / "deepfake_cnn_lstm_best.pt",
        BASE_DIR / "deepfake_cnn_lstm_colab_t4_final.pt",
        BASE_DIR / "outputs" / "checkpoints" / "deepfake_cnn_lstm_best.pt",
        BASE_DIR / "outputs" / "checkpoints" / "deepfake_cnn_lstm_colab_t4_final.pt",
    ]


def _find_checkpoint() -> Optional[Path]:
    for candidate in _checkpoint_candidates():
        if candidate.exists():
            return candidate
    return None


def _extract_settings(checkpoint: dict) -> tuple[int, int, float, int, int]:
    hidden_size = int(checkpoint.get("hidden_size", 512))
    num_layers = int(checkpoint.get("num_lstm_layers", 1))
    dropout = float(checkpoint.get("dropout", 0.3))
    img_size = int(checkpoint.get("img_size", 128))
    max_num_frames = int(checkpoint.get("max_num_frames", 12))
    return hidden_size, num_layers, dropout, img_size, max_num_frames


def _load_model() -> tuple[nn.Module, Path, int, int]:
    ckpt_path = _find_checkpoint()
    if ckpt_path is None:
        raise FileNotFoundError(
            "Model checkpoint (.pt) was not found. Put it in the same folder as main.py."
        )

    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint format is invalid. Expected a dictionary.")

    hidden_size, num_layers, dropout, img_size, max_num_frames = _extract_settings(checkpoint)

    model = DeepFakeDetector(hidden_size=hidden_size, num_layers=num_layers, dropout=dropout)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model, ckpt_path, img_size, max_num_frames


def _normalize_frame(frame_rgb_resized) -> torch.Tensor:
    frame_tensor = torch.from_numpy(frame_rgb_resized).float() / 255.0
    frame_tensor = frame_tensor.permute(2, 0, 1)

    mean = torch.tensor([0.485, 0.456, 0.406], dtype=frame_tensor.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=frame_tensor.dtype).view(3, 1, 1)

    return (frame_tensor - mean) / std


def _sample_indices(total_frames: int, num_samples: int) -> list[int]:
    if total_frames <= 0 or num_samples <= 0:
        return []
    if num_samples >= total_frames:
        return list(range(total_frames))

    denom = max(num_samples - 1, 1)
    indices = {int(i * (total_frames - 1) / denom) for i in range(num_samples)}
    return sorted(indices)


def _process_frame(frame_bgr, img_size: int) -> torch.Tensor:
    frame_bgr = cv2.resize(frame_bgr, (img_size, img_size))
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return _normalize_frame(frame_rgb)


def _extract_sampled_frames(
    video_path: str,
    img_size: int,
    max_num_frames: int,
) -> tuple[list[torch.Tensor], list[int], float, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Unable to open the video file.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    fps = fps if fps > 1e-6 else 25.0

    frames = []
    frame_indices = []
    sample_budget = max(max_num_frames * 8, 48)

    if total_frames > 0:
        indices = _sample_indices(total_frames, min(total_frames, sample_budget))
        if not indices:
            cap.release()
            raise ValueError("Video has no valid frames for inference.")

        frame_id = 0
        current_sample = 0

        while True:
            success, frame_bgr = cap.read()
            if not success:
                break

            if current_sample < len(indices) and frame_id == indices[current_sample]:
                frames.append(_process_frame(frame_bgr, img_size))
                frame_indices.append(frame_id)
                current_sample += 1
                if current_sample >= len(indices):
                    break

            frame_id += 1
    else:
        # Some videos report unknown frame count; fallback to sequential sampling.
        frame_id = 0
        while frame_id < sample_budget:
            success, frame_bgr = cap.read()
            if not success:
                break
            frames.append(_process_frame(frame_bgr, img_size))
            frame_indices.append(frame_id)
            frame_id += 1

        total_frames = max(frame_id, len(frame_indices))

    cap.release()

    if len(frames) == 0:
        raise ValueError("Video has no valid frames for inference.")

    if len(frame_indices) == 0:
        frame_indices = list(range(len(frames)))

    return frames, frame_indices, fps, total_frames


def _build_global_sequence(frames: list[torch.Tensor], max_num_frames: int) -> torch.Tensor:
    if len(frames) >= max_num_frames:
        frame_pick_indices = _sample_indices(len(frames), max_num_frames)
        selected_frames = [frames[i] for i in frame_pick_indices]
    else:
        selected_frames = list(frames)
        pad_frame = torch.zeros_like(frames[0])
        selected_frames.extend([pad_frame] * (max_num_frames - len(frames)))

    return torch.stack(selected_frames)


def _build_temporal_windows(
    frames: list[torch.Tensor],
    frame_indices: list[int],
    max_num_frames: int,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    if len(frames) <= max_num_frames:
        sequence = _build_global_sequence(frames, max_num_frames)
        return sequence.unsqueeze(0), [(frame_indices[0], frame_indices[-1])]

    stride = max(1, max_num_frames // 2)
    starts = list(range(0, len(frames) - max_num_frames + 1, stride))
    last_start = len(frames) - max_num_frames
    if starts[-1] != last_start:
        starts.append(last_start)

    windows = []
    ranges = []
    for start in starts:
        end = start + max_num_frames
        windows.append(torch.stack(frames[start:end]))
        ranges.append((frame_indices[start], frame_indices[end - 1]))

    return torch.stack(windows), ranges


def _predict_video(video_path: str) -> dict[str, Any]:
    frames, frame_indices, fps, total_frames = _extract_sampled_frames(
        video_path,
        img_size=IMG_SIZE,
        max_num_frames=MAX_NUM_FRAMES,
    )

    global_sequence = _build_global_sequence(frames, MAX_NUM_FRAMES).unsqueeze(0).to(DEVICE)
    temporal_batch, temporal_ranges = _build_temporal_windows(frames, frame_indices, MAX_NUM_FRAMES)
    temporal_batch = temporal_batch.to(DEVICE)

    with torch.inference_mode():
        global_logits = MODEL(global_sequence).squeeze()
        fake_probability = float(torch.sigmoid(global_logits).item())

        temporal_logits = MODEL(temporal_batch).squeeze(-1)
        temporal_probabilities = torch.sigmoid(temporal_logits).detach().cpu().tolist()

    if isinstance(temporal_probabilities, float):
        temporal_probabilities = [float(temporal_probabilities)]

    temporal_scores = []
    for start_end, prob in zip(temporal_ranges, temporal_probabilities):
        start_frame, end_frame = start_end
        temporal_scores.append(
            {
                "start_sec": round(start_frame / fps, 2),
                "end_sec": round(end_frame / fps, 2),
                "fake_probability": round(float(prob), 4),
            }
        )

    suspicious_segments = [item for item in temporal_scores if item["fake_probability"] >= THRESHOLD]
    suspicious_segments = sorted(suspicious_segments, key=lambda item: item["fake_probability"], reverse=True)

    if not suspicious_segments and temporal_scores:
        suspicious_segments = [max(temporal_scores, key=lambda item: item["fake_probability"])]

    suspicious_segments = suspicious_segments[:5]
    for rank, segment in enumerate(suspicious_segments, start=1):
        segment["rank"] = rank

    label = "FAKE" if fake_probability >= THRESHOLD else "REAL"
    confidence = fake_probability if label == "FAKE" else 1.0 - fake_probability

    return {
        "label": label,
        "fake_probability": round(fake_probability, 4),
        "confidence": round(confidence, 4),
        "threshold": THRESHOLD,
        "video_meta": {
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "sampled_frames": len(frames),
        },
        "temporal_scores": temporal_scores,
        "suspicious_segments": suspicious_segments,
    }


MODEL_ERROR: Optional[str] = None
MODEL: Optional[nn.Module] = None
MODEL_PATH: Optional[Path] = None
IMG_SIZE = 128
MAX_NUM_FRAMES = 12

try:
    MODEL, MODEL_PATH, IMG_SIZE, MAX_NUM_FRAMES = _load_model()
except Exception as exc:  # noqa: BLE001
    MODEL_ERROR = str(exc)


app = FastAPI(title="Deepfake Detector", version="1.0.0")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    model_name = MODEL_PATH.name if MODEL_PATH is not None else "Model not loaded"
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "model_name": model_name,
            "device": DEVICE,
            "model_error": MODEL_ERROR,
        },
    )


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if MODEL_ERROR is not None:
        raise HTTPException(status_code=500, detail=f"Model error: {MODEL_ERROR}")
    if MODEL is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    if not file.filename:
        raise HTTPException(status_code=400, detail="No video file was selected.")

    ext = Path(file.filename).suffix.lower()
    if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail="Supported formats are: mp4, avi, mov, mkv, webm.")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
            temp_path = temp_file.name
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                temp_file.write(chunk)

        return _predict_video(temp_path)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Could not run prediction: {exc}") from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
