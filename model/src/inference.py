"""Reference video inference for the final MobileNetV3-Large detector."""

from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN
from torchvision import transforms

from .student_model import DeepfakeDetectorStudent


DEFAULT_WEIGHT_PATH = (
    Path(__file__).resolve().parents[1]
    / "weights"
    / "deepfake_mobilenetv3_large_final.pth"
)

NUM_SAMPLED_FRAMES = 12
TOP_K = 5
VIDEO_THRESHOLD = 0.4640940416336058
FACE_INNER_CROP_RATIO = 0.15

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def create_preprocess():
    """Build the RGB 224x224 ImageNet preprocessing pipeline."""
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def create_face_detector(device):
    """Create the replaceable face detector used by this Python reference."""
    return MTCNN(keep_all=True, device=device)


def _extract_state_dict(checkpoint):
    """Accept a plain state dict or a common checkpoint dictionary."""
    if not isinstance(checkpoint, dict):
        raise TypeError("The weight file must contain a PyTorch state dictionary.")

    for key in ("state_dict", "model_state_dict"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, dict):
            checkpoint = candidate
            break

    if checkpoint and all(key.startswith("module.") for key in checkpoint):
        checkpoint = {
            key.removeprefix("module."): value for key, value in checkpoint.items()
        }

    return checkpoint


def load_detector(weight_path=DEFAULT_WEIGHT_PATH, device=None):
    """Load the final Student model, MTCNN, and preprocessing pipeline."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    weight_path = Path(weight_path)
    if not weight_path.is_file():
        raise FileNotFoundError(
            f"Student weight file not found: {weight_path}\n"
            "Place deepfake_mobilenetv3_large_final.pth in model/weights/."
        )

    model = DeepfakeDetectorStudent().to(device)
    checkpoint = torch.load(weight_path, map_location=device)
    model.load_state_dict(_extract_state_dict(checkpoint))
    model.eval()

    return model, create_face_detector(device), create_preprocess(), device


def sample_frame_indices(total_frames, sample_count=NUM_SAMPLED_FRAMES):
    """Return approximately ``sample_count`` evenly spaced frame indices."""
    if total_frames <= 0:
        return []
    count = min(sample_count, total_frames)
    return np.linspace(0, total_frames - 1, num=count, dtype=np.int64).tolist()


def _inner_crop(frame_rgb, box, crop_ratio=FACE_INNER_CROP_RATIO):
    """Crop a face box inward on all four sides."""
    height, width = frame_rgb.shape[:2]
    x1, y1, x2, y2 = [float(value) for value in box]
    box_width = x2 - x1
    box_height = y2 - y1

    left = max(0, int(round(x1 + box_width * crop_ratio)))
    top = max(0, int(round(y1 + box_height * crop_ratio)))
    right = min(width, int(round(x2 - box_width * crop_ratio)))
    bottom = min(height, int(round(y2 - box_height * crop_ratio)))

    if right <= left or bottom <= top:
        return None
    return frame_rgb[top:bottom, left:right]


def detect_primary_face(frame_rgb, face_detector):
    """Detect faces and return the inner crop of the largest valid face."""
    boxes, _ = face_detector.detect(frame_rgb)
    if boxes is None or len(boxes) == 0:
        return None

    boxes = sorted(
        boxes,
        key=lambda box: max(0.0, box[2] - box[0])
        * max(0.0, box[3] - box[1]),
        reverse=True,
    )
    for box in boxes:
        crop = _inner_crop(frame_rgb, box)
        if crop is not None and crop.size > 0:
            return crop
    return None


def score_face(face_rgb, model, preprocess, device):
    """Return the model's raw logit for one RGB face crop."""
    image = Image.fromarray(face_rgb)
    input_tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        return float(model(input_tensor).reshape(-1)[0].item())


def aggregate_logits(frame_logits: Sequence[float], top_k=TOP_K):
    """Average the highest Top-K raw frame logits."""
    if not frame_logits:
        return None
    selected = sorted(frame_logits, reverse=True)[: min(top_k, len(frame_logits))]
    return float(np.mean(selected))


def evaluate_video(
    file_path,
    face_detector,
    model,
    preprocess,
    device,
    sample_count=NUM_SAMPLED_FRAMES,
):
    """Sample a video and return its raw frame logits and aggregate score."""
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Video file not found: {file_path}")

    capture = cv2.VideoCapture(str(file_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {file_path}")

    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = sample_frame_indices(total_frames, sample_count)
        if not indices:
            raise ValueError(f"Video contains no readable frames: {file_path}")

        frame_logits = []
        for frame_index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame_bgr = capture.read()
            if not ok:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            face_rgb = detect_primary_face(frame_rgb, face_detector)
            if face_rgb is None:
                continue
            frame_logits.append(score_face(face_rgb, model, preprocess, device))
    finally:
        capture.release()

    return {
        "frame_logits": frame_logits,
        "video_score": aggregate_logits(frame_logits),
        "sampled_frames": len(indices),
        "faces_used": len(frame_logits),
    }


def predict_video(
    file_path,
    face_detector,
    model,
    preprocess,
    device,
    threshold=VIDEO_THRESHOLD,
):
    """Classify a video by comparing its raw-logit score with ``threshold``."""
    result = evaluate_video(
        file_path,
        face_detector,
        model,
        preprocess,
        device,
    )
    score: Optional[float] = result["video_score"]
    result["prediction"] = (
        "NO_FACE" if score is None else "FAKE" if score >= threshold else "REAL"
    )
    result["threshold"] = float(threshold)
    return result
