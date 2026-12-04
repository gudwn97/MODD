# Deepfake Detector Reference Implementation

This directory contains the PyTorch reference implementation for MODD's mobile-targeted deepfake detector. The video inference and ONNX export commands use the Student model. The Teacher model, dataset code, and evaluation script are included as references from earlier experiments.

## Final model

- Architecture: MobileNetV3-Large (`torchvision.models.mobilenet_v3_large(weights=None)`)
- Weight: `weights/deepfake_mobilenetv3_large_final.pth`
- Input: RGB, 224x224
- Output: one raw logit (no sigmoid)
- A higher logit indicates FAKE.

The trained weight is included at:

```text
model/weights/deepfake_mobilenetv3_large_final.pth
```

The Python loader accepts either a plain PyTorch state dictionary or a checkpoint containing `state_dict` or `model_state_dict`.

## Setup and execution

From the repository root, create and activate a Python 3.10 virtual environment, then install the reference dependencies.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r model/requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install -r model/requirements.txt
```

Run inference from the **repository root** (recommended):

```bash
python model/scripts/run_video.py sample.mp4
```

The script resolves source and weight paths from its own location, so it can also be run from `model/`.

```bash
python scripts/run_video.py ../sample.mp4
```

Example output:

```text
Prediction : FAKE
Video score: 1.284
Threshold  : 0.464094
Faces used : 12
```

If no face is detected in the sampled frames, `Prediction` is `NO_FACE` and `Video score` is `N/A`.

## Reference preprocessing

For every sampled frame:

1. Detect faces with MTCNN (`facenet-pytorch`).
2. Select the largest valid face as the primary face.
3. Crop approximately 15% inward from each side of its bounding box.
4. Convert the crop to RGB.
5. Resize it to 224x224.
6. Apply ImageNet normalization:

```python
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
```

Face detection is isolated in `create_face_detector` and `detect_primary_face` so that a mobile implementation can replace MTCNN with MediaPipe or ML Kit while preserving the remaining pipeline.

## Video aggregation and decision

- Sample approximately 12 frames at even positions across the video.
- Calculate one raw logit for each frame that contains a usable face.
- Select the five highest frame logits (or all available logits when fewer than five faces are found).
- Use their arithmetic mean as `video_score`.

Threshold:

```text
0.4640940416336058
```

Decision rule:

```text
video_score >= threshold -> FAKE
video_score <  threshold -> REAL
```

**Important:** the threshold is calibrated for the raw logit. Do not apply sigmoid before comparing the score with the threshold, and do not replace this rule with a probability comparison against 0.5.

## Final evaluation results

These results are from the original PC model evaluation. The Android app uses a different face detector and defaults to a reinforcement learning verdict policy.

### Unseen FaceSwap

| Metric | Result |
|---|---:|
| Accuracy | 89.95% |
| FAKE Recall | 88.50% |
| REAL TNR | 91.57% |
| Balanced Accuracy | 90.04% |
| AUC | 0.9630 |

Method-level FAKE recall:

| Method | Recall |
|---|---:|
| GHOST | 98% |
| HiFiFace | 96% |
| InSwapper | 94% |
| SimSwap | 66% |

### YouTube Generative Holdout

| Metric | Result |
|---|---:|
| Accuracy | 79.49% |
| FAKE Recall | 78.95% |
| REAL TNR | 80.00% |
| Balanced Accuracy | 79.47% |
| AUC | 0.8711 |

## Preserved Teacher and training files

- `src/model.py`: existing Teacher model definition
- `src/dataset.py`: existing dataset/training utilities
- `scripts/evaluate.py`: evaluation script from the earlier Teacher experiment

Reproducing the earlier Teacher evaluation requires its checkpoint, test videos, and the matching inference helpers. Use `scripts/run_video.py` for the included Student checkpoint.

## ONNX export

The Android app runs the Student model with ONNX Runtime. Export it with:

```bash
python -m pip install onnx onnxruntime
python model/scripts/export_onnx.py
```

This writes `model/weights/deepfake_mobilenetv3_large.onnx` and checks its outputs against the PyTorch model. The input is `input` (1×3×224×224 RGB) and the output is `logit` (1×1 raw logit). To refresh the bundled Android asset, run the export with `--output android/app/src/main/assets/deepfake_mobilenetv3_large.onnx` from the repository root, then rebuild the app.

## Mobile handoff notes

The Android classifier uses the same RGB conversion, 15% inner face crop, 224×224 resize, ImageNet normalization, and raw-logit output. See the [Android detector documentation](../android/README.md#탐지-흐름) for mobile-specific face detection and verdict logic.
