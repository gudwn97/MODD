"""Export the final MobileNetV3-Large Student model to ONNX for on-device inference."""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch


DEPLOY_ROOT = Path(__file__).resolve().parents[1]
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from src.student_model import DeepfakeDetectorStudent


# src.inference is not imported here so that exporting does not require MTCNN/OpenCV.
DEFAULT_WEIGHT_PATH = DEPLOY_ROOT / "weights" / "deepfake_mobilenetv3_large_final.pth"
DEFAULT_OUTPUT_PATH = DEPLOY_ROOT / "weights" / "deepfake_mobilenetv3_large.onnx"
OPSET_VERSION = 17
PARITY_TOLERANCE = 1e-3


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export the MobileNetV3-Large deepfake detector to ONNX."
    )
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHT_PATH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    return parser.parse_args()


def main():
    args = parse_args()
    output_path = Path(args.output)

    model = DeepfakeDetectorStudent()
    checkpoint = torch.load(args.weights, map_location="cpu")
    for key in ("state_dict", "model_state_dict"):
        if isinstance(checkpoint.get(key), dict):
            checkpoint = checkpoint[key]
            break
    model.load_state_dict(
        {key.removeprefix("module."): value for key, value in checkpoint.items()}
    )
    model.eval()

    # Input: 1x3x224x224 RGB, ImageNet-normalized. Output: 1x1 raw logit.
    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["input"],
        output_names=["logit"],
        opset_version=OPSET_VERSION,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(output_path)))

    session = ort.InferenceSession(
        str(output_path), providers=["CPUExecutionProvider"]
    )
    generator = torch.Generator().manual_seed(0)
    max_diff = 0.0
    for _ in range(16):
        sample = torch.randn(1, 3, 224, 224, generator=generator)
        with torch.inference_mode():
            expected = model(sample).numpy()
        actual = session.run(None, {"input": sample.numpy()})[0]
        max_diff = max(max_diff, float(np.abs(expected - actual).max()))

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Exported      : {output_path} ({size_mb:.2f} MB)")
    print(f"Max logit diff: {max_diff:.6f} (PyTorch vs ONNX Runtime)")
    if max_diff > PARITY_TOLERANCE:
        raise SystemExit("ONNX output does not match the PyTorch model.")


if __name__ == "__main__":
    main()
