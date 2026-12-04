import argparse
import sys
from pathlib import Path


DEPLOY_ROOT = Path(__file__).resolve().parents[1]
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from src.inference import DEFAULT_WEIGHT_PATH, load_detector, predict_video


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the MobileNetV3-Large deepfake detector on one video."
    )
    parser.add_argument("video_path", help="Path to the input video")
    return parser.parse_args()


def main():
    args = parse_args()
    model, face_detector, preprocess, device = load_detector(DEFAULT_WEIGHT_PATH)
    result = predict_video(
        args.video_path,
        face_detector,
        model,
        preprocess,
        device,
    )

    score = result["video_score"]
    score_text = "N/A" if score is None else f"{score:.3f}"
    print(f"Prediction : {result['prediction']}")
    print(f"Video score: {score_text}")
    print(f"Threshold  : {result['threshold']:.6f}")
    print(f"Faces used : {result['faces_used']}")


if __name__ == "__main__":
    main()
