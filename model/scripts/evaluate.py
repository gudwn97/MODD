import os
import sys
from glob import glob
from pathlib import Path


# final/ 폴더를 Python path에 추가
PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)


from src.inference import (
    load_detector,
    evaluate_video_ensemble
)


# =========================
# Video-level thresholds
# =========================

AVG_LOGIT_THRESH = 3.5
FRAME_LOGIT_THRESH = 2.0
VIDEO_RATIO_THRESH = 30.0


# =========================
# Paths
# =========================

WEIGHT_PATH = (
    PROJECT_ROOT
    / "weights"
    / "deepfake_teacher.pth"
)

FAKE_TEST_DIR = (
    PROJECT_ROOT
    / "test_data"
    / "fake"
)

REAL_TEST_DIR = (
    PROJECT_ROOT
    / "test_data"
    / "real"
)


def run_evaluation():

    print("모델 로드 중...")

    model, mtcnn, transform, device = load_detector(
        WEIGHT_PATH
    )

    fake_videos = glob(
        str(FAKE_TEST_DIR / "*.mp4")
    )

    real_videos = glob(
        str(REAL_TEST_DIR / "*.mp4")
    )

    print()
    print(
        f"판정 기준: "
        f"Top-{15} 평균 > {AVG_LOGIT_THRESH} "
        f"AND "
        f"Fake Ratio >= {VIDEO_RATIO_THRESH}%"
    )

    print("=" * 100)

    # =========================
    # FAKE Evaluation
    # =========================

    fake_correct = 0
    fake_tested = 0

    print("\n[FAKE TEST]")

    for file_path in fake_videos:

        (
            status_code,
            avg_logit,
            max_logit,
            ratio,
            skip_count
        ) = evaluate_video_ensemble(
            file_path,
            mtcnn,
            model,
            transform,
            device,
            FRAME_LOGIT_THRESH
        )

        filename = os.path.basename(file_path)

        if status_code == 0:

            print(
                f"{filename:<30} "
                f"| PASS (얼굴 없음)"
            )

        elif status_code == -1:

            print(
                f"{filename:<30} "
                f"| LOW CONF"
            )

        else:

            fake_tested += 1

            is_fake = (
                avg_logit > AVG_LOGIT_THRESH
                and
                ratio >= VIDEO_RATIO_THRESH
            )

            if is_fake:

                fake_correct += 1
                result = "FAKE ✓"

            else:

                result = "REAL ✗"

            print(
                f"{filename:<30} "
                f"| Avg: {avg_logit:5.2f} "
                f"| Max: {max_logit:5.2f} "
                f"| Ratio: {ratio:5.1f}% "
                f"| Skip: {skip_count:2d} "
                f"| {result}"
            )

    # =========================
    # REAL Evaluation
    # =========================

    real_correct = 0
    real_tested = 0

    print("\n[REAL TEST]")

    for file_path in real_videos:

        (
            status_code,
            avg_logit,
            max_logit,
            ratio,
            skip_count
        ) = evaluate_video_ensemble(
            file_path,
            mtcnn,
            model,
            transform,
            device,
            FRAME_LOGIT_THRESH
        )

        filename = os.path.basename(file_path)

        # 얼굴이 없는 REAL 영상은 REAL 처리
        if status_code == 0:

            real_correct += 1
            real_tested += 1

            print(
                f"{filename:<30} "
                f"| REAL ✓ (얼굴 없음)"
            )

        elif status_code == -1:

            print(
                f"{filename:<30} "
                f"| LOW CONF"
            )

        else:

            real_tested += 1

            is_fake = (
                avg_logit > AVG_LOGIT_THRESH
                and
                ratio >= VIDEO_RATIO_THRESH
            )

            if not is_fake:

                real_correct += 1
                result = "REAL ✓"

            else:

                result = "FAKE ✗"

            print(
                f"{filename:<30} "
                f"| Avg: {avg_logit:5.2f} "
                f"| Max: {max_logit:5.2f} "
                f"| Ratio: {ratio:5.1f}% "
                f"| Skip: {skip_count:2d} "
                f"| {result}"
            )

    # =========================
    # Result
    # =========================

    print()
    print("=" * 100)
    print("FINAL RESULT")

    if fake_tested:

        fake_recall = (
            fake_correct
            / fake_tested
            * 100
        )

        print(
            f"FAKE Recall : "
            f"{fake_recall:.1f}% "
            f"({fake_correct}/{fake_tested})"
        )

    if real_tested:

        real_tnr = (
            real_correct
            / real_tested
            * 100
        )

        print(
            f"REAL TNR    : "
            f"{real_tnr:.1f}% "
            f"({real_correct}/{real_tested})"
        )

    total_correct = (
        fake_correct
        + real_correct
    )

    total_tested = (
        fake_tested
        + real_tested
    )

    if total_tested:

        accuracy = (
            total_correct
            / total_tested
            * 100
        )

        print(
            f"Accuracy    : "
            f"{accuracy:.1f}% "
            f"({total_correct}/{total_tested})"
        )

    print("=" * 100)


if __name__ == "__main__":
    run_evaluation()