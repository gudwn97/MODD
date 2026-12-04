"""
영상별 프레임 logit + 품질 지표 시퀀스 추출 (RL 판정 정책 학습용 데이터)

앱의 탐지 파이프라인을 PC에서 그대로 재현해 영상마다 시간순 프레임 기록을 만든다.
  프레임 → 가장 큰 얼굴(MTCNN) → 박스 안쪽 15% 크롭 → PIL bilinear 224 → ImageNet 정규화 → raw logit

화질 조건(유튜브 재인코딩 흉내)을 진짜/가짜 영상에 똑같이 걸어서, 같은 영상의 여러 화질 버전을 만든다.
RL 에이전트는 이 시퀀스를 재생하는 시뮬레이터에서 "이 프레임을 쓸지 / 더 볼지 / 판정할지"를 배운다.

품질 지표는 모두 앱(Kotlin)에서 싸게 계산할 수 있는 것만 쓴다. 학습한 정책을 앱에 그대로 옮기기 위해서다.

사용 예
  # 1) 공개 데이터셋 영상 (폴더 구조: <root>/real/*.mp4, <root>/fake/*.mp4)
  python extract_sequences.py videos --root data/celebdf_subset --out out/celebdf.jsonl

  # 2) 앱 수집 모드로 모은 유튜브 세션 (라벨 CSV: session_id,label  / label: 0=real, 1=fake)
  python extract_sequences.py sessions --root captures --labels session_labels.csv --out out/youtube.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image

# ---------------------------------------------------------------------------
# 앱 계약 (DetectorConfig.kt / inference.py와 같아야 함)
# ---------------------------------------------------------------------------
INPUT_SIZE = 224
FACE_INNER_CROP_RATIO = 0.15
MIN_FACE_SIZE_PX = 50
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ---------------------------------------------------------------------------
# 화질 조건 — 진짜/가짜 모두에 똑같이 적용
#   height: 세로 해상도 상한 (원본이 더 작으면 그대로), crf: x264 품질 (클수록 저화질)
# ---------------------------------------------------------------------------
CONDITIONS: dict[str, dict | None] = {
    "clean": None,                              # 재인코딩 없음
    "yt1080": {"height": 1080, "crf": 23},      # 유튜브 고화질 수준
    "yt720": {"height": 720, "crf": 27},
    "yt360": {"height": 360, "crf": 31},
    "yt240_low": {"height": 240, "crf": 36},    # 저속망/미리보기 수준
}
DEFAULT_CONDITIONS = ["clean", "yt720", "yt360", "yt240_low"]


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
class StudentModel(torch.nn.Module):
    """체크포인트 키가 'model.' 접두사를 가지므로 같은 구조로 감싼다."""

    def __init__(self):
        super().__init__()
        self.model = torchvision.models.mobilenet_v3_large(weights=None, num_classes=1)

    def forward(self, x):
        return self.model(x).squeeze(1)


def load_model(path: str, device: str) -> StudentModel:
    model = StudentModel()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval().to(device)


# ---------------------------------------------------------------------------
# 앱과 같은 계산
# ---------------------------------------------------------------------------
def inner_crop(box, frame_w: int, frame_h: int):
    """FaceGeometry.innerCrop 미러. 너무 작거나 비면 None."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < MIN_FACE_SIZE_PX or bh < MIN_FACE_SIZE_PX:
        return None
    left = max(0, int(round(x1 + bw * FACE_INNER_CROP_RATIO)))
    top = max(0, int(round(y1 + bh * FACE_INNER_CROP_RATIO)))
    right = min(frame_w, int(round(x2 - bw * FACE_INNER_CROP_RATIO)))
    bottom = min(frame_h, int(round(y2 - bh * FACE_INNER_CROP_RATIO)))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def to_model_input(face_rgb: np.ndarray) -> np.ndarray:
    """PIL bilinear 224 (앱의 PilResize와 비트 단위 동일) + ImageNet 정규화 → CHW float32"""
    img = Image.fromarray(face_rgb).resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.transpose(2, 0, 1)


def luma_grid(rgb: np.ndarray, max_edge: int = 128) -> np.ndarray:
    """FrameQuality.toGrayGrid 근사: 128 이하 격자로 줄인 정수 luma"""
    h, w = rgb.shape[:2]
    gw, gh = min(w, max_edge), min(h, max_edge)
    small = cv2.resize(rgb, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.int32)
    return (small[..., 0] * 299 + small[..., 1] * 587 + small[..., 2] * 114) // 1000


def face_grid(rgb: np.ndarray, size: int = 64) -> np.ndarray:
    """얼굴 크롭을 고정 64x64 luma로. 얼굴 크기가 달라도 선명도를 비교할 수 있게 한다."""
    small = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.int32)
    return (small[..., 0] * 299 + small[..., 1] * 587 + small[..., 2] * 114) // 1000


def laplacian_variance(gray: np.ndarray) -> float:
    """FrameQuality.laplacianVariance 미러 (4-이웃 라플라시안 분산)"""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    g = gray.astype(np.float64)
    lap = -4 * g[1:-1, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1]
    return float(lap.var())


def blockiness(gray_full: np.ndarray, left: int, top: int, right: int, bottom: int) -> float:
    """
    8x8 블록 경계 단차 / 블록 내부 단차. 1보다 클수록 압축 블록이 두드러진다.
    프레임 원점 기준 8픽셀 격자로 계산 (디코딩된 영상의 블록 격자와 맞추기 위해).
    """
    region = gray_full[top:bottom, left:right].astype(np.float32)
    if region.shape[0] < 16 or region.shape[1] < 16:
        return 1.0
    dx = np.abs(np.diff(region, axis=1))  # dx[:, j] = |p[j+1] - p[j]|
    cols = np.arange(left, right - 1)
    on_edge = ((cols + 1) % 8) == 0
    if on_edge.sum() == 0 or (~on_edge).sum() == 0:
        return 1.0
    edge = dx[:, on_edge].mean()
    inner = dx[:, ~on_edge].mean() + 1e-3
    return float(edge / inner)


# ---------------------------------------------------------------------------
# 프레임 공급
# ---------------------------------------------------------------------------
def transcode(src: Path, cond: dict, workdir: Path) -> Path:
    """ffmpeg로 유튜브식 재인코딩. 원본보다 키우지는 않는다."""
    out = workdir / f"{src.stem}_{cond['height']}_{cond['crf']}.mp4"
    h = cond["height"]
    vf = f"scale=-2:'min({h},ih)'"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
        "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(cond["crf"]),
        "-pix_fmt", "yuv420p", "-an", str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


def iter_video_frames(path: Path, fps: float, max_seconds: float):
    """fps 간격으로 (t_ms, RGB) 를 낸다. 앱의 버스트 간격(200ms)과 맞추려면 fps=5."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"열 수 없음: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step_ms = 1000.0 / fps
    next_t = 0.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx * 1000.0 / src_fps
            idx += 1
            if t > max_seconds * 1000:
                break
            if t + 1e-6 < next_t:
                continue
            next_t += step_ms
            yield int(round(t)), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def iter_session_frames(session_dir: Path):
    """앱 수집 세션: frames.jsonl 순서대로 (position_ms, RGB)"""
    manifest = session_dir / "frames.jsonl"
    with manifest.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            img = cv2.imread(str(session_dir / rec["file"]))
            if img is None:
                continue
            t = rec.get("position_ms")
            if t is None or t < 0:
                t = rec.get("elapsed_ms", 0)
            yield int(t), cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# 한 영상 처리
# ---------------------------------------------------------------------------
@dataclass
class Extractor:
    model: StudentModel
    mtcnn: object
    device: str
    batch: int = 32

    def detect_largest(self, rgb: np.ndarray):
        boxes, probs = self.mtcnn.detect(Image.fromarray(rgb))
        if boxes is None:
            return None, None
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        i = int(np.argmax(areas))
        return boxes[i].tolist(), float(probs[i])

    def process(self, frames) -> list[dict]:
        records, inputs, owners = [], [], []
        for t_ms, rgb in frames:
            h, w = rgb.shape[:2]
            frame_gray = luma_grid(rgb)
            rec = {
                "t_ms": t_ms,
                "frame_h": h,
                "frame_sharp": round(laplacian_variance(frame_gray), 2),
                "logit": None,
            }
            box, prob = self.detect_largest(rgb)
            crop = inner_crop(box, w, h) if box is not None else None
            if crop is not None:
                l, t, r, b = crop
                face = rgb[t:b, l:r]
                c = rgb.astype(np.int32)
                full_gray = (c[..., 0] * 299 + c[..., 1] * 587 + c[..., 2] * 114) // 1000
                rec.update(
                    face_w=r - l,
                    face_h=b - t,
                    face_area_ratio=round((r - l) * (b - t) / (w * h), 4),
                    det_prob=round(prob, 4),  # 참고용: ML Kit FAST 모드는 확률을 주지 않음
                    face_sharp=round(laplacian_variance(face_grid(face)), 2),
                    face_block=round(blockiness(full_gray, l, t, r, b), 3),
                )
                inputs.append(to_model_input(face))
                owners.append(len(records))
            records.append(rec)

        for s in range(0, len(inputs), self.batch):
            x = torch.from_numpy(np.stack(inputs[s:s + self.batch])).to(self.device)
            with torch.no_grad():
                logits = self.model(x).float().cpu().numpy()
            for j, v in enumerate(logits):
                records[owners[s + j]]["logit"] = round(float(v), 5)
        return records


# ---------------------------------------------------------------------------
# 입력 수집
# ---------------------------------------------------------------------------
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def list_videos(root: Path, csv_path: Path | None):
    if csv_path:
        with csv_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                yield Path(row["path"]) if Path(row["path"]).is_absolute() else root / row["path"], int(row["label"])
        return
    # 최상위 하위 폴더 이름에 'real'이 들어가면 진짜(0), 아니면 가짜(1)
    #   data/real, data/fake/...  또는  data/REAL, data/BlendFace, data/UniFace ... 둘 다 된다
    for d in sorted(x for x in root.iterdir() if x.is_dir()):
        label = 0 if "real" in d.name.lower() else 1
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() in VIDEO_EXT:
                yield p, label


def load_done(out: Path) -> set[tuple[str, str]]:
    done = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["video_id"], r["condition"]))
                except Exception:
                    pass
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["videos", "sessions"])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--weights", default="deepfake_mobilenetv3_large_final.pth")
    ap.add_argument("--csv", type=Path, help="videos: path,label 목록 (없으면 real/ fake/ 폴더 사용)")
    ap.add_argument("--labels", type=Path, help="sessions: session_id,label CSV")
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS),
                    help=f"쉼표 구분. 가능: {','.join(CONDITIONS)}")
    ap.add_argument("--fps", type=float, default=5.0, help="샘플링 fps (앱 버스트 간격 200ms = 5)")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from facenet_pytorch import MTCNN  # PC 기준 파이프라인과 같은 검출기

    model = load_model(args.weights, args.device)
    mtcnn = MTCNN(keep_all=True, device=args.device)
    ex = Extractor(model, mtcnn, args.device)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.out)
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in conds:
        if c not in CONDITIONS:
            sys.exit(f"알 수 없는 조건: {c}")

    with args.out.open("a", encoding="utf-8") as fout:
        if args.source == "sessions":
            if not args.labels:
                sys.exit("sessions 모드는 --labels 가 필요합니다")
            with args.labels.open(encoding="utf-8") as f:
                labels = {r["session_id"]: int(r["label"]) for r in csv.DictReader(f)}
            for sid, label in labels.items():
                if (sid, "youtube_capture") in done:
                    continue
                sdir = args.root / sid
                if not (sdir / "frames.jsonl").exists():
                    print(f"[건너뜀] {sid}: frames.jsonl 없음")
                    continue
                t0 = time.time()
                frames = ex.process(iter_session_frames(sdir))
                write(fout, sid, label, "youtube_capture", "app_session", frames, t0)
            return

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for path, label in list_videos(args.root, args.csv):
                vid = str(path.relative_to(args.root)) if path.is_relative_to(args.root) else path.name
                for c in conds:
                    if (vid, c) in done:
                        continue
                    t0 = time.time()
                    try:
                        src = path if CONDITIONS[c] is None else transcode(path, CONDITIONS[c], tmp)
                        frames = ex.process(iter_video_frames(src, args.fps, args.max_seconds))
                    except Exception as e:  # 깨진 영상 하나로 전체가 멈추지 않게
                        print(f"[실패] {vid} {c}: {e}")
                        continue
                    finally:
                        for p in tmp.iterdir():
                            p.unlink()
                    write(fout, vid, label, c, "video", frames, t0)


def write(fout, vid, label, cond, source, frames, t0):
    n_face = sum(r["logit"] is not None for r in frames)
    fout.write(json.dumps({
        "video_id": vid, "label": label, "condition": cond, "source": source,
        "n_frames": len(frames), "n_faces": n_face, "frames": frames,
    }, ensure_ascii=False) + "\n")
    fout.flush()
    print(f"{vid:40s} {cond:15s} label={label} frames={len(frames):3d} faces={n_face:3d} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
