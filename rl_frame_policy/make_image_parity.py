"""Kotlin RlImageStats 검증용: 여러 크기의 이미지에 대해 Python(OpenCV)으로 계산한 선명도를 저장한다."""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from extract_sequences import face_grid, laplacian_variance, luma_grid  # noqa: E402

rng = np.random.default_rng(0)
cases = []
for (h, w) in [(150, 200), (64, 64), (40, 50), (300, 500), (97, 131)]:
    base = rng.integers(0, 256, size=(h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    img = np.clip(img.astype(int) + rng.integers(-20, 21, size=img.shape), 0, 255).astype(np.uint8)  # RGB
    argb = ((0xFF << 24) | (img[..., 0].astype(np.int64) << 16) | (img[..., 1].astype(np.int64) << 8)
            | img[..., 2].astype(np.int64))
    argb = np.where(argb >= 2**31, argb - 2**32, argb)  # Kotlin Int 범위
    cases.append({
        "w": w, "h": h, "argb": argb.flatten().tolist(),
        "face_sharp": laplacian_variance(face_grid(img)),
        "frame_sharp": laplacian_variance(luma_grid(img)),
    })
out = sys.argv[1] if len(sys.argv) > 1 else "rl_image_parity.json"
json.dump({"cases": cases}, open(out, "w"))
print(f"{len(cases)}개 → {out}")
