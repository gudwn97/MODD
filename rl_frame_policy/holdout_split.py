"""
Celeb-DF++ 영상을 학생 모델 학습 사용 여부로 나눈다 (train_manifest.csv 기준).

  train            : 학습에 쓴 영상 (같은 조작 방식 + 같은 파일 이름)
  unseen_identity  : 학습에 한 번도 안 나온 인물만 등장하는 영상  ← 최종 평가용 (가장 깨끗함)
  seen_identity    : 학습에 안 쓴 영상이지만, 학습에 나온 인물이 들어 있음 ← RL 정책 학습용

인물 번호는 파일 이름의 idNN 에서 읽는다 (real: id10_0003.mp4, fake: id17_id30_0006.mp4).
가짜 영상 파일 이름은 조작 방식끼리 겹치므로 (조작 방식 폴더, 파일 이름) 쌍으로 비교한다.

사용 예
  python holdout_split.py --dataset D:/Celeb-DF++ --manifest train_manifest.csv --out splits.csv
  → splits.csv 를 열어 group 별로 골라 쓰거나, 바로 extract_sequences.py --csv 로 넘긴다
     (extract_sequences.py 는 path,label 열만 읽는다)
"""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def ids_of(name: str) -> set[int]:
    return {int(x) for x in re.findall(r"id(\d+)", name)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path, help="Celeb-DF++ 최상위 폴더")
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--real-keyword", default="real", help="폴더 이름에 이 글자가 있으면 진짜(0)로 본다")
    args = ap.parse_args()

    with args.manifest.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    used = {(r["method"].lower(), r["file"]) for r in rows}
    used_real_names = {r["file"] for r in rows if r["method"].upper() == "REAL"}
    train_ids = set().union(*(ids_of(r["file"]) for r in rows))
    print(f"학습에 쓴 영상 {len(rows)}개, 등장 인물 {len(train_ids)}명")

    out_rows = []
    for p in sorted(args.dataset.rglob("*")):
        if p.suffix.lower() not in VIDEO_EXT:
            continue
        rel = p.relative_to(args.dataset)
        is_real = any(args.real_keyword in part.lower() for part in rel.parts[:-1])
        # 조작 방식 = 경로 중 manifest의 method 이름과 일치하는 폴더 (없으면 바로 위 폴더)
        parts_lower = [x.lower() for x in rel.parts[:-1]]
        method = next((m for m, _ in used if m in parts_lower), parts_lower[-1] if parts_lower else "")
        if is_real:
            in_train = p.name in used_real_names
        else:
            in_train = (method, p.name) in used
        ids = ids_of(p.name)
        if in_train:
            group = "train"
        elif ids and not (ids & train_ids):
            group = "unseen_identity"
        else:
            group = "seen_identity"
        out_rows.append({
            "path": rel.as_posix(), "label": 0 if is_real else 1,
            "method": "REAL" if is_real else method, "group": group,
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "method", "group"])
        w.writeheader()
        w.writerows(out_rows)

    c = Counter((r["group"], r["method"]) for r in out_rows)
    print(f"\n{'group':18s} {'method':22s} 개수")
    for (g, m), n in sorted(c.items()):
        print(f"{g:18s} {m:22s} {n}")
    found_train = sum(r["group"] == "train" for r in out_rows)
    if found_train != len(rows):
        print(f"\n주의: manifest에는 {len(rows)}개인데 폴더에서 찾은 학습 영상은 {found_train}개 "
              f"(폴더 이름이 manifest의 method와 다르면 --real-keyword 나 폴더 이름을 확인)")


if __name__ == "__main__":
    main()
