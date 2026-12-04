"""
baseline 결과 진단: 모델 자체가 약한지, 임계값이 안 맞는지, 앱 규칙이 문제인지 가른다.

  1) 프레임 AUC        : 프레임 한 장 단위로 진짜/가짜를 얼마나 잘 가르는지 (임계값 무관)
  2) PC 규칙 (12장 균등): inference.py처럼 영상 전체에서 고르게 12장 → 상위 5개 평균
  3) 앱 규칙 (앞부분)   : eval_fixed_rule.py와 같은 재생 결과
  각 규칙마다 AUC, 임계값 0.464 정확도, 최적 임계값과 그때 정확도를 낸다.
  4) 조작 방식별 결과 (앱 규칙, 임계값 0.464)

사용 예
  python diagnose.py out/celebdf_train.jsonl
"""

import argparse
import json
import math
from collections import defaultdict

from eval_fixed_rule import VIDEO_THRESHOLD, replay_fixed_rule, video_score


def auc(scores, labels):
    """Mann-Whitney U 기반 ROC AUC (동점은 평균 순위)"""
    pairs = sorted(zip(scores, labels))
    n = len(pairs)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    pos = sum(l for _, l in pairs)
    neg = n - pos
    if pos == 0 or neg == 0:
        return math.nan
    rpos = sum(r for r, (_, l) in zip(ranks, pairs) if l == 1)
    return (rpos - pos * (pos + 1) / 2) / (pos * neg)


def acc_at(scores, labels, th):
    return sum((s >= th) == (l == 1) for s, l in zip(scores, labels)) / len(scores)


def best_threshold(scores, labels):
    cands = sorted(set(scores))
    best = (0, VIDEO_THRESHOLD)
    for th in cands:
        a = acc_at(scores, labels, th)
        if a > best[0]:
            best = (a, th)
    return best


def pc_rule_score(frames):
    """inference.py 근사: 전체 프레임에서 고르게 12장 → 얼굴 있는 것 중 상위 5개 평균"""
    n = len(frames)
    if n == 0:
        return None
    idx = sorted({round(i * (n - 1) / 11) for i in range(12)}) if n >= 12 else range(n)
    logits = [frames[i]["logit"] for i in idx if frames[i]["logit"] is not None]
    if not logits:
        return None
    top = sorted(logits, reverse=True)[:5]
    return sum(top) / len(top)


def method_of(video_id: str) -> str:
    return video_id.replace("\\", "/").split("/")[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequences", nargs="+")
    args = ap.parse_args()
    rows = []
    for p in args.sequences:
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(l) for l in f if l.strip()]

    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)

    print("=" * 100)
    print("1~3) 규칙별 판별력  (AUC: 0.5=찍기, 1.0=완벽 / acc@0.464: 현재 임계값 / best: 최적 임계값)")
    print("=" * 100)
    print(f"{'condition':12s} {'frame_AUC':>9s} | {'PC12_AUC':>8s} {'acc@.464':>8s} {'best_acc':>8s} {'best_th':>7s} | "
          f"{'APP_AUC':>7s} {'acc@.464':>8s} {'best_acc':>8s} {'best_th':>7s} | {'real_logit':>10s} {'fake_logit':>10s}")
    for cond, rs in sorted(by_cond.items()):
        fs, fl = [], []
        for r in rs:
            for f in r["frames"]:
                if f["logit"] is not None:
                    fs.append(f["logit"])
                    fl.append(r["label"])
        pc = [(pc_rule_score(r["frames"]), r["label"]) for r in rs]
        pc = [(s, l) for s, l in pc if s is not None]
        app = [(replay_fixed_rule(r["frames"], VIDEO_THRESHOLD)["final_score"], r["label"]) for r in rs]
        app = [(s, l) for s, l in app if s is not None]

        def block(pairs):
            s = [p[0] for p in pairs]
            l = [p[1] for p in pairs]
            b = best_threshold(s, l)
            return f"{auc(s, l):8.3f} {acc_at(s, l, VIDEO_THRESHOLD):8.3f} {b[0]:8.3f} {b[1]:7.2f}"

        mean = lambda xs: sum(xs) / len(xs) if xs else math.nan
        rmean = mean([s for s, l in zip(fs, fl) if l == 0])
        fmean = mean([s for s, l in zip(fs, fl) if l == 1])
        print(f"{cond:12s} {auc(fs, fl):9.3f} | {block(pc)} | {block(app)[1:]} | {rmean:10.3f} {fmean:10.3f}")

    print()
    print("=" * 100)
    print("4) 조작 방식별 (앱 규칙, 임계값 0.464): REAL은 AI로 오판한 비율(FPR), 가짜는 잡아낸 비율(TPR)")
    print("=" * 100)
    methods = sorted({method_of(r["video_id"]) for r in rows})
    conds = sorted(by_cond)
    print(f"{'method':18s}" + "".join(f"{c:>12s}" for c in conds))
    for m in methods:
        line = f"{m:18s}"
        for c in conds:
            outs = [replay_fixed_rule(r["frames"], VIDEO_THRESHOLD) for r in by_cond[c] if method_of(r["video_id"]) == m]
            outs = [o for o in outs if o["final"] in ("REAL", "FAKE")]
            rate = sum(o["final"] == "FAKE" for o in outs) / len(outs) if outs else math.nan
            line += f"{rate:12.3f}"
        print(line)

    print()
    print("영상 길이(시퀀스 프레임 수, 5fps 기준) 평균:",
          f"{sum(r['n_frames'] for r in rows) / len(rows):.1f}",
          "/ 얼굴 잡힌 비율:", f"{sum(r['n_faces'] for r in rows) / max(1, sum(r['n_frames'] for r in rows)):.3f}")


if __name__ == "__main__":
    main()
