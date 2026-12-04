"""
현재 앱의 고정 판정 규칙을 추출된 시퀀스 위에서 그대로 재생해 baseline 수치를 낸다.

재현하는 것 (FrameStorageService.kt / VerdictAggregator.kt / DetectorConfig.kt):
  - 샘플 간격: 200ms 버스트 → (얼굴 12개 또는 45장) 이후 1초 → 15장마다 1.5배, 최대 4초
  - 판정: 얼굴 5개 모이면 첫 판정, 15장 분석했는데 얼굴 0이면 NO_FACE
  - 점수: 12장까지 상위 5개 평균, 이후 상위 5/12 평균. 임계값 0.464 이상이면 FAKE
  - 최대 90장 분석 후 확정

이 수치가 RL 정책이 이겨야 할 기준선이다.

사용 예
  python eval_fixed_rule.py out/celebdf.jsonl
  python eval_fixed_rule.py out/celebdf.jsonl --threshold 0.3     # 임계값만 바꿔 보기
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

NUM_SAMPLED_FRAMES = 12
TOP_K = 5
VIDEO_THRESHOLD = 0.4640940416336058
MIN_FACES_FOR_VERDICT = 5
SETTLE_AFTER_FRAMES = 15
MAX_ANALYZED_FRAMES = 90
BURST_INTERVAL_MS = 200
BURST_FRAMES = 45
STEADY_INTERVAL_MS = 1000
DECIMATE_EVERY = 15
DECIMATE_FACTOR = 1.5
MAX_SAMPLE_INTERVAL_MS = 4000


def top_count(total: int) -> int:
    if total <= NUM_SAMPLED_FRAMES:
        return min(TOP_K, total)
    return (total * TOP_K + NUM_SAMPLED_FRAMES - 1) // NUM_SAMPLED_FRAMES


def video_score(logits: list[float]) -> float | None:
    if not logits:
        return None
    s = sorted(logits, reverse=True)[: top_count(len(logits))]
    return sum(s) / len(s)


class FrameClock:
    """
    시퀀스(고정 fps로 뽑힌 프레임)에서 '다음 샘플 시각 이후 첫 프레임'을 꺼내 준다.
    RL 환경에서도 같은 클래스를 써서 간격 선택을 흉내 낸다.
    """

    def __init__(self, frames: list[dict]):
        self.frames = frames
        self.i = 0

    def next_at(self, t_ms: float) -> dict | None:
        while self.i < len(self.frames) and self.frames[self.i]["t_ms"] < t_ms:
            self.i += 1
        if self.i >= len(self.frames):
            return None
        f = self.frames[self.i]
        self.i += 1
        return f


def replay_fixed_rule(frames: list[dict], threshold: float) -> dict:
    clock = FrameClock(frames)
    logits: list[float] = []
    analyzed = 0
    interval = BURST_INTERVAL_MS
    burst = True
    t = 0.0
    first = None          # (state, t_ms, analyzed)
    history = []          # 판정이 바뀐 기록
    state = "ANALYZING"

    while analyzed < MAX_ANALYZED_FRAMES:
        f = clock.next_at(t)
        if f is None:
            break
        analyzed += 1
        if f["logit"] is not None:
            logits.append(f["logit"])
        score = video_score(logits)
        settled = analyzed >= SETTLE_AFTER_FRAMES
        if score is not None and (len(logits) >= MIN_FACES_FOR_VERDICT or settled):
            new = "FAKE" if score >= threshold else "REAL"
        elif score is None and settled:
            new = "NO_FACE"
        else:
            new = "ANALYZING"
        if new != state:
            history.append(new)
            state = new
            if first is None and new != "ANALYZING":
                first = (new, f["t_ms"], analyzed)

        # advanceSampling
        if burst:
            if len(logits) >= NUM_SAMPLED_FRAMES or analyzed >= BURST_FRAMES:
                burst = False
                interval = STEADY_INTERVAL_MS
        elif analyzed % DECIMATE_EVERY == 0:
            interval = min(int(interval * DECIMATE_FACTOR), MAX_SAMPLE_INTERVAL_MS)
        t = f["t_ms"] + interval

    return {
        "final": state,
        "final_score": video_score(logits),
        "first": first,
        "analyzed": analyzed,
        "faces": len(logits),
        "flips": max(0, len([h for h in history if h in ("REAL", "FAKE")]) - 1),
    }


def summarize(rows: list[dict], threshold: float):
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)

    hdr = (f"{'condition':16s} {'n':>4s} {'noface':>6s} | {'first_acc':>9s} {'first_s':>7s} {'first_fr':>8s} | "
           f"{'final_acc':>9s} {'FPR(real)':>9s} {'TPR(fake)':>9s} {'frames':>6s} {'flips':>5s}")
    print(f"threshold = {threshold}")
    print(hdr)
    print("-" * len(hdr))
    for cond, rs in sorted(by_cond.items()):
        res = [(r["label"], replay_fixed_rule(r["frames"], threshold)) for r in rs]
        judged = [(y, o) for y, o in res if o["final"] in ("REAL", "FAKE")]
        noface = len(res) - len(judged)
        fj = [(y, o) for y, o in judged if o["first"] and o["first"][0] in ("REAL", "FAKE")]

        def acc(pairs, key):
            if not pairs:
                return math.nan
            return sum((key(o) == "FAKE") == (y == 1) for y, o in pairs) / len(pairs)

        first_acc = acc(fj, lambda o: o["first"][0])
        final_acc = acc(judged, lambda o: o["final"])
        reals = [o for y, o in judged if y == 0]
        fakes = [o for y, o in judged if y == 1]
        fpr = sum(o["final"] == "FAKE" for o in reals) / len(reals) if reals else math.nan
        tpr = sum(o["final"] == "FAKE" for o in fakes) / len(fakes) if fakes else math.nan
        mean = lambda xs: sum(xs) / len(xs) if xs else math.nan
        print(f"{cond:16s} {len(res):4d} {noface:6d} | {first_acc:9.3f} "
              f"{mean([o['first'][1] / 1000 for _, o in fj]):7.2f} {mean([o['first'][2] for _, o in fj]):8.1f} | "
              f"{final_acc:9.3f} {fpr:9.3f} {tpr:9.3f} {mean([o['analyzed'] for _, o in judged]):6.1f} "
              f"{mean([o['flips'] for _, o in judged]):5.2f}")
    print()
    print("first_*: 처음 띄운 판정 기준 (정확도 / 영상 시작 후 초 / 분석 프레임 수)")
    print("final_*: 분석 종료 시점 판정 기준. FPR = 진짜 영상을 AI로 오판한 비율")
    print("flips  : 첫 판정 이후 REAL↔FAKE가 뒤집힌 평균 횟수 (사용자 입장에서 판정이 흔들린 정도)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequences", nargs="+")
    ap.add_argument("--threshold", type=float, default=VIDEO_THRESHOLD)
    args = ap.parse_args()
    rows = []
    for p in args.sequences:
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(l) for l in f if l.strip()]
    summarize(rows, args.threshold)


if __name__ == "__main__":
    main()
