"""
2단계: 품질 인지 판정 정책 학습과 평가 (기본: Fitted Q-Iteration, 옵션: PPO)

에이전트는 영상 프레임을 200ms마다 하나씩 받으며 매번 고른다.
  0 CONTINUE  한 장 더 본다 (프레임 비용)
  1 REAL      "AI 미검출"로 판정하고 끝낸다
  2 FAKE      "AI 의심"으로 판정하고 끝낸다
  3 ABSTAIN   "판단 어려움(화질 낮음)"으로 끝낸다

보상: 맞으면 +1, 진짜를 AI로 오판(오탐) -2, 가짜를 놓침 -1.5, 판단 보류 -0.2, 프레임 한 장 -0.02
     (값은 옵션으로 바꿀 수 있다. 오탐을 더 무겁게 둔 이유: 멀쩡한 영상에 'AI 의심'을 띄우는 게 더 해롭다)

입력 특징은 모두 앱에서 계산 가능한 값이다 (logit 통계 + 얼굴 선명도/블록/크기 + 해상도).

비교 대상 (모두 학습 세트에서 파라미터를 맞추고, 따로 떼어 둔 테스트 세트에서 평가):
  app_fixed      현재 앱 규칙 그대로 (임계값 0.464)
  app_tuned      현재 앱 규칙 + 학습 세트 최적 임계값
  sequential     규칙 기반 조기 종료: 얼굴 m장 이후 점수가 임계값±δ 밖이면 판정, 끝까지 애매하면 보류
  rl             이 스크립트로 학습한 정책

사용 예
  python rl_policy.py train --data out/celebdf_train.jsonl --out runs/v1
  python rl_policy.py eval  --run runs/v1 --data out/youtube.jsonl      # 다른 데이터로 평가
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from eval_fixed_rule import VIDEO_THRESHOLD, replay_fixed_rule, video_score

MAX_FRAMES = 90
MIN_DECISION_FRAMES = 5   # 앱도 얼굴 5장 전에는 판정을 안 띄운다. 1장 보고 찍거나 바로 보류하는 퇴화 정책 방지
CONTINUE, REAL, FAKE, ABSTAIN = 0, 1, 2, 3
ACTION_NAMES = ["CONTINUE", "REAL", "FAKE", "ABSTAIN"]

FEATURE_NAMES = [
    "t_frac", "face_ratio", "log_faces", "has_face",
    "score_topk", "mean", "std", "max", "min", "last", "last3", "frac_above",
    "face_sharp", "face_area", "frame_sharp",
]
# 화면 캡처(앱)에서도 같은 의미를 갖는 값만 쓴다.
#   쓰지 않는 것: frame_h, face_w (영상 해상도가 아니라 폰 화면 크기에 따라 달라짐),
#                face_block (화면에 맞춰 확대되면 8x8 압축 격자가 사라짐)
#   face_sharp  : 얼굴을 64x64로 줄인 뒤의 선명도 → 확대돼도 흐린 얼굴은 흐리게 나옴
#   face_area   : 얼굴 크롭 넓이 / 프레임 넓이의 제곱근 → 화면 크기와 무관


# ---------------------------------------------------------------------------
# 특징: 앞에서부터 t장 본 시점의 상태 (앱 RlVerdictPolicy.kt 와 같은 식)
# ---------------------------------------------------------------------------
def prefix_features(frames: list[dict], th: float = VIDEO_THRESHOLD) -> np.ndarray:
    L = min(len(frames), MAX_FRAMES)
    out = np.zeros((L, len(FEATURE_NAMES)), dtype=np.float32)
    logits: list[float] = []
    q_sharp, q_area, f_sharp = [], [], []
    for t in range(L):
        f = frames[t]
        if f["logit"] is not None:
            logits.append(f["logit"])
            q_sharp.append(math.log1p(f.get("face_sharp", 0.0)) / 7.0)
            q_area.append(math.sqrt(max(f.get("face_area_ratio", 0.0), 0.0)))
        f_sharp.append(math.log1p(f.get("frame_sharp", 0.0)) / 8.0)
        n = t + 1
        k = len(logits)
        row = [n / MAX_FRAMES, k / n, math.log1p(k) / math.log1p(MAX_FRAMES), 1.0 if k else 0.0]
        if k:
            a = np.asarray(logits, dtype=np.float64)
            row += [
                video_score(logits) - th, a.mean() - th, a.std(), a.max() - th, a.min() - th,
                a[-1] - th, a[-3:].mean() - th, float((a >= th).mean()),
                float(np.mean(q_sharp)), float(np.mean(q_area)),
            ]
        else:
            row += [0.0] * 8 + [0.0, 0.0]
        row += [float(np.mean(f_sharp))]
        out[t] = row
    return np.clip(out, -5, 5)


def load_rows(paths) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(l) for l in f if l.strip()]
    return [r for r in rows if r["n_frames"] > 0]


class Bank:
    """시퀀스들의 특징을 (S, 90, F) 텐서로 미리 계산해 둔다."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        S, F = len(rows), len(FEATURE_NAMES)
        self.x = np.zeros((S, MAX_FRAMES, F), dtype=np.float32)
        self.len = np.zeros(S, dtype=np.int64)
        self.y = np.array([r["label"] for r in rows], dtype=np.int64)
        for i, r in enumerate(rows):
            feats = prefix_features(r["frames"])
            self.x[i, : len(feats)] = feats
            self.len[i] = len(feats)
        self.xt = torch.from_numpy(self.x)


def split_rows(rows, val_frac=0.2, test_frac=0.2, seed=0):
    """
    원본 영상(video_id) 단위로 train / val / test 분리 — 같은 영상의 화질 버전이 갈라지지 않게.
    val: 학습 중 가장 좋은 체크포인트 고르기 / test: 최종 보고용 (학습·선택에 전혀 안 씀)
    """
    vids = sorted({r["video_id"] for r in rows})
    random.Random(seed).shuffle(vids)
    nv, nt = int(len(vids) * val_frac), int(len(vids) * test_frac)
    val, test = set(vids[:nv]), set(vids[nv:nv + nt])
    return ([r for r in rows if r["video_id"] not in val and r["video_id"] not in test],
            [r for r in rows if r["video_id"] in val],
            [r for r in rows if r["video_id"] in test])


# ---------------------------------------------------------------------------
# 보상
# ---------------------------------------------------------------------------
class Reward:
    def __init__(self, correct=1.0, false_alarm=-2.0, miss=-1.5, abstain=-0.2, frame_cost=0.02):
        self.correct, self.false_alarm, self.miss = correct, false_alarm, miss
        self.abstain, self.frame_cost = abstain, frame_cost

    def terminal(self, action: np.ndarray, y: np.ndarray) -> np.ndarray:
        r = np.full(action.shape, self.abstain, dtype=np.float32)
        r[(action == FAKE) & (y == 1)] = self.correct
        r[(action == REAL) & (y == 0)] = self.correct
        r[(action == FAKE) & (y == 0)] = self.false_alarm
        r[(action == REAL) & (y == 1)] = self.miss
        return r

    def to_dict(self):
        return vars(self)


# ---------------------------------------------------------------------------
# 정책
# ---------------------------------------------------------------------------
class Policy(nn.Module):
    def __init__(self, n_in=len(FEATURE_NAMES), hidden=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, 4)
        self.v = nn.Linear(hidden, 1)
        # 탐색 초기화: 처음엔 거의 항상 '한 장 더 보기'를 고르게 해서
        # 증거가 쌓이면 판정이 좋아진다는 걸 먼저 경험하게 한다 (안 하면 1장 만에 찍는 정책에 갇힘)
        with torch.no_grad():
            self.pi.weight.mul_(0.01)
            self.pi.bias.copy_(torch.tensor([2.0, 0.0, 0.0, 0.0]))

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


def action_mask(obs: torch.Tensor) -> torch.Tensor:
    """MIN_DECISION_FRAMES장 전에는 계속 보기만, 얼굴을 한 번도 못 봤으면 REAL/FAKE 금지"""
    m = torch.ones(obs.shape[0], 4, dtype=torch.bool)
    seen = torch.round(obs[:, FEATURE_NAMES.index("t_frac")] * MAX_FRAMES)
    early = seen < MIN_DECISION_FRAMES
    m[early, REAL] = False
    m[early, FAKE] = False
    m[early, ABSTAIN] = False
    no_face = obs[:, FEATURE_NAMES.index("has_face")] < 0.5
    m[no_face, REAL] = False
    m[no_face, FAKE] = False
    return m


def run_episodes(policy, bank: Bank, idx: np.ndarray, reward: Reward, greedy: bool):
    """idx의 시퀀스들을 동시에 진행. 반환: 학습용 궤적 + 에피소드 결과"""
    B = len(idx)
    pos = np.zeros(B, dtype=np.int64)
    alive = np.ones(B, dtype=bool)
    lengths = bank.len[idx]
    ys = bank.y[idx]
    traj = {k: [] for k in ("obs", "act", "logp", "val", "rew", "alive", "mask")}
    final_action = np.full(B, ABSTAIN)
    frames_used = np.zeros(B, dtype=np.int64)

    for _ in range(MAX_FRAMES):
        if not alive.any():
            break
        obs = bank.xt[idx, np.minimum(pos, MAX_FRAMES - 1)]
        mask = action_mask(obs)
        with torch.no_grad():
            logits, val = policy(obs)
            logits = logits.masked_fill(~mask, -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            act = logits.argmax(-1) if greedy else dist.sample()
            logp = dist.log_prob(act)
        a = act.numpy()
        rew = np.zeros(B, dtype=np.float32)

        ends = alive & (a != CONTINUE)
        rew[ends] = reward.terminal(a[ends], ys[ends])
        final_action[ends] = a[ends]
        frames_used[ends] = pos[ends] + 1

        cont = alive & (a == CONTINUE)
        out_of_frames = cont & (pos + 1 >= lengths)
        rew[cont & ~out_of_frames] = -reward.frame_cost
        rew[out_of_frames] = reward.abstain  # 끝까지 결정 못 하면 보류로 처리
        final_action[out_of_frames] = ABSTAIN
        frames_used[out_of_frames] = lengths[out_of_frames]

        for k, v in (("obs", obs), ("act", act), ("logp", logp), ("val", val),
                     ("rew", torch.from_numpy(rew)), ("alive", torch.from_numpy(alive.copy())), ("mask", mask)):
            traj[k].append(v)
        alive = alive & ~ends & ~out_of_frames
        pos = pos + cont.astype(np.int64)

    return traj, final_action, frames_used


def ppo_update(policy, opt, traj, clip=0.2, epochs=4, mb=1024, ent_coef=0.01, lam=0.95):
    rew = torch.stack(traj["rew"])          # (T, B)
    val = torch.stack(traj["val"])
    alive = torch.stack(traj["alive"]).float()
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    last = torch.zeros(rew.shape[1])
    for t in reversed(range(T)):
        next_val = val[t + 1] * alive[t + 1] if t + 1 < T else torch.zeros_like(last)
        # 다음 스텝이 살아 있으면 계속, 아니면 에피소드 끝 (gamma = 1)
        next_alive = alive[t + 1] if t + 1 < T else torch.zeros_like(last)
        delta = rew[t] + next_val - val[t]
        last = delta + lam * next_alive * last
        adv[t] = last
    ret = adv + val

    sel = alive.bool().flatten()
    obs = torch.stack(traj["obs"]).flatten(0, 1)[sel]
    act = torch.stack(traj["act"]).flatten()[sel]
    old_logp = torch.stack(traj["logp"]).flatten()[sel]
    mask = torch.stack(traj["mask"]).flatten(0, 1)[sel]
    adv, ret = adv.flatten()[sel], ret.flatten()[sel]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    n = obs.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, mb):
            i = perm[s:s + mb]
            logits, v = policy(obs[i])
            logits = logits.masked_fill(~mask[i], -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            ratio = torch.exp(dist.log_prob(act[i]) - old_logp[i])
            pg = -torch.min(ratio * adv[i], torch.clamp(ratio, 1 - clip, 1 + clip) * adv[i]).mean()
            vloss = 0.5 * ((v - ret[i]) ** 2).mean()
            loss = pg + vloss - ent_coef * dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()


# ---------------------------------------------------------------------------
# Fitted Q-Iteration (오프라인 RL) — 기본 알고리즘
#
# 이 문제는 '언제 멈추고 무엇을 고를지'를 정하는 최적 정지(optimal stopping) 문제이고,
# 모든 영상 시퀀스가 미리 기록돼 있어서 탐색 없이 모든 상태·행동의 결과를 알 수 있다.
#   Q(s, REAL/FAKE/ABSTAIN) = 그 자리에서 받을 보상 (라벨로 정확히 계산)
#   Q(s, CONTINUE)          = -프레임비용 + max_a Q(다음 상태, a)      ← 벨만 백업
# 를 신경망 회귀로 반복해서 맞춘다 (Ernst et al., 2005). PPO처럼 '바로 보류'에 갇히지 않는다.
# ---------------------------------------------------------------------------
class QNet(nn.Module):
    """
    두 개의 출력:
      p_head    : 지금까지 본 것으로 추정한 '가짜일 확률' (지도학습, BCE)
      cont_head : 한 장 더 볼 때의 가치 Q(s, CONTINUE) (FQI로 학습)
    REAL/FAKE/ABSTAIN의 Q는 p와 보상표로 정확히 계산한다:
      Q(REAL) = p·miss + (1-p)·correct,  Q(FAKE) = p·correct + (1-p)·false_alarm,  Q(ABSTAIN) = abstain
    판정 Q를 따로 회귀하지 않으므로 max 연산의 과대추정이 줄어 학습이 안정적이다.
    """

    def __init__(self, n_in=len(FEATURE_NAMES), hidden=64, reward: "Reward | None" = None):
        super().__init__()
        self.p_body = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.c_body = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                    nn.Linear(hidden, 1))
        r = reward or Reward()
        self.register_buffer("rw", torch.tensor([r.correct, r.false_alarm, r.miss, r.abstain]))

    def p_logit(self, x):
        return self.p_body(x).squeeze(-1)

    def terminal_q(self, x):
        p = torch.sigmoid(self.p_logit(x))
        correct, fa, miss, ab = self.rw
        return torch.stack([p * miss + (1 - p) * correct, p * correct + (1 - p) * fa, torch.full_like(p, ab)], -1)

    def forward(self, x):
        q = torch.cat([self.c_body(x), self.terminal_q(x)], -1)   # [CONTINUE, REAL, FAKE, ABSTAIN]
        return q, q.max(-1).values


def masked_max(q: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    return q.masked_fill(~action_mask(obs), -1e9).max(-1).values


def train_fqi(bank: Bank, val_rows, reward: Reward, args):
    S, T = len(bank.len), MAX_FRAMES
    X = bank.xt
    valid = torch.arange(T)[None, :] < torch.from_numpy(bank.len)[:, None]
    flatX = X[valid]
    seq_of = torch.arange(S)[:, None].expand(S, T)[valid]
    t_of = torch.arange(T)[None, :].expand(S, T)[valid]
    yflat = torch.from_numpy(bank.y).float()[seq_of]
    last = torch.from_numpy(bank.len - 1)
    N = flatX.shape[0]
    net = QNet(hidden=args.hidden, reward=reward)
    val_bank = Bank(val_rows)

    # 1) 가짜 확률 p(s): 검증 세트 BCE로 조기 종료 (과신하면 판정 Q가 낙관적으로 됨)
    vvalid = torch.arange(T)[None, :] < torch.from_numpy(val_bank.len)[:, None]
    vX = val_bank.xt[vvalid]
    vy = torch.from_numpy(val_bank.y).float()[torch.arange(len(val_bank.len))[:, None].expand(-1, T)[vvalid]]
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(net.p_body.parameters(), lr=1e-3, weight_decay=1e-4)
    best_b, best_p, bad = 1e9, None, 0
    for ep in range(1, 101):
        perm = torch.randperm(N)
        for st in range(0, N, args.fqi_batch):
            i = perm[st:st + args.fqi_batch]
            loss = bce(net.p_logit(flatX[i]), yflat[i])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            vb = bce(net.p_logit(vX), vy).item()
        if vb < best_b - 1e-4:
            best_b, best_p, bad = vb, {k: v.clone() for k, v in net.p_body.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5:
                break
    net.p_body.load_state_dict(best_p)
    for prm in net.p_body.parameters():
        prm.requires_grad_(False)
    print(f"가짜 확률 모델: 검증 BCE {best_b:.4f} ({ep} epoch)")

    # 2) FQI로 CONTINUE 가치 학습
    print(f"FQI: 상태 {N}개, 반복 {args.fqi_iters}회")
    opt = torch.optim.Adam(net.c_body.parameters(), lr=args.fqi_lr)
    best, best_state = -1e9, None
    with torch.no_grad():
        ab = torch.full((N,), reward.abstain)
    for k in range(1, args.fqi_iters + 1):
        with torch.no_grad():
            q_all, _ = net(X.flatten(0, 1))
            v_all = masked_max(q_all, X.flatten(0, 1)).view(S, T)
            v_next = v_all[seq_of, torch.clamp(t_of + 1, max=T - 1)]
            target = torch.where(t_of >= last[seq_of], ab, -reward.frame_cost + v_next)
        for _ in range(args.fqi_epochs):
            perm = torch.randperm(N)
            for st in range(0, N, args.fqi_batch):
                i = perm[st:st + args.fqi_batch]
                loss = ((net.c_body(flatX[i]).squeeze(-1) - target[i]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        if k % 5 == 0 or k == args.fqi_iters:
            _, va, vn = run_episodes(net, val_bank, np.arange(len(val_rows)), reward, greedy=True)
            vm = metrics(list(zip(va.tolist(), vn.tolist())), [r["label"] for r in val_rows], reward)
            tag = ""
            if vm["reward"] > best:
                best, best_state, tag = vm["reward"], {kk: v.clone() for kk, v in net.state_dict().items()}, " *"
            print(f"[{k:4d}] loss {loss.item():.4f}  val reward {vm['reward']:.3f}  coverage {vm['coverage']:.2f}  "
                  f"sel_acc {vm['sel_acc']:.3f}  FPR {vm['FPR']:.3f}  frames {vm['frames']:.1f}{tag}")
    net.load_state_dict(best_state)
    return net


def make_net(algo: str, hidden: int):
    return QNet(hidden=hidden) if algo == "fqi" else Policy(hidden=hidden)   # 보상값은 state_dict(rw)로 복원


# ---------------------------------------------------------------------------
# 비교 대상 (규칙 기반)
# ---------------------------------------------------------------------------
def app_rule_outcome(row, th):
    o = replay_fixed_rule(row["frames"], th)
    act = {"FAKE": FAKE, "REAL": REAL}.get(o["final"], ABSTAIN)
    return act, o["analyzed"]


def sequential_outcome(row, th, min_faces, delta):
    logits = []
    for t, f in enumerate(row["frames"][:MAX_FRAMES]):
        if f["logit"] is not None:
            logits.append(f["logit"])
        if len(logits) >= min_faces and t + 1 >= MIN_DECISION_FRAMES:
            s = video_score(logits)
            if s >= th + delta:
                return FAKE, t + 1
            if s <= th - delta:
                return REAL, t + 1
    return ABSTAIN, min(len(row["frames"]), MAX_FRAMES)


def total_reward(outcomes, ys, reward: Reward):
    a = np.array([o[0] for o in outcomes])
    n = np.array([o[1] for o in outcomes])
    r = reward.terminal(a, np.asarray(ys))
    # 마지막 판정 프레임은 비용 없음, 그 전의 CONTINUE마다 비용 (RL과 같은 회계)
    return float((r - reward.frame_cost * np.maximum(n - 1, 0)).mean())


def fit_baselines(rows, reward: Reward) -> dict:
    ys = [r["label"] for r in rows]
    # app_tuned: 최종 점수 기준 최적 임계값 (보상 최대화)
    best_th, best_r = VIDEO_THRESHOLD, -1e9
    for th in np.arange(-1.0, 2.01, 0.05):
        r = total_reward([app_rule_outcome(x, th) for x in rows], ys, reward)
        if r > best_r:
            best_th, best_r = float(th), r
    best_seq, best_sr = (best_th, 5, 0.5), -1e9
    for th in np.arange(-0.5, 1.51, 0.1):
        for m in (3, 5, 8, 12):
            for d in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
                r = total_reward([sequential_outcome(x, th, m, d) for x in rows], ys, reward)
                if r > best_sr:
                    best_seq, best_sr = (float(th), m, d), r
    return {"app_tuned_th": best_th, "seq_th": best_seq[0], "seq_min_faces": best_seq[1], "seq_delta": best_seq[2]}


# ---------------------------------------------------------------------------
# 평가표
# ---------------------------------------------------------------------------
def metrics(outcomes, ys, reward: Reward) -> dict:
    a = np.array([o[0] for o in outcomes])
    n = np.array([o[1] for o in outcomes], dtype=float)
    y = np.asarray(ys)
    decided = a != ABSTAIN
    correct = ((a == FAKE) & (y == 1)) | ((a == REAL) & (y == 0))
    reals, fakes = y == 0, y == 1
    return {
        "n": int(len(a)),
        "reward": total_reward(outcomes, ys, reward),
        "coverage": float(decided.mean()),
        "sel_acc": float(correct[decided].mean()) if decided.any() else math.nan,
        "acc_all": float(correct.mean()),
        "FPR": float(((a == FAKE) & reals).sum() / max(1, reals.sum())),
        "TPR": float(((a == FAKE) & fakes).sum() / max(1, fakes.sum())),
        "frames": float(n.mean()),
        "seconds": float(n.mean() * 0.2),
    }


def evaluate_all(policy, rows, base: dict, reward: Reward) -> dict:
    bank = Bank(rows)
    _, ra, rn = run_episodes(policy, bank, np.arange(len(rows)), reward, greedy=True)
    methods = {
        "app_fixed": [app_rule_outcome(r, VIDEO_THRESHOLD) for r in rows],
        "app_tuned": [app_rule_outcome(r, base["app_tuned_th"]) for r in rows],
        "sequential": [sequential_outcome(r, base["seq_th"], base["seq_min_faces"], base["seq_delta"]) for r in rows],
        "rl": list(zip(ra.tolist(), rn.tolist())),
    }
    out = defaultdict(dict)
    conds = sorted({r["condition"] for r in rows}) + ["ALL"]
    for c in conds:
        sel = [i for i, r in enumerate(rows) if c == "ALL" or r["condition"] == c]
        ys = [rows[i]["label"] for i in sel]
        for m, oc in methods.items():
            out[c][m] = metrics([oc[i] for i in sel], ys, reward)
    return dict(out)


def print_table(res: dict):
    print(f"{'condition':16s} {'method':11s} {'reward':>7s} {'coverage':>8s} {'sel_acc':>7s} {'acc_all':>7s} "
          f"{'FPR':>6s} {'TPR':>6s} {'frames':>6s} {'sec':>5s}")
    for c, ms in res.items():
        print("-" * 92)
        for m, v in ms.items():
            print(f"{c:16s} {m:11s} {v['reward']:7.3f} {v['coverage']:8.3f} {v['sel_acc']:7.3f} {v['acc_all']:7.3f} "
                  f"{v['FPR']:6.3f} {v['TPR']:6.3f} {v['frames']:6.1f} {v['seconds']:5.1f}")
    print()
    print("coverage: 판정(REAL/FAKE)을 낸 비율, 나머지는 '판단 보류'")
    print("sel_acc : 판정을 낸 것 중 정확도 / acc_all: 보류를 오답으로 친 정확도")
    print("FPR     : 진짜 영상에 'AI 의심'을 띄운 비율 (낮을수록 좋음) / TPR: 가짜를 잡아낸 비율")
    print("frames/sec: 판정까지 분석한 프레임 수 / 영상 시작 후 초 (200ms 간격 기준)")


# ---------------------------------------------------------------------------
def export_json(policy: Policy, path: Path):
    """Kotlin 이식용: 레이어 가중치 + 특징 순서"""
    sd = {k: v.detach().cpu().numpy().round(6).tolist() for k, v in policy.state_dict().items()}
    path.write_text(json.dumps({
        "features": FEATURE_NAMES, "actions": ACTION_NAMES, "threshold": VIDEO_THRESHOLD,
        "min_decision_frames": MIN_DECISION_FRAMES,
        "max_frames": MAX_FRAMES, "activation": "tanh", "weights": sd,
    }), encoding="utf-8")


def cmd_train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    reward = Reward(args.r_correct, args.r_false_alarm, args.r_miss, args.r_abstain, args.frame_cost)
    rows = load_rows(args.data)
    train_rows, val_rows, test_rows = split_rows(rows, args.val_frac, args.test_frac, args.seed)
    print(f"시퀀스 {len(rows)}개 → 학습 {len(train_rows)} / 검증 {len(val_rows)} / 테스트 {len(test_rows)} "
          f"(원본 영상 단위로 분리)")

    bank = Bank(train_rows)
    if args.algo == "fqi":
        policy = train_fqi(bank, val_rows, reward, args)
    else:
        policy = Policy(hidden=args.hidden)
        opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
        best, best_state = -1e9, None
        val_bank = Bank(val_rows)
        for it in range(1, args.iters + 1):
            idx = np.random.randint(0, len(train_rows), size=args.batch)
            traj, fa, fu = run_episodes(policy, bank, idx, reward, greedy=False)
            ppo_update(policy, opt, traj, ent_coef=args.ent_coef)
            if it % 20 == 0 or it == args.iters:
                _, va, vn = run_episodes(policy, val_bank, np.arange(len(val_rows)), reward, greedy=True)
                vm = metrics(list(zip(va.tolist(), vn.tolist())), [r["label"] for r in val_rows], reward)
                tag = ""
                if vm["reward"] > best:
                    best, best_state, tag = vm["reward"], {k: v.clone() for k, v in policy.state_dict().items()}, " *"
                print(f"[{it:4d}] val reward {vm['reward']:.3f}  coverage {vm['coverage']:.2f}  "
                      f"sel_acc {vm['sel_acc']:.3f}  FPR {vm['FPR']:.3f}  frames {vm['frames']:.1f}{tag}")
        policy.load_state_dict(best_state)

    print("\n규칙 기반 비교 대상 파라미터를 학습 세트에서 찾는 중...")
    base = fit_baselines(train_rows, reward)
    print(base)
    res = evaluate_all(policy, test_rows, base, reward)
    print("\n테스트 세트 결과 (학습·체크포인트 선택에 안 쓴 영상)")
    print_table(res)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), out / "policy.pt")
    export_json(policy, out / "policy.json")
    (out / "config.json").write_text(json.dumps({
        "reward": reward.to_dict(), "baselines": base, "hidden": args.hidden, "algo": args.algo,
        "data": args.data, "val_frac": args.val_frac, "seed": args.seed,
        "test_frac": args.test_frac,
        "val_video_ids": sorted({r["video_id"] for r in val_rows}),
        "test_video_ids": sorted({r["video_id"] for r in test_rows}),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "results_test.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"저장: {out}")


def cmd_eval(args):
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    reward = Reward(**cfg["reward"])
    policy = make_net(cfg.get("algo", "ppo"), cfg["hidden"])
    policy.load_state_dict(torch.load(run / "policy.pt", weights_only=True))
    rows = load_rows(args.data)
    res = evaluate_all(policy, rows, cfg["baselines"], reward)
    print_table(res)
    name = "_".join(Path(p).stem for p in args.data)
    (run / f"results_{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def cmd_parity(args):
    """Kotlin 이식 검증용 테스트 벡터: 프레임 입력 → 기대 특징 / Q / 행동"""
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    net = make_net(cfg.get("algo", "fqi"), cfg["hidden"])
    net.load_state_dict(torch.load(run / "policy.pt", weights_only=True))
    rows = load_rows(args.data)
    rng = random.Random(0)
    rows = rng.sample(rows, min(args.n, len(rows)))
    cases = []
    for r in rows:
        feats = prefix_features(r["frames"])
        with torch.no_grad():
            q, _ = net(torch.from_numpy(feats))
            q = q.masked_fill(~action_mask(torch.from_numpy(feats)), -1e9)
        cases.append({
            "video_id": r["video_id"], "condition": r["condition"],
            "frames": [{"logit": f["logit"], "face_sharp": f.get("face_sharp"),
                        "face_area_ratio": f.get("face_area_ratio"), "frame_sharp": f.get("frame_sharp", 0.0)}
                       for f in r["frames"][:len(feats)]],
            "features": feats.round(6).tolist(),
            "actions": q.argmax(-1).tolist(),
        })
    out = Path(args.out)
    out.write_text(json.dumps({"features": FEATURE_NAMES, "cases": cases}), encoding="utf-8")
    print(f"테스트 벡터 {len(cases)}개 → {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--algo", choices=["fqi", "ppo"], default="fqi")
    t.add_argument("--fqi-iters", type=int, default=200)
    t.add_argument("--fqi-epochs", type=int, default=2)
    t.add_argument("--fqi-batch", type=int, default=2048)
    t.add_argument("--fqi-lr", type=float, default=1e-3)
    t.add_argument("--iters", type=int, default=400)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--hidden", type=int, default=64)
    t.add_argument("--ent-coef", type=float, default=0.01)
    t.add_argument("--val-frac", type=float, default=0.2)
    t.add_argument("--test-frac", type=float, default=0.2)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--r-correct", type=float, default=1.0)
    t.add_argument("--r-false-alarm", type=float, default=-2.0)
    t.add_argument("--r-miss", type=float, default=-1.5)
    t.add_argument("--r-abstain", type=float, default=-0.2)
    t.add_argument("--frame-cost", type=float, default=0.02)
    e = sub.add_parser("eval")
    e.add_argument("--run", required=True)
    e.add_argument("--data", nargs="+", required=True)
    pa = sub.add_parser("parity")
    pa.add_argument("--run", required=True)
    pa.add_argument("--data", nargs="+", required=True)
    pa.add_argument("--out", default="rl_parity.json")
    pa.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "parity": cmd_parity}[args.cmd](args)


if __name__ == "__main__":
    main()
