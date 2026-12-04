# rl_frame_policy — 강화학습 판정 정책 학습 코드

앱이 프레임마다 "한 장 더 볼지 / AI 의심 / AI 미검출 / 판단 어려움"을 고르는 판정 정책을 학습하고 평가하는 Python 코드이다.
학습된 정책(`policy.json`)은 `android/app/src/main/assets/rl_policy.json`으로 앱에 들어간다. 앱 쪽 구현은 `android/app/src/main/java/com/example/myapplication/detect/RlVerdictPolicy.kt`.

## 파일

| 파일 | 역할 |
|---|---|
| `extract_sequences.py` | 영상 → 프레임별 로짓·화질 기록(`jsonl`). 앱 전처리(MTCNN, 안쪽 15% 크롭, PIL 리사이즈)를 재현하고, 원본·720p·360p·240p 화질로 재인코딩한 버전을 함께 만든다 |
| `holdout_split.py` | Celeb-DF++ 영상을 학생 모델 학습 사용 여부(train / unseen_identity / seen_identity)로 분류 |
| `eval_fixed_rule.py` | 앱의 기존 고정 규칙(얼굴 5장, 상위 5/12 평균, 임계값 0.464)을 기록 위에서 재현해 평가 |
| `diagnose.py` | 프레임·PC 규칙·앱 규칙별 ROC-AUC와 최적 임계값, 조작 방식별 결과 |
| `rl_policy.py` | 정책 학습(Fitted Q-Iteration, 기본값) / 평가 / Kotlin 비교용 테스트 파일 생성 |
| `make_image_parity.py` | Kotlin 화질 지표 계산을 검증할 테스트 이미지 생성 |

## 설치

```bash
pip install torch torchvision opencv-python pillow numpy tqdm requests
pip install facenet-pytorch --no-deps   # 최신 torch와 버전 고정이 충돌해 --no-deps로 설치
# ffmpeg(libx264) 필요
```

학생 모델 가중치는 `model/weights/`의 MobileNetV3-Large 체크포인트를 `--weights`로 지정한다.

## 사용 순서

```bash
# 1) 프레임 기록 추출 — data/ 아래 하위 폴더 이름에 real이 들어가면 Real, 나머지는 Fake
#    예: data/REAL, data/BlendFace, data/MobileFaceSwap, data/UniFace
python extract_sequences.py videos --root data --out out/celebdf_train.jsonl --weights <학생모델.pth>

# 2) 기존 고정 규칙 평가와 진단
python eval_fixed_rule.py out/celebdf_train.jsonl
python diagnose.py out/celebdf_train.jsonl

# 3) 정책 학습 (원본 영상 기준 학습 60% / 검증 20% / 테스트 20%로 자동 분할)
python rl_policy.py train --data out/celebdf_train.jsonl --out runs/final
python rl_policy.py train --data out/celebdf_train.jsonl --out runs/final_s1 --seed 1   # 분할을 바꿔 반복

# 4) 다른 데이터로 평가 (예: 내려받은 YouTube 영상, 재인코딩 없이)
python extract_sequences.py videos --root yt_test --out out/yt_test.jsonl --weights <학생모델.pth> --conditions clean
python rl_policy.py eval --run runs/final --data out/yt_test.jsonl

# 5) 앱 반영과 Kotlin 일치 확인
#    runs/final/policy.json → android/app/src/main/assets/rl_policy.json, android/app/src/test/resources/rl_policy.json
python rl_policy.py parity --run runs/final --data out/celebdf_train.jsonl --out rl_parity.json   # → test/resources/
python make_image_parity.py rl_image_parity.json                                                # → test/resources/
#    Android: ./gradlew :app:testDebugUnitTest (RlPolicyParityTest)
```

## 문제 설정

- **상태(15차원):** 관측 진행률, 얼굴 검출 비율, 얼굴 수, 얼굴 유무 / 로짓 통계 8종(임계값 0.464 기준) / 얼굴 선명도(64×64 Laplacian 분산), 얼굴 면적 비율, 프레임 선명도
  - 화면 캡처에서 의미가 달라지는 영상 해상도, 얼굴 픽셀 크기, JPEG 블록 지표는 쓰지 않는다.
- **행동:** CONTINUE / REAL / FAKE / ABSTAIN. 5프레임 전에는 판정할 수 없다.
- **보상:** 정답 +1, Real을 Fake로 오판 −2, Fake 놓침 −1.5, 보류 −0.2, 추가 관측 1장당 −0.02
- **알고리즘:** 가짜일 확률 p(s)는 지도학습(BCE), CONTINUE 가치는 Fitted Q-Iteration 200회. 판정 행동의 가치는 p(s)와 보상표로 직접 계산한다. `--algo ppo`로 PPO도 실행할 수 있으나, 모든 영상을 보류하는 정책에 수렴하는 문제가 있었다.

## 결과 (Celeb-DF++ 테스트 세트, 화질 4종, 분할 3회 평균)

| 방법 | 평균 보상 | 판정 정확도 | Fake 재현율 | Real 오탐률 | 판정 비율 | 판정 시간 |
|---|---|---|---|---|---|---|
| 기존 고정 규칙 | −0.52 ± 0.06 | 58.8% | 57.7% | 39.9% | 98.0% | 4.0초 |
| 임계값 최적화 | −0.40 ± 0.07 | 60.8% | 29.8% | 11.7% | 98.0% | 4.0초 |
| 규칙 기반 조기 종료 | −0.19 ± 0.04 | 59.2% | 36.0% | 20.3% | 97.5% | 1.3초 |
| 강화학습 정책 | +0.04 ± 0.09 | 71.7% | 49.7% | 17.7% | 80.6% | 1.3초 |

판정 정확도는 판정을 낸 영상 기준이다. 정책은 학생 모델의 로짓을 바탕으로 판정 시점과 보류 여부만 정하므로, 로짓이 Real과 Fake를 구분하지 못하는 저화질·생성형 영상의 정확도는 높이지 못한다.
