package com.example.myapplication.detect

/**
    온디바이스 판정의 튜닝 값.

    위쪽 값들은 deepfake_finder-model/deploy/src/inference.py 의 상수를 그대로 옮긴 것이다.
    임계값은 raw logit 기준으로 보정된 값이므로 sigmoid를 거치지 않고 비교한다.
**/
object DetectorConfig {

    // ---------------------------------------------------------------------
    // 학생 모델 계약 (inference.py 미러 — 값 변경 시 양쪽 같이 수정)
    // ---------------------------------------------------------------------

    /** scripts/export_onnx.py 로 변환한 MobileNetV3-Large (입력 1x3x224x224, 출력 raw logit 1개) **/
    const val MODEL_ASSET = "deepfake_mobilenetv3_large.onnx"

    const val INPUT_SIZE = 224

    /** 얼굴 박스에서 각 방향으로 잘라낼 비율 (FACE_INNER_CROP_RATIO) **/
    const val FACE_INNER_CROP_RATIO = 0.15f

    /** 영상 하나에서 판정에 쓰는 프레임 수 (NUM_SAMPLED_FRAMES) **/
    const val NUM_SAMPLED_FRAMES = 12

    /** 상위 몇 개의 logit을 평균할지 (TOP_K) **/
    const val TOP_K = 5

    /** 이 값 이상이면 FAKE (VIDEO_THRESHOLD) **/
    const val VIDEO_THRESHOLD = 0.4640940416336058f

    // ---------------------------------------------------------------------
    // 실시간 판정
    // ---------------------------------------------------------------------

    /** 얼굴 logit이 이만큼 모이면 첫 판정을 띄운다. 이후 프레임이 쌓이면서 갱신된다. **/
    const val MIN_FACES_FOR_VERDICT = 5

    /**
        이만큼 분석했는데 얼굴이 부족하면 기다리지 않는다.
        얼굴이 하나도 없으면 "얼굴 없음", 있으면 모인 만큼으로 판정한다.
    **/
    const val SETTLE_AFTER_FRAMES = 15

    /** 판정이 나오기 전 집중 분석 간격(ms) — 초당 5프레임 **/
    const val BURST_INTERVAL_MS = 200L

    /** 영상 1건당 분석할 프레임 수 상한. 넘으면 판정을 확정하고 다음 영상까지 쉰다. **/
    const val MAX_ANALYZED_FRAMES = 90

    // ---------------------------------------------------------------------
    // 얼굴 검출
    // ---------------------------------------------------------------------

    /** 얼굴 검출용 축소본의 긴 변(px). 크롭은 원본 해상도에서 한다. **/
    const val FACE_DETECT_MAX_EDGE = 960

    /** 검출할 최소 얼굴 폭 (축소본 폭 대비 비율) **/
    const val FACE_DETECT_MIN_RATIO = 0.05f

    /** 원본 해상도 기준 최소 얼굴 크기(px). 이보다 작으면 224로 키워도 단서가 없다. **/
    const val MIN_FACE_SIZE_PX = 50

    // ---------------------------------------------------------------------

    const val INFERENCE_THREADS = 2

    /** 오버레이에 영상 점수(raw logit)를 함께 표시한다 — 임계값 조정용 **/
    const val SHOW_SCORE = true

    // ---------------------------------------------------------------------
    // 강화학습 판정 정책 (rl_frame_policy/rl_policy.py)
    // ---------------------------------------------------------------------

    /** true면 고정 규칙(VerdictAggregator) 대신 RL 정책이 판정 시점과 결과를 정한다. 판정 후 그 영상 분석을 멈춘다. **/
    const val USE_RL_POLICY = true

    /** rl_policy.py 가 내보낸 policy.json 을 이 이름으로 assets 에 넣는다 **/
    const val RL_POLICY_ASSET = "rl_policy.json"

    /** 프레임 선명도 계산 전 축소 상한(px). 전체 해상도 픽셀을 매번 읽지 않기 위함 **/
    const val RL_FRAME_STATS_MAX_EDGE = 512

    /**
        실시간 모드. true면 RL이 판정을 내린 뒤에도 멈추지 않고 곧바로 다음 구간을 새로 판정한다
        (지금 화면에 보이는 장면 기준으로 계속 갱신). false면 영상당 한 번 판정하고 분석을 멈춘다.
    **/
    const val RL_CONTINUOUS = true

    /** 실시간 모드의 분석 간격(ms). RL 학습 간격이 200ms. 늘리면 배터리·발열은 줄고 반응은 느려진다 **/
    const val RL_CONTINUOUS_INTERVAL_MS = 200L

    /** 화면 판정을 바꾸려면 같은 새 판정이 연속 몇 번 나와야 하는지 (한 번 튀는 판정으로 깜빡이지 않게) **/
    const val RL_CHANGE_CONFIRM = 2

    /** 실시간 모드에서 한 구간의 최대 프레임 수 (200ms × 15 = 3초). 넘으면 지금까지 근거로 판정한다 **/
    const val RL_MAX_EPISODE_FRAMES = 15
}
