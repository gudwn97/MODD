package com.example.myapplication.capture

/**
    프레임 수집 파이프라인의 모든 튜닝 값을 한 곳에 모아둔 설정.

    수집 모드에서는 얼굴 검출을 온디바이스에서 하지 않는다.
    앱은 "교사 모델이 바로 먹을 수 있는 깨끗한 원본 프레임"만 뽑고,
    얼굴 검출(MTCNN) / 15% trim / 224 resize / 정규화는 PC 측
    deep_fake_model/deploy/src/inference.py 가 그대로 담당한다.

    아래 TEACHER_ 값들은 PC 쪽 상수를 그대로 옮겨둔 것으로,
    프레임을 몇 장 어떤 품질로 뽑아야 하는지 결정하는 근거로만 쓴다.

    기기에서 바로 판정하는 탐지 모드의 값은 detect/DetectorConfig.kt 에 있다.
**/
object CaptureConfig {

    // ---------------------------------------------------------------------
    // 교사 모델 계약 (inference.py 미러 — 값 변경 시 양쪽 같이 수정)
    // ---------------------------------------------------------------------

    /** 모델 입력 해상도 (PC에서 얼굴 크롭 후 resize) **/
    const val TEACHER_INPUT_SIZE = 224

    /** 얼굴 박스에서 각 방향으로 잘라낼 비율 (FACE_TRIM_RATIO) **/
    const val TEACHER_FACE_TRIM_RATIO = 0.15f

    /** 얼굴 최소 크기 (MIN_FACE_SIZE, px) — 프레임 해상도를 이 값 기준으로 정한다 **/
    const val TEACHER_MIN_FACE_SIZE = 50

    /** 자막/고주파 영역 회피 임계값 (EDGE_DENSITY_THRESH) — PC에서 적용 **/
    const val TEACHER_EDGE_DENSITY_THRESH = 0.12f

    /** 교사 모델이 모으려는 유효 얼굴 프레임 수 (MAX_VALID_FRAMES) **/
    const val TEACHER_MAX_VALID_FRAMES = 50

    /** 교사 모델이 판정을 내리기 위한 최소 프레임 수 (MIN_VALID_FRAMES) **/
    const val TEACHER_MIN_VALID_FRAMES = 10

    /** 교사 모델의 구간 분할 수 (SAMPLE_DIVISIONS) **/
    const val TEACHER_SAMPLE_DIVISIONS = 70

    // ---------------------------------------------------------------------
    // 수집 목표
    // ---------------------------------------------------------------------

    /**
        영상 1건당 저장할 프레임 수 상한.
        교사 모델은 70구간을 훑어 유효 얼굴 50장을 모으는데,
        얼굴이 없는 컷도 섞이므로 여유 있게 90장을 남긴다.
    **/
    const val TARGET_FRAMES_PER_SESSION = 90

    /** 이보다 적게 모인 세션은 meta.json에 teacher_ready=false로 표시된다 **/
    const val MIN_FRAMES_FOR_TEACHER = 20

    /**
         판정 착수 기준.
        이만큼 모이면 곧바로 meta.json을 쓰고 ready 마커를 남긴다.
        PC 감시 스크립트는 이 시점부터 영상이 끝나기를 기다리지 않고 처리에 들어간다.
    **/
    const val READY_FRAMES = 30

    // ---------------------------------------------------------------------
    // 샘플링 — 2단계 (버스트 → 정속)
    //
    // 영상이 끝나기 전에 판정을 내야 하므로 앞부분에서 몰아서 모은다.
    //   BURST  : BURST_INTERVAL_MS 간격으로 BURST_FRAMES장까지 최대한 빠르게
    //   STEADY : 이후에는 간격을 늘려 배터리/발열을 아끼고 뒷구간 표본만 보탠다
    //
    // 기본값 기준 예상 소요: 150ms × 45장 ≒ 7초면 판정용 표본이 다 모인다.
    // (READY_FRAMES 30장은 약 4.5초)
    // ---------------------------------------------------------------------

    /** 버스트 구간 샘플 간격(ms). 화면 갱신 속도가 상한이라 실측은 이보다 길 수 있다. **/
    const val BURST_INTERVAL_MS = 150L

    /** 버스트로 모을 프레임 수 **/
    const val BURST_FRAMES = 45

    /** 버스트 종료 후 정속 구간 간격(ms) **/
    const val STEADY_INTERVAL_MS = 1_000L

    /**
        정속 구간의 적응형 감쇠.
        DECIMATE_EVERY장마다 간격을 DECIMATE_FACTOR배로 늘려
        긴 영상의 뒷부분까지 표본이 고르게 퍼지게 한다.
    **/
    const val DECIMATE_EVERY = 15
    const val DECIMATE_FACTOR = 1.5
    const val MAX_SAMPLE_INTERVAL_MS = 4_000L

    /** 좌표(bounds)가 바뀐 뒤 이 시간만큼 안정화될 때까지 캡처 보류 **/
    const val BOUNDS_SETTLE_MS = 250L

    /** 쇼츠 스크롤/스와이프 종료 후 대기 시간 (일반 영상에는 적용하지 않음) **/
    const val SCROLL_SETTLE_MS = 350L

    /**
        쇼츠의 제목과 채널을 읽지 못해 캡처를 보류하는 최대 시간.
        넘기면 스크롤 감지에 맡기고 현재 영상으로 계속 진행한다.
    **/
    const val IDENTITY_PENDING_MAX_MS = 1_500L

    /** 재생 시작 직후 버퍼링/블랙 구간을 피하기 위한 워밍업 **/
    const val PLAYBACK_WARMUP_MS = 400L

    /** 플레이어 컨트롤(재생바, 버튼)이 떠 있는 동안 캡처를 건너뛸지 여부 **/
    const val SKIP_WHILE_CONTROLS_VISIBLE = true

    /**
        컨트롤 게이트 최대 대기(ms).
        영상을 처음 열면 컨트롤이 몇 초간 떠 있어 버스트 시작이 그만큼 늦어진다.
        이 시간을 넘기면 UI가 조금 겹치더라도 수집을 시작한다 —
        컨트롤은 화면 위아래에 있고 모델은 중앙의 얼굴만 보므로 영향이 작다.
    **/
    const val CONTROLS_GATE_MAX_WAIT_MS = 2_500L

    /** 광고 재생 중 캡처를 건너뛸지 여부 **/
    const val SKIP_ADS = true

    // ---------------------------------------------------------------------
    // 프레임 품질 게이트
    // ---------------------------------------------------------------------

    /** 이 비율 이상이 검은 픽셀이면 암전 프레임으로 보고 버린다. **/
    const val BLACK_FRAME_RATIO = 0.92f

    /** 검은 픽셀 판정 임계값 (0~255) **/
    const val BLACK_PIXEL_LEVEL = 16

    /** Laplacian 분산이 이 값보다 작으면 흐린 프레임(모션 블러/디코딩 중)으로 버린다. **/
    const val MIN_SHARPNESS_VAR = 12.0

    /** dHash 해밍 거리가 이 값 이하이면 직전 저장 프레임과 사실상 동일 → 버린다. **/
    const val DUPLICATE_HAMMING_DIST = 6

    /**
        버스트 구간용 중복 임계값.
        150ms 간격으로 뽑으면 연속 프레임이 원래 비슷하다. 일반 임계값을 그대로 쓰면
        대부분 중복으로 버려져 버스트가 무의미해지므로, 여기서는 거의 동일한
        정지 화면만 걸러낸다.
    **/
    const val BURST_DUPLICATE_HAMMING_DIST = 2

    /** 중복이 이만큼 연속되면 정지 화면으로 보고 한 장은 강제로 채택한다. **/
    const val FORCE_KEEP_AFTER_DUPLICATES = 15

    /** 레터박스(검은 띠) 제거 시 한 변에서 최대로 잘라낼 비율 **/
    const val MAX_LETTERBOX_TRIM_RATIO = 0.35f

    /** 플레이어 영역이 화면 높이의 이 비율보다 작으면 미니플레이어로 보고 무시 **/
    const val MIN_PLAYER_HEIGHT_RATIO = 0.18f

    /** 저장할 프레임의 최소 한 변 길이(px). 이보다 작으면 얼굴이 50px을 못 채운다. **/
    const val MIN_FRAME_EDGE = 240

    // ---------------------------------------------------------------------
    // 저장
    // ---------------------------------------------------------------------

    /**
        저장 프레임의 긴 변 최대 길이(px). 0이면 원본 해상도 그대로.
        MTCNN이 얼굴을 50px 이상으로 잡아야 하므로 과하게 줄이지 않는다.
    **/
    const val FRAME_MAX_EDGE = 1080

    const val JPEG_QUALITY = 92

    /** 세션 폴더 최대 보관 개수 (오래된 것부터 삭제) **/
    const val MAX_SESSIONS_KEPT = 40

    /** 전체 캡처 폴더 용량 상한(MB) **/
    const val MAX_TOTAL_STORAGE_MB = 1024L

    // ---------------------------------------------------------------------
    // 로깅
    // ---------------------------------------------------------------------

    const val TAG = "PixelAnalyzer"
    const val VERBOSE = true
}
