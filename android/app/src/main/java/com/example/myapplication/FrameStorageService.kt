package com.example.myapplication

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.graphics.Rect
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.util.DisplayMetrics
import android.util.Log
import android.view.WindowManager
import android.view.Display
import androidx.core.app.NotificationCompat
import com.example.myapplication.capture.CaptureConfig
import com.example.myapplication.capture.DatasetExporter
import com.example.myapplication.capture.FramePipeline
import com.example.myapplication.capture.FrameQuality
import com.example.myapplication.detect.DeepfakeClassifier
import com.example.myapplication.detect.DetectorConfig
import com.example.myapplication.detect.FaceCropper
import com.example.myapplication.detect.RlFrameStats
import com.example.myapplication.detect.RlVerdictPolicy
import com.example.myapplication.detect.RlWeights
import com.example.myapplication.detect.RlContinuousDisplay
import com.example.myapplication.detect.VerdictAggregator
import com.example.myapplication.detect.VerdictOverlay
import com.example.myapplication.detect.VerdictState

/**
    유튜브 플레이어를 캡처하고 레터박스와 저품질 프레임을 제외한 뒤,
    탐지 모드에서는 학생 모델로 바로 판정해 오버레이에 띄우고
    수집 모드에서는 교사 모델 입력용 JPEG와 세션 메타데이터를 저장한다.
**/
class FrameStorageService : Service() {

    companion object {
        const val ACTION_START = "com.example.myapplication.action.START"
        const val ACTION_STOP = "com.example.myapplication.action.STOP"
        const val ACTION_EXPORT = "com.example.myapplication.action.EXPORT"

        /** true면 프레임을 저장하지 않고 기기에서 바로 판정한다 **/
        const val EXTRA_DETECT = "DETECT_MODE"

        private const val CHANNEL_ID = "frame_storage_channel"
        private const val NOTIFICATION_ID = 1

        @Volatile
        var isRunning: Boolean = false
            private set

        @Volatile
        var isDetecting: Boolean = false
            private set

        /** UI 표시용 상태 **/
        @Volatile var lastStatusLine: String = "대기 중"
    }

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var backgroundThread: HandlerThread? = null
    private var backgroundHandler: Handler? = null

    private lateinit var pipeline: FramePipeline

    // ---- 탐지 모드 -----------------------------------------------------
    private var detectMode = false
    private var faceCropper: FaceCropper? = null
    private var classifier: DeepfakeClassifier? = null
    private var detectorFailed = false
    private val aggregator = VerdictAggregator()
    /** USE_RL_POLICY 일 때만 쓰는 강화학습 판정 정책. 로드 실패하면 null 이고 고정 규칙으로 동작한다. **/
    private var rlPolicy: RlVerdictPolicy? = null
    /** 실시간 모드에서 화면에 띄울 판정 관리 **/
    private val rlDisplay = RlContinuousDisplay()

    private var screenWidth = 0
    private var screenHeight = 0
    private var screenDpi = 0

    // ---- 세션 상태 -----------------------------------------------------
    private var sessionEpoch = -1L
    /** 목표 수집을 마친 영상. 세션 종료/좌표 변경과 별개로 다음 영상까지 유지한다. **/
    private var completedVideoEpoch = -1L
    private var sessionBounds: Rect? = null
    private var sessionFrames = 0
    private var sessionDurationMs = -1L
    private var readyMarked = false
    private var cachedContentRect: Rect? = null
    private var geometryReadyAt = 0L

    // ---- 샘플링 상태 ---------------------------------------------------
    /**
        수집 단계.
         BURST  — 영상이 끝나기 전에 판정해야 하므로 앞부분에서 몰아 담는다
         STEADY — 판정용 표본이 확보된 뒤 뒷구간을 성기게 보탠다
    **/
    private enum class Phase { BURST, STEADY }

    private var phase = Phase.BURST
    private var lastSampleAt = 0L
    private var sampleIntervalMs = CaptureConfig.BURST_INTERVAL_MS
    private var lastHash = 0L
    private var consecutiveDuplicates = 0
    private var lastGateLogAt = 0L
    private var lastPlaybackSource: PlaybackCaptureSource? = null

    // ---- 재사용 버퍼 ---------------------------------------------------
    private var reusableFull: Bitmap? = null
    private var reusableFullWidth = 0
    private var reusableFullHeight = 0

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onCapturedContentResize(width: Int, height: Int) {
            resizeCaptureSurface(width, height)
        }

        override fun onStop() {
            Log.d(CaptureConfig.TAG, "MediaProjection 종료됨 — 서비스 정리")
            closeSession("projection_stopped")
            stopSelf()
        }
    }

    private val displayListener = object : DisplayManager.DisplayListener {
        override fun onDisplayAdded(displayId: Int) {}
        override fun onDisplayRemoved(displayId: Int) {}
        override fun onDisplayChanged(displayId: Int) {
            if (displayId != Display.DEFAULT_DISPLAY || Build.VERSION.SDK_INT >= 34) return
            readScreenMetrics()
            resizeCaptureSurface(screenWidth, screenHeight)
        }
    }

    // ==================================================================

    override fun onCreate() {
        super.onCreate()
        backgroundThread = HandlerThread("FrameCaptureThread").apply { start() }
        backgroundHandler = Handler(backgroundThread!!.looper)

        pipeline = FramePipeline(this)
        readScreenMetrics()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                closeSession("user_stop")
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_EXPORT -> {
                backgroundHandler?.post { exportAll() }
                return START_STICKY
            }
        }

        // Android 14+ : MediaProjection 획득 전에 반드시 FGS가 떠 있어야 한다
        startForegroundWithNotification("캡처 준비 중")

        if (mediaProjection == null) {
            detectMode = intent?.getBooleanExtra(EXTRA_DETECT, false) ?: false
            sampleIntervalMs = burstIntervalMs()
            if (!startCaptureEngine(intent)) {
                Log.e(CaptureConfig.TAG, "캡처 엔진 시작 실패 — 서비스 종료")
                stopSelf()
                return START_NOT_STICKY
            }
            isDetecting = detectMode
            VerdictOverlay.setActive(detectMode)
        }
        isRunning = true
        return START_STICKY
    }

    // ------------------------------------------------------------------

    private fun readScreenMetrics() {
        val wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = wm.currentWindowMetrics.bounds
            screenWidth = bounds.width()
            screenHeight = bounds.height()
            screenDpi = resources.configuration.densityDpi
        } else {
            val metrics = DisplayMetrics()
            @Suppress("DEPRECATION")
            wm.defaultDisplay.getRealMetrics(metrics)
            screenWidth = metrics.widthPixels
            screenHeight = metrics.heightPixels
            screenDpi = metrics.densityDpi
        }
        Log.d(CaptureConfig.TAG, "화면 크기: ${screenWidth}x$screenHeight @${screenDpi}dpi")
    }

    private fun startCaptureEngine(intent: Intent?): Boolean {
        val resultCode = intent?.getIntExtra("RESULT_CODE", 0) ?: 0
        @Suppress("DEPRECATION")
        val resultData = intent?.getParcelableExtra<Intent>("RESULT_DATA")
        if (resultCode == 0 || resultData == null) {
            Log.e(CaptureConfig.TAG, "MediaProjection 권한 데이터 없음")
            return false
        }

        val pm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val projection = try {
            pm.getMediaProjection(resultCode, resultData)
        } catch (t: Throwable) {
            Log.e(CaptureConfig.TAG, "getMediaProjection 실패: ${t.message}")
            null
        } ?: return false

        mediaProjection = projection
        // API 34부터 createVirtualDisplay 이전에 콜백 등록이 필수
        projection.registerCallback(projectionCallback, backgroundHandler)

        imageReader = createImageReader(screenWidth, screenHeight)

        virtualDisplay = projection.createVirtualDisplay(
            "DeepfakeFrameCapture",
            screenWidth, screenHeight, screenDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader?.surface, null, backgroundHandler
        )

        (getSystemService(Context.DISPLAY_SERVICE) as DisplayManager)
            .registerDisplayListener(displayListener, backgroundHandler)

        updateNotification(if (detectMode) "영상 대기 중" else "수집 대기 중")
        return true
    }

    private fun createImageReader(width: Int, height: Int): ImageReader {
        return ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2).apply {
            setOnImageAvailableListener({ reader ->
                if (reader !== imageReader) return@setOnImageAvailableListener
                val image = try { reader.acquireLatestImage() } catch (t: Throwable) { null }
                    ?: return@setOnImageAvailableListener
                try {
                    onFrame(image)
                } catch (t: Throwable) {
                    Log.e(CaptureConfig.TAG, "프레임 처리 오류: ${t.javaClass.simpleName} ${t.message}")
                } finally {
                    try { image.close() } catch (_: Throwable) { }
                }
            }, backgroundHandler)
        }
    }

    /** 투영 크기가 바뀌면 같은 VirtualDisplay의 버퍼와 표면을 함께 교체한다. **/
    private fun resizeCaptureSurface(width: Int, height: Int) {
        if (width <= 0 || height <= 0) return
        val display = virtualDisplay ?: return
        val previous = imageReader ?: return
        if (previous.width == width && previous.height == height) return
        val replacement = createImageReader(width, height)
        previous.setOnImageAvailableListener(null, null)
        display.surface = null
        display.resize(width, height, screenDpi)
        imageReader = replacement
        display.surface = replacement.surface
        previous.close()
        screenWidth = width
        screenHeight = height
        cachedContentRect = null
        lastHash = 0L
        geometryReadyAt = System.currentTimeMillis() + CaptureConfig.BOUNDS_SETTLE_MS
        Log.d(CaptureConfig.TAG, "캡처 크기 갱신: ${width}x$height")
    }

    // ==================================================================
    // 프레임 처리
    // ==================================================================

    private fun onFrame(image: Image) {
        val now = System.currentTimeMillis()
        if (now < geometryReadyAt || image.width != screenWidth || image.height != screenHeight) return
        if (SharedContext.playerScreenLandscape != (image.width > image.height)) return

        // 1. 영상이 바뀌었으면 세션 교체
        val epoch = SharedContext.videoEpoch.get()
        if (epoch != sessionEpoch) {
            closeSession("video_changed")
            sessionEpoch = epoch
            completedVideoEpoch = -1L
            resetSamplingState()
            if (detectMode) {
                aggregator.reset()
                rlPolicy?.reset()
                rlDisplay.reset()
                VerdictOverlay.show(aggregator.current())
            }
        }

        // 세션을 닫으면 프레임 수는 0이 되지만, 같은 영상의 수집 완료 상태는 유지한다.
        // 좌표/재생 상태 처리보다 먼저 막아 전체화면 전환, 일시정지 후에도 재수집하지 않는다.
        if (completedVideoEpoch == epoch) return

        // 2. 캡처 가능 여부 (재생중 / 광고 / 스크롤 / 좌표 안정 / 컨트롤 노출)
        val playbackSource = SharedContext.playbackCaptureSource()
        if (playbackSource != lastPlaybackSource) {
            lastPlaybackSource = playbackSource
            if (playbackSource == PlaybackCaptureSource.SHORTS_VISIBLE) {
                Log.d(CaptureConfig.TAG, "재생 상태 미보고: 화면에 보이는 쇼츠 기준으로 수집")
            }
        }
        val gate = SharedContext.captureAllowed(now)
        if (gate != CaptureGate.OK) {
            if (now - lastGateLogAt > 3000) {
                lastGateLogAt = now
                lastStatusLine = "보류: ${gate.label}"
                if (CaptureConfig.VERBOSE) Log.d(CaptureConfig.TAG, "캡처 보류: ${gate.label}")
            }
            return
        }

        // 3. 샘플링 간격
        if (now - lastSampleAt < sampleIntervalMs) return

        val bounds = SharedContext.youtubePlayerBounds ?: return

        // 4. 미니플레이어처럼 너무 작은 영역은 무시
        if (bounds.height() < screenHeight * CaptureConfig.MIN_PLAYER_HEIGHT_RATIO) {
            lastStatusLine = "플레이어가 너무 작음 (미니플레이어)"
            return
        }

        // 같은 영상의 전체화면 전환은 수집 장수와 샘플링 단계를 유지한다.
        if (!FrameQuality.rectsClose(sessionBounds, bounds, 24)) {
            cachedContentRect = null
            lastHash = 0L
            consecutiveDuplicates = 0
            sessionBounds = Rect(bounds)
        }

        // 6. 화면 버퍼 → 플레이어 영역 비트맵
        val playerBitmap = cropFromImage(image, bounds) ?: return

        try {
            // 장면의 밝기와 화면비가 달라져도 첫 프레임의 잘못된 크롭을 유지하지 않는다.
            val detected = FrameQuality.detectContentRect(playerBitmap)
            val contentChanged = !FrameQuality.rectsClose(cachedContentRect, detected, 8)
            cachedContentRect = detected
            SharedContext.contentBounds = Rect(
                bounds.left + detected.left, bounds.top + detected.top,
                bounds.left + detected.right, bounds.top + detected.bottom
            )
            if (CaptureConfig.VERBOSE && contentChanged) {
                Log.d(CaptureConfig.TAG, "콘텐츠 영역: $cachedContentRect (플레이어 $bounds)")
            }

            val content = detected
            val frame = if (content.width() == playerBitmap.width &&
                content.height() == playerBitmap.height
            ) {
                playerBitmap
            } else {
                Bitmap.createBitmap(
                    playerBitmap, content.left, content.top, content.width(), content.height()
                )
            }

            try {
                processFrame(frame, bounds, now)
            } finally {
                if (frame !== playerBitmap) frame.recycle()
            }
        } finally {
            playerBitmap.recycle()
        }
    }

    private fun processFrame(frame: Bitmap, bounds: Rect, now: Long) {
        // 해상도가 너무 낮으면 PC에서 얼굴이 50px을 못 채운다
        if (minOf(frame.width, frame.height) < CaptureConfig.MIN_FRAME_EDGE) {
            lastStatusLine = "해상도 부족 (${frame.width}x${frame.height})"
            return
        }

        val metrics = FrameQuality.measure(frame)

        // 암전 (광고 전환, 로딩, 장면 전환)
        if (metrics.blackRatio > CaptureConfig.BLACK_FRAME_RATIO) {
            pipeline.currentSession?.noteBlack()
            lastSampleAt = now
            lastStatusLine = "암전 프레임 제외"
            return
        }

        // 흐림 (모션 블러, 디코딩 중)
        if (metrics.sharpness < CaptureConfig.MIN_SHARPNESS_VAR) {
            pipeline.currentSession?.noteBlur()
            lastSampleAt = now
            lastStatusLine = "흐린 프레임 제외"
            return
        }

        // 정지 화면 중복 제거
        // 버스트 구간은 간격이 짧아 연속 프레임이 원래 비슷하다 →
        // 거의 동일한 정지 화면만 걸러내도록 임계값을 낮춘다
        val duplicateThreshold = if (phase == Phase.BURST) {
            CaptureConfig.BURST_DUPLICATE_HAMMING_DIST
        } else {
            CaptureConfig.DUPLICATE_HAMMING_DIST
        }

        if (lastHash != 0L &&
            FrameQuality.hamming(lastHash, metrics.dHash) <= duplicateThreshold
        ) {
            consecutiveDuplicates++
            if (consecutiveDuplicates < CaptureConfig.FORCE_KEEP_AFTER_DUPLICATES) {
                pipeline.currentSession?.noteDuplicate()
                lastSampleAt = now
                lastStatusLine = "중복 프레임 제외"
                return
            }
        }
        consecutiveDuplicates = 0
        lastHash = metrics.dHash

        if (detectMode) {
            analyzeFrame(frame, bounds, now)
            return
        }

        // 품질 검사를 통과한 프레임을 현재 영상 세션에 저장한다.
        val result = synchronized(SharedContext) {
            // 크롭과 품질 검사 도중 시작된 전환의 프레임을 이전 세션에 넣지 않는다.
            if (SharedContext.videoEpoch.get() != sessionEpoch ||
                SharedContext.youtubePlayerBounds != bounds ||
                SharedContext.captureAllowed(System.currentTimeMillis()) != CaptureGate.OK
            ) return
            sessionDurationMs = SharedContext.durationMs
            pipeline.submit(
                frame = frame,
                videoEpoch = sessionEpoch,
                positionMs = SharedContext.playbackPositionMs,
                playerBounds = bounds,
                contentRect = cachedContentRect,
                metrics = metrics,
                title = SharedContext.videoTitle,
                channel = SharedContext.videoChannel,
                mode = SharedContext.currentVideoMode
            )
        }

        lastSampleAt = now
        if (!result.savedToDisk) return

        sessionFrames = result.sessionFrames

        //  판정 착수 기준 도달
        if (!readyMarked && sessionFrames >= CaptureConfig.READY_FRAMES) {
            readyMarked = true
            pipeline.markSessionReady(
                screenWidth, screenHeight, cachedContentRect, sessionDurationMs
            )
        }

        advanceSampling(burstDone = sessionFrames >= CaptureConfig.BURST_FRAMES)

        val phaseLabel = if (phase == Phase.BURST) "집중수집" else "정속"
        val readyMark = if (readyMarked) " · 판정가능" else ""
        lastStatusLine = "$phaseLabel $sessionFrames/${CaptureConfig.TARGET_FRAMES_PER_SESSION}장$readyMark"
        updateNotification(lastStatusLine)

        // 목표치를 채우면 세션을 닫는다 (같은 영상을 계속 봐도 더 쌓지 않음)
        if (sessionFrames >= CaptureConfig.TARGET_FRAMES_PER_SESSION) {
            completedVideoEpoch = sessionEpoch
            val completedFrames = sessionFrames
            Log.d(CaptureConfig.TAG, "목표 프레임 수 달성 → 세션 종료")
            closeSession("frame_budget_reached")
            lastStatusLine = "수집 완료 ${completedFrames}장 · 다음 영상 대기"
            updateNotification(lastStatusLine)
        }
    }

    /** 채택한 프레임 수에 맞춰 샘플링 단계와 간격을 조정한다. **/
    private fun advanceSampling(burstDone: Boolean) {
        if (phase == Phase.BURST) {
            if (burstDone) {
                phase = Phase.STEADY
                sampleIntervalMs = CaptureConfig.STEADY_INTERVAL_MS
                Log.d(CaptureConfig.TAG, "버스트 완료 (${sessionFrames}장) → 정속 수집")
            }
        } else {
            // 적응형 감쇠 — 긴 영상도 뒷구간까지 고르게 퍼지도록 간격을 늘린다
            if (sessionFrames % CaptureConfig.DECIMATE_EVERY == 0) {
                sampleIntervalMs = (sampleIntervalMs * CaptureConfig.DECIMATE_FACTOR).toLong()
                    .coerceAtMost(CaptureConfig.MAX_SAMPLE_INTERVAL_MS)
                if (CaptureConfig.VERBOSE) {
                    Log.d(CaptureConfig.TAG, "샘플 간격 조정 → ${sampleIntervalMs}ms (${sessionFrames}장)")
                }
            }
        }
    }

    // ==================================================================
    // 온디바이스 판정
    // ==================================================================

    /** 품질 검사를 통과한 프레임에서 얼굴을 찾아 점수를 내고 오버레이를 갱신한다. **/
    private fun analyzeFrame(frame: Bitmap, bounds: Rect, now: Long) {
        if (!ensureDetector()) return
        val cropper = faceCropper ?: return
        val model = classifier ?: return

        // 오버레이 글씨가 찍힌 영역을 프레임 좌표로 옮긴다.
        val content = cachedContentRect
        val overlayInFrame = VerdictOverlay.screenRect?.let {
            Rect(it).apply {
                offset(-(bounds.left + (content?.left ?: 0)), -(bounds.top + (content?.top ?: 0)))
            }
        }

        lastSampleAt = now
        val startedAt = System.currentTimeMillis()
        val face = cropper.cropPrimaryFace(frame, overlayInFrame)
        val rl = rlPolicy
        var faceSharpness = 0.0
        var faceAreaRatio = 0.0
        val logit = face?.let {
            try {
                if (rl != null) {
                    faceSharpness = RlFrameStats.faceSharpness(it)
                    faceAreaRatio = it.width.toDouble() * it.height / (frame.width.toDouble() * frame.height)
                }
                model.score(it)
            } finally { it.recycle() }
        }
        val frameSharpness = if (rl != null) RlFrameStats.frameSharpness(frame) else 0.0

        // 분석 도중 영상이 바뀌었으면 이전 영상의 점수를 새 영상에 넣지 않는다.
        if (SharedContext.videoEpoch.get() != sessionEpoch) return
        val continuous = rl != null && DetectorConfig.RL_CONTINUOUS
        val verdict = if (rl == null) {
            aggregator.addFrame(logit)
        } else {
            val raw = rl.addFrame(logit, faceSharpness, faceAreaRatio, frameSharpness)
            if (DetectorConfig.RL_CONTINUOUS) {
                rlDisplay.update(rl, raw).also {
                    rlDisplay.lastEpisode?.let { ep ->
                        Log.d(CaptureConfig.TAG, "RL 구간 판정 #${rlDisplay.episodes}: ${ep.state} " +
                            "(${ep.frames}장, score=${ep.score}) → 표시 ${it.state}")
                    }
                }
            } else raw
        }
        sessionFrames = verdict.frames
        VerdictOverlay.show(verdict)

        if (CaptureConfig.VERBOSE) {
            Log.d(CaptureConfig.TAG,
                "판정: ${verdict.state} score=${verdict.score} logit=$logit " +
                    "얼굴 ${verdict.faces}/${verdict.frames}장 ${System.currentTimeMillis() - startedAt}ms")
        }

        if (continuous) {
            // 실시간 모드는 간격을 늘리지 않고 일정하게 분석한다 (상한도 없음)
            sampleIntervalMs = DetectorConfig.RL_CONTINUOUS_INTERVAL_MS
            val line = "${VerdictOverlay.statusLine} · 실시간 판정 ${rlDisplay.episodes}회"
            if (line != lastStatusLine) {   // 알림은 내용이 바뀔 때만 갱신 (매 프레임 갱신하지 않게)
                lastStatusLine = line
                if (verdict.state != VerdictState.ANALYZING) updateNotification(line)
            }
            return
        }

        // 판정에 쓸 표본이 모이면 간격을 늘려 배터리와 발열을 아낀다.
        advanceSampling(
            burstDone = verdict.faces >= DetectorConfig.NUM_SAMPLED_FRAMES ||
                sessionFrames >= CaptureConfig.BURST_FRAMES
        )

        lastStatusLine = "${VerdictOverlay.statusLine} · 얼굴 ${verdict.faces}/${verdict.frames}장"
        if (verdict.state != VerdictState.ANALYZING) updateNotification(lastStatusLine)

        // RL 정책이 판정을 확정했으면 이 영상은 더 분석하지 않는다 (배터리·발열 절약)
        if (rl != null && rl.isDecided) {
            completedVideoEpoch = sessionEpoch
            Log.d(CaptureConfig.TAG, "RL 판정 확정 (${verdict.frames}장): ${VerdictOverlay.statusLine}")
            lastStatusLine = "판정 확정: ${VerdictOverlay.statusLine} · 다음 영상 대기"
            return
        }

        // 상한을 채우면 판정을 확정한다 (같은 영상을 계속 봐도 더 분석하지 않음)
        if (sessionFrames >= DetectorConfig.MAX_ANALYZED_FRAMES) {
            completedVideoEpoch = sessionEpoch
            Log.d(CaptureConfig.TAG, "분석 상한 도달 → 판정 확정: ${VerdictOverlay.statusLine}")
            lastStatusLine = "판정 확정: ${VerdictOverlay.statusLine} · 다음 영상 대기"
        }
    }

    /** 모델과 얼굴 검출기를 캡처 스레드에서 한 번만 올린다. **/
    private fun ensureDetector(): Boolean {
        if (classifier != null) return true
        if (detectorFailed) return false
        return try {
            val startedAt = System.currentTimeMillis()
            faceCropper = FaceCropper()
            classifier = DeepfakeClassifier(this)
            if (DetectorConfig.USE_RL_POLICY) {
                rlPolicy = try {
                    val json = assets.open(DetectorConfig.RL_POLICY_ASSET).bufferedReader().use { it.readText() }
                    val weights = RlWeights.fromJson(json)
                    if (DetectorConfig.RL_CONTINUOUS) RlVerdictPolicy(weights, DetectorConfig.RL_MAX_EPISODE_FRAMES)
                    else RlVerdictPolicy(weights)
                } catch (t: Throwable) {
                    // 정책 파일이 없거나 형식이 다르면 기존 고정 규칙으로 동작한다
                    Log.e(CaptureConfig.TAG, "RL 정책 로드 실패 → 고정 규칙 사용: ${t.javaClass.simpleName} ${t.message}")
                    null
                }
            }
            Log.d(CaptureConfig.TAG, "판정 모델 로드 완료 (${System.currentTimeMillis() - startedAt}ms, " +
                "판정=${if (rlPolicy != null) "RL 정책" else "고정 규칙"})")
            true
        } catch (t: Throwable) {
            detectorFailed = true
            Log.e(CaptureConfig.TAG, "판정 모델 로드 실패: ${t.javaClass.simpleName} ${t.message}")
            lastStatusLine = "판정 모델 로드 실패"
            VerdictOverlay.showFailure("모델 오류")
            false
        }
    }

    // ------------------------------------------------------------------

    /**
        ImageReader 버퍼에서 플레이어 영역만 잘라 비트맵으로 만든다.

        rowStride 패딩을 포함한 폭으로 한 번에 copyPixelsFromBuffer 한 뒤 잘라내는 방식이라
        픽셀 단위 루프보다 훨씬 빠르고 GC 부담도 없다.
    **/
    private fun cropFromImage(image: Image, bounds: Rect): Bitmap? {
        // 화면 회전 중 이전 크기의 버퍼에 새 좌표를 적용하지 않는다.
        if (bounds.left < 0 || bounds.top < 0 || bounds.right > image.width ||
            bounds.bottom > image.height) return null
        val plane = image.planes[0]
        val buffer = plane.buffer
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        if (pixelStride <= 0) return null

        val paddedWidth = rowStride / pixelStride
        if (paddedWidth <= 0) return null

        if (reusableFull == null ||
            reusableFullWidth != paddedWidth ||
            reusableFullHeight != image.height
        ) {
            reusableFull?.recycle()
            reusableFull = Bitmap.createBitmap(paddedWidth, image.height, Bitmap.Config.ARGB_8888)
            reusableFullWidth = paddedWidth
            reusableFullHeight = image.height
        }

        val whole = reusableFull ?: return null
        buffer.rewind()
        whole.copyPixelsFromBuffer(buffer)

        val left = bounds.left.coerceIn(0, image.width - 1)
        val top = bounds.top.coerceIn(0, image.height - 1)
        val right = bounds.right.coerceIn(left + 1, image.width)
        val bottom = bounds.bottom.coerceIn(top + 1, image.height)

        val w = right - left
        val h = bottom - top
        if (w < 32 || h < 32) return null

        return try {
            val sub = Bitmap.createBitmap(whole, left, top, w, h)
            // 크롭 영역이 원본과 완전히 같으면 Bitmap.createBitmap은 원본 인스턴스를
            // 그대로 돌려준다. 그걸 recycle하면 재사용 버퍼가 날아가므로 복사본을 쓴다.
            if (sub === whole) sub.copy(Bitmap.Config.ARGB_8888, false) else sub
        } catch (t: Throwable) {
            Log.e(CaptureConfig.TAG, "크롭 실패: ${t.message}")
            null
        }
    }

    // ------------------------------------------------------------------

    private fun closeSession(reason: String) {
        if (sessionFrames > 0 || pipeline.currentSession != null) {
            pipeline.closeSession(
                reason, screenWidth, screenHeight, cachedContentRect, sessionDurationMs
            )
        }
        sessionBounds = null
        sessionFrames = 0
        sessionDurationMs = -1L
        readyMarked = false
        cachedContentRect = null
    }

    private fun resetSamplingState() {
        // 새 영상은 항상 버스트로 시작한다 — 끝나기 전에 판정용 표본을 확보해야 한다
        phase = Phase.BURST
        lastSampleAt = 0L
        sampleIntervalMs = burstIntervalMs()
        lastHash = 0L
        consecutiveDuplicates = 0
        cachedContentRect = null
    }

    private fun burstIntervalMs(): Long =
        if (detectMode) DetectorConfig.BURST_INTERVAL_MS else CaptureConfig.BURST_INTERVAL_MS

    private fun exportAll() {
        closeSession("export")
        val result = DatasetExporter.exportAll(this)
        lastStatusLine = result
        updateNotification(result)
        Log.d(CaptureConfig.TAG, "내보내기: $result")
    }

    // ==================================================================
    // 알림
    // ==================================================================

    private fun startForegroundWithNotification(text: String) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID, "영상 프레임 수집", NotificationManager.IMPORTANCE_LOW
            )
            (getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager)
                .createNotificationChannel(channel)
        }

        val notification = buildNotification(text)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID, notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun buildNotification(text: String): Notification {
        val stopIntent = PendingIntent.getService(
            this, 0,
            Intent(this, FrameStorageService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val exportIntent = PendingIntent.getService(
            this, 1,
            Intent(this, FrameStorageService::class.java).setAction(ACTION_EXPORT),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        val builder = NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle(if (detectMode) "딥페이크 실시간 탐지 중" else "교사모델용 프레임 수집 중")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setOngoing(true)

        if (!detectMode) builder.addAction(0, "ZIP 내보내기", exportIntent)
        return builder.addAction(0, "중지", stopIntent).build()
    }

    private var lastNotificationAt = 0L
    private fun updateNotification(text: String) {
        val now = System.currentTimeMillis()
        if (now - lastNotificationAt < 1500) return
        lastNotificationAt = now
        try {
            (getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager)
                .notify(NOTIFICATION_ID, buildNotification(text))
        } catch (_: Throwable) { }
    }

    // ==================================================================

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        isRunning = false
        isDetecting = false
        VerdictOverlay.setActive(false)
        closeSession("service_destroyed")
        try { imageReader?.setOnImageAvailableListener(null, null) } catch (_: Throwable) { }
        (getSystemService(Context.DISPLAY_SERVICE) as DisplayManager).unregisterDisplayListener(displayListener)
        virtualDisplay?.release()
        imageReader?.close()
        try { mediaProjection?.unregisterCallback(projectionCallback) } catch (_: Throwable) { }
        mediaProjection?.stop()
        reusableFull?.recycle()
        reusableFull = null
        // 진행 중인 분석이 끝난 뒤 캡처 스레드에서 모델을 내린다.
        backgroundHandler?.post {
            try { classifier?.close() } catch (_: Throwable) { }
            try { faceCropper?.close() } catch (_: Throwable) { }
        }
        backgroundThread?.quitSafely()
        lastStatusLine = "중지됨"
        super.onDestroy()
    }
}
