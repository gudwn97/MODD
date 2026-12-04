package com.example.myapplication

import android.graphics.Rect
import android.media.session.PlaybackState
import com.example.myapplication.capture.CaptureConfig
import java.util.concurrent.atomic.AtomicLong

/**
    접근성 서비스 / 미디어세션 트래커 / 캡처 서비스가 공유하는 런타임 상태.
    서로 다른 스레드에서 읽고 쓰므로 모든 필드는 @Volatile 이다.
**/
object SharedContext {

    // ------------------------------------------------------------------
    // 재생 상태
    // ------------------------------------------------------------------

    @Volatile
    var isYouTubePlaying: Boolean = false
        set(value) {
            if (value && !field) playbackStartedAt = System.currentTimeMillis()
            field = value
        }

    @Volatile
    private var reportedPlaybackState: Int? = null

    @Volatile
    var isPlayerPausedInUi: Boolean = false
        private set

    @Synchronized
    fun updateReportedPlaybackState(state: Int?) {
        val changed = reportedPlaybackState != state
        reportedPlaybackState = state
        isYouTubePlaying = state == PlaybackState.STATE_PLAYING || state == PlaybackState.STATE_CONNECTING
        if (changed && isYouTubePlaying) updateUiPlaybackState(false)
    }

    @Synchronized
    fun updateUiPlaybackState(paused: Boolean?) {
        if (paused == null) return
        if (isPlayerPausedInUi && !paused) playbackStartedAt = System.currentTimeMillis()
        isPlayerPausedInUi = paused
    }

    /** 상태 미보고는 명시적인 일시정지와 구분하며 일반 영상에는 대체 판정을 쓰지 않는다. **/
    internal fun playbackCaptureSource(hasPlayer: Boolean = youtubePlayerBounds != null): PlaybackCaptureSource {
        if (isPlayerPausedInUi) return PlaybackCaptureSource.BLOCKED
        if (isYouTubePlaying) return PlaybackCaptureSource.MEDIA_SESSION
        val unreported = reportedPlaybackState == null || reportedPlaybackState == PlaybackState.STATE_NONE
        return if (unreported && currentVideoMode == "shorts" && hasPlayer) {
            PlaybackCaptureSource.SHORTS_VISIBLE
        } else {
            PlaybackCaptureSource.BLOCKED
        }
    }

    /** 재생이 시작(또는 재개)된 시각 — 워밍업 판정용 **/
    @Volatile
    var playbackStartedAt: Long = 0L

    /** MediaSession이 보고하는 현재 재생 위치(ms). 없으면 -1 **/
    @Volatile
    var playbackPositionMs: Long = -1L

    /** 영상 총 길이(ms). 없으면 -1 **/
    @Volatile
    var durationMs: Long = -1L

    // ------------------------------------------------------------------
    // 화면 좌표
    // ------------------------------------------------------------------

    /** 접근성 트리에서 찾은 플레이어 영역 **/
    @Volatile
    var youtubePlayerBounds: Rect? = null

    @Volatile
    var playerScreenLandscape: Boolean? = null

    /** 레터박스를 제거한 실제 영상 영역 (캡처 서비스가 계산해서 채움) **/
    @Volatile
    var contentBounds: Rect? = null

    /** 마지막으로 좌표가 바뀐 시각 — 안정화 대기용 **/
    @Volatile
    var lastBoundsChangeAt: Long = 0L

    /** 좌표를 갱신하면서 변경 시각을 함께 관리한다 **/
    fun updateBounds(rect: Rect?) {
        val prev = youtubePlayerBounds
        if (prev == null && rect == null) return
        if (prev == null || rect == null || prev != rect) {
            lastBoundsChangeAt = System.currentTimeMillis()
        }
        youtubePlayerBounds = rect
    }

    // ------------------------------------------------------------------
    // 화면 상황
    // ------------------------------------------------------------------

    /** "regular" | "shorts" | null **/
    private var lastVideoMode: String? = null
    @Volatile
    var currentVideoMode: String? = null
        @Synchronized
        set(value) {
            if (value != null && lastVideoMode != null && value != lastVideoMode) {
                videoEpoch.incrementAndGet()
                videoTitle = null
                videoChannel = null
                durationMs = -1L
                playbackPositionMs = -1L
                awaitingShortsMetadata = false
                shortsTransitionPending = false
                resetShortsIdentity()
            }
            if (value != null) lastVideoMode = value
            if (field != value) {
                lastScrollAt = 0L
                isPlayerPausedInUi = false
                if (value == "shorts") playbackStartedAt = System.currentTimeMillis()
            }
            field = value
        }

    /** 전체화면(가로) 여부 **/
    @Volatile
    var isFullscreen: Boolean = false

    /** 마지막 쇼츠 스크롤 이벤트 시각 (0이면 기록 없음) **/
    @Volatile
    var lastScrollAt: Long = 0L

    @Volatile
    private var shortsTransitionPending = false
    private var shortsTransitionStartEpoch = -1L
    private var awaitingShortsMetadata = false
    private val shortsIdentityTracker = ShortsIdentityTracker()
    @Volatile private var shortsIdentityPending = false
    @Volatile private var shortsIdentityPendingSince = 0L
    private var lastShortsIdentityAt = 0L

    @Synchronized
    internal fun observeShortsIdentity(identity: ShortsIdentity?, now: Long = System.currentTimeMillis()): Boolean {
        if (currentVideoMode != "shorts") return false
        val result = shortsIdentityTracker.observe(identity, videoEpoch.get(), now)
        if (result.pending && !shortsIdentityPending) shortsIdentityPendingSince = now
        shortsIdentityPending = result.pending
        if (identity != null) lastShortsIdentityAt = now
        val confirmed = result.identity ?: run {
            if (identity != null && !result.pending) {
                videoTitle = identity.title
                videoChannel = identity.channel
            }
            return false
        }
        if (result.newEpoch) {
            durationMs = -1L
            playbackPositionMs = -1L
            playbackStartedAt = now
            isPlayerPausedInUi = false
            videoEpoch.incrementAndGet()
            awaitingShortsMetadata = true
        }
        videoTitle = confirmed.title
        videoChannel = confirmed.channel
        shortsIdentityTracker.acknowledgeEpoch(videoEpoch.get())
        return true
    }

    @Synchronized
    fun resetShortsIdentity() {
        shortsIdentityTracker.reset()
        shortsIdentityPending = false
        lastShortsIdentityAt = 0L
    }

    /** 실제 쇼츠 이동을 한 번의 전환으로 묶고 세션 확정 전까지 캡처를 막는다. **/
    @Synchronized
    fun beginShortsTransition(now: Long = System.currentTimeMillis()) {
        if (currentVideoMode != "shorts") return
        if (!shortsTransitionPending) {
            shortsTransitionStartEpoch = videoEpoch.get()
            shortsTransitionPending = true
            awaitingShortsMetadata = false
        }
        lastScrollAt = now
    }

    /** 이동이 멈추면 메타데이터가 누락되어도 새 영상으로 분리한다. **/
    @Synchronized
    fun finishShortsTransition(now: Long = System.currentTimeMillis()): Boolean {
        if (!shortsTransitionPending || now - lastScrollAt < CaptureConfig.SCROLL_SETTLE_MS) return false
        if (videoEpoch.get() == shortsTransitionStartEpoch) {
            videoTitle = null
            videoChannel = null
            durationMs = -1L
            playbackPositionMs = -1L
            videoEpoch.incrementAndGet()
            awaitingShortsMetadata = currentVideoMode != "regular"
        }
        playbackStartedAt = now
        isPlayerPausedInUi = false
        shortsTransitionPending = false
        return true
    }

    /**
        이동 후 대기 시간과 세션 전환 확정 여부로 캡처를 보류한다.
        접근성 서비스의 지연 콜백이 추가 이벤트 없이도 세션을 확정하고 대기를 해제한다.
    **/
    val isScrolling: Boolean
        get() = isScrollingAt(System.currentTimeMillis())

    private fun isScrollingAt(now: Long): Boolean {
        // 식별 불가가 길어지면 무한정 막지 않는다. 실제 이동은 스크롤 감지가 잡는다.
        if (shortsIdentityPending &&
            now - shortsIdentityPendingSince < CaptureConfig.IDENTITY_PENDING_MAX_MS
        ) return true
        if (shortsTransitionPending) return true
        val scrolledAt = lastScrollAt
        // 일반 영상의 진행바/목록 이벤트나 이전 쇼츠의 기록으로 캡처를 막지 않는다.
        return currentVideoMode == "shorts" && scrolledAt > 0L &&
            now - scrolledAt < CaptureConfig.SCROLL_SETTLE_MS
    }

    fun markScrolled() {
        if (currentVideoMode == "shorts") lastScrollAt = System.currentTimeMillis()
    }

    /** 플레이어 컨트롤(재생바, 버튼)이 떠 있는 상태 — 프레임에 UI가 섞인다 **/
    @Volatile
    var isControlsVisible: Boolean = false
        set(value) {
            if (value && !field) controlsVisibleSince = System.currentTimeMillis()
            field = value
        }

    /** 컨트롤이 뜨기 시작한 시각 — 너무 오래 막지 않기 위한 기준 **/
    @Volatile
    var controlsVisibleSince: Long = 0L

    /** 광고 재생 중 — 데이터셋에서 제외한다 **/
    @Volatile
    var isAdPlaying: Boolean = false

    // ------------------------------------------------------------------
    // 영상 식별
    // ------------------------------------------------------------------

    @Volatile
    var videoTitle: String? = null

    @Volatile
    var videoChannel: String? = null

    /**
        영상이 바뀔 때마다 증가하는 에폭.
        캡처 서비스는 이 값이 자기가 들고 있는 값과 다르면 세션을 새로 연다.
    **/
    val videoEpoch = AtomicLong(0L)

    @Synchronized
    fun updateVideoMetadata(title: String?, channel: String?, duration: Long) {
        // 쇼츠의 화면 식별 결과를 지연된 이전 영상 정보로 덮어쓰지 않는다.
        if (currentVideoMode == "shorts" || awaitingShortsMetadata) return
        if (!title.isNullOrBlank()) videoTitle = title
        if (!channel.isNullOrBlank()) videoChannel = channel
        if (duration > 0L) durationMs = duration
    }

    @Synchronized
    fun markVideoChanged(title: String?, channel: String?, duration: Long = -1L) {
        // 최근 화면에서 식별한 쇼츠가 있으면 MediaSession의 지연 갱신으로 다시 분리하지 않는다.
        val screenIdentityActive = currentVideoMode == "shorts" && lastShortsIdentityAt > 0L &&
            System.currentTimeMillis() - lastShortsIdentityAt < 1000L
        val alreadySeparated = shortsTransitionPending && videoEpoch.get() != shortsTransitionStartEpoch
        val adoptMetadata = currentVideoMode == "shorts" && (awaitingShortsMetadata || alreadySeparated || screenIdentityActive)
        if (!screenIdentityActive) {
            videoTitle = title
            videoChannel = channel
        }
        durationMs = duration.takeIf { it > 0L } ?: -1L
        if (!adoptMetadata) {
            isPlayerPausedInUi = false
            videoEpoch.incrementAndGet()
        }
        awaitingShortsMetadata = false
    }

    @Synchronized
    fun updatePlaybackPosition(position: Long) {
        // 이전 쇼츠의 메타데이터가 그대로인 동안 그 재생 위치를 새 영상에 기록하지 않는다.
        if (!awaitingShortsMetadata) playbackPositionMs = position
    }

    // ------------------------------------------------------------------
    // 캡처 게이트 — "지금 프레임을 저장해도 되는가"에 대한 단일 판정 지점
    // ------------------------------------------------------------------

    fun captureAllowed(now: Long): CaptureGate {
        if (playbackCaptureSource() == PlaybackCaptureSource.BLOCKED) return CaptureGate.NOT_PLAYING
        if (CaptureConfig.SKIP_ADS && isAdPlaying) return CaptureGate.AD
        if (isScrollingAt(now)) return CaptureGate.SCROLLING
        if (youtubePlayerBounds == null) return CaptureGate.NO_BOUNDS
        if (now - lastBoundsChangeAt < CaptureConfig.BOUNDS_SETTLE_MS) return CaptureGate.BOUNDS_UNSTABLE
        if (now - playbackStartedAt < CaptureConfig.PLAYBACK_WARMUP_MS) return CaptureGate.WARMUP
        // 컨트롤이 떠 있어도 CONTROLS_GATE_MAX_WAIT_MS를 넘기면 수집을 시작한다.
        if (CaptureConfig.SKIP_WHILE_CONTROLS_VISIBLE && isControlsVisible &&
            now - controlsVisibleSince < CaptureConfig.CONTROLS_GATE_MAX_WAIT_MS
        ) {
            return CaptureGate.CONTROLS_VISIBLE
        }
        return CaptureGate.OK
    }

    @Synchronized
    fun reset() {
        resetShortsIdentity()
        shortsTransitionPending = false
        shortsTransitionStartEpoch = -1L
        awaitingShortsMetadata = false
        isYouTubePlaying = false
        reportedPlaybackState = null
        isPlayerPausedInUi = false
        playbackPositionMs = -1L
        durationMs = -1L
        youtubePlayerBounds = null
        playerScreenLandscape = null
        contentBounds = null
        lastVideoMode = null
        currentVideoMode = null
        isFullscreen = false
        lastScrollAt = 0L
        isControlsVisible = false
        isAdPlaying = false
        videoTitle = null
        videoChannel = null
    }
}

enum class PlaybackCaptureSource { BLOCKED, MEDIA_SESSION, SHORTS_VISIBLE }

enum class CaptureGate {
    OK, NOT_PLAYING, AD, SCROLLING, NO_BOUNDS, BOUNDS_UNSTABLE, WARMUP, CONTROLS_VISIBLE;

    val label: String
        get() = when (this) {
            OK -> "정상"
            NOT_PLAYING -> "재생 중 아님"
            AD -> "광고 재생 중"
            SCROLLING -> "스크롤 중"
            NO_BOUNDS -> "플레이어 미탐지"
            BOUNDS_UNSTABLE -> "좌표 안정화 대기"
            WARMUP -> "재생 워밍업"
            CONTROLS_VISIBLE -> "컨트롤 표시 중"
        }
}
