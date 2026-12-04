package com.example.myapplication

import android.accessibilityservice.AccessibilityService
import android.graphics.Rect
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import com.example.myapplication.capture.CaptureConfig
import com.example.myapplication.detect.VerdictOverlay

/**
    유튜브 화면을 읽어 지금 어디를 캡처해야 하는가를 판단하는 접근성 서비스.
     판단하는 것
    - 일반 영상 / 쇼츠 / 전체화면 모드
    - 플레이어 영역 좌표
    - 플레이어 컨트롤이 떠 있는지 (UI가 프레임에 섞이는 구간)
    - 광고 재생 중인지 (데이터셋에서 제외)
    - 스크롤, 스와이프 중인지

    설계 메모
    - AccessibilityNodeInfo.recycle()은 호출하지 않는다.
    API 33부터 deprecated이며(내부적으로 no-op), 이중 recycle이
    픽셀 뽑던중 발생한 문제점.txt의 4번 크래시 원인이었다.
    - 뷰 ID는 유튜브 버전마다 바뀐다. 하나에 의존하지 않고 후보 목록 + 기하학
    휴리스틱(화면 대비 크기, 비율)을 함께 써서 버전 변화에 견디게 한다.
**/
class YouTubeAccessibilityService : AccessibilityService() {

    companion object {
        private const val YOUTUBE_PKG = "com.google.android.youtube"

        /** 일반 영상 플레이어 후보 ID **/
        private val REGULAR_PLAYER_IDS = listOf(
            "$YOUTUBE_PKG:id/player_view",
            "$YOUTUBE_PKG:id/watch_player",
            "$YOUTUBE_PKG:id/video_player",
            "$YOUTUBE_PKG:id/player_fragment_container"
        )

        /** 컨트롤(재생바, 버튼)이 떠 있음을 알려주는 ID **/
        private val CONTROL_IDS = listOf(
            "$YOUTUBE_PKG:id/player_control_play_pause_replay_button",
            "$YOUTUBE_PKG:id/player_controls_container",
            "$YOUTUBE_PKG:id/controls_layout",
            "$YOUTUBE_PKG:id/time_bar_current_time",
            "$YOUTUBE_PKG:id/player_overflow_button"
        )

        private val PLAYBACK_ACTION_IDS = listOf(
            "$YOUTUBE_PKG:id/player_control_play_pause_replay_button",
            "$YOUTUBE_PKG:id/reel_player_underlay"
        )

        /** 광고 재생 중임을 알려주는 ID **/
        private val AD_IDS = listOf(
            "$YOUTUBE_PKG:id/ad_progress_text",
            "$YOUTUBE_PKG:id/ad_countdown",
            "$YOUTUBE_PKG:id/skip_ad_button",
            "$YOUTUBE_PKG:id/ad_cta_button",
            "$YOUTUBE_PKG:id/ad_badge"
        )

        /** 좌표 재계산 최소 간격 — 접근성 이벤트는 초당 수십 건씩 쏟아진다 **/
        private const val UPDATE_THROTTLE_MS = 120L
    }

    private var lastUpdateAt = 0L
    private var lastLoggedMode: String? = null
    private var lastIgnoredScrollLogAt = 0L
    private val shortsScrollDetector = ShortsScrollDetector()
    private val transitionHandler = Handler(Looper.getMainLooper())
    private val identityPoller = object : Runnable {
        override fun run() {
            scheduleUpdate(force = true)
            transitionHandler.postDelayed(this, 200L)
        }
    }
    private val finishShortsTransition = object : Runnable {
        override fun run() {
            if (SharedContext.finishShortsTransition()) {
                Log.d(CaptureConfig.TAG, "쇼츠 이동 완료: 새 수집 영상 epoch=${SharedContext.videoEpoch.get()}")
                scheduleUpdate(force = true)
            } else if (SharedContext.isScrolling) {
                transitionHandler.postDelayed(this, CaptureConfig.SCROLL_SETTLE_MS)
            }
        }
    }

    /** 무시한 스크롤 이벤트를 3초에 한 번만 알린다 (초당 수십 건씩 온다) **/
    private fun logIgnoredScroll(event: AccessibilityEvent, sourceId: String?) {
        val now = System.currentTimeMillis()
        if (now - lastIgnoredScrollLogAt < 3000) return
        lastIgnoredScrollLogAt = now
        Log.d(CaptureConfig.TAG,
            "스크롤 이벤트 무시: mode=${SharedContext.currentVideoMode} " +
                "source=$sourceId class=${event.className} y=${event.scrollY} index=${event.fromIndex}")
    }

    override fun onServiceConnected() {
        super.onServiceConnected()
        Log.d(CaptureConfig.TAG, "접근성 서비스 연결됨")
        VerdictOverlay.attach(this)
        transitionHandler.removeCallbacks(identityPoller)
        transitionHandler.post(identityPoller)
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        if (event == null) return

        // 판정 오버레이 창이 만든 이벤트를 유튜브 이탈로 보지 않는다.
        if (event.packageName?.toString() == packageName) return

        if (event.packageName?.toString() != YOUTUBE_PKG) {
            shortsScrollDetector.reset()
            // 유튜브를 벗어나면 캡처를 즉시 멈춘다
            if (SharedContext.youtubePlayerBounds != null) {
                SharedContext.updateBounds(null)
                SharedContext.currentVideoMode = null
                SharedContext.isControlsVisible = false
                SharedContext.isAdPlaying = false
                lastLoggedMode = null
                VerdictOverlay.refresh()
            }
            return
        }

        when (event.eventType) {
            AccessibilityEvent.TYPE_VIEW_SCROLLED -> {
                scheduleUpdate(force = true)
                val source = try { event.source } catch (_: Exception) { null }
                val sourceId = source?.viewIdResourceName
                val moved = shortsScrollDetector.onScroll(
                    mode = SharedContext.currentVideoMode,
                    videoEpoch = SharedContext.videoEpoch.get(),
                    windowId = event.windowId,
                    sourceId = sourceId,
                    sourceVisible = source?.isVisibleToUser == true,
                    scrollY = event.scrollY,
                    fromIndex = event.fromIndex,
                    deltaY = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) event.scrollDeltaY else null
                )
                if (moved) {
                    SharedContext.beginShortsTransition()
                    transitionHandler.removeCallbacks(finishShortsTransition)
                    transitionHandler.postDelayed(finishShortsTransition, CaptureConfig.SCROLL_SETTLE_MS)
                } else if (CaptureConfig.VERBOSE) {
                    logIgnoredScroll(event, sourceId)
                }
            }
            AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED,
            AccessibilityEvent.TYPE_WINDOWS_CHANGED -> scheduleUpdate(force = true)
            AccessibilityEvent.TYPE_VIEW_CLICKED -> scheduleUpdate(force = true)
            AccessibilityEvent.TYPE_WINDOW_CONTENT_CHANGED -> scheduleUpdate(force = false)
        }
    }

    private fun scheduleUpdate(force: Boolean) {
        val now = System.currentTimeMillis()
        if (!force && now - lastUpdateAt < UPDATE_THROTTLE_MS) return
        lastUpdateAt = now
        try {
            updateState()
        } catch (t: Throwable) {
            Log.e(CaptureConfig.TAG, "상태 갱신 실패: ${t.javaClass.simpleName} ${t.message}")
        }
        // 플레이어가 움직이거나 사라지면 오버레이도 따라간다.
        VerdictOverlay.refresh()
    }

    // ==================================================================

    private fun updateState() {
        val root = rootInActiveWindow
        if (root == null || !root.refresh() || root.packageName?.toString() != YOUTUBE_PKG) {
            SharedContext.observeShortsIdentity(null)
            shortsScrollDetector.reset()
            SharedContext.updateBounds(null)
            SharedContext.currentVideoMode = null
            return
        }

        val screen = Rect()
        root.getBoundsInScreen(screen)
        val screenWidth = if (screen.width() > 0) screen.width() else resources.displayMetrics.widthPixels
        val screenHeight = if (screen.height() > 0) screen.height() else resources.displayMetrics.heightPixels

        // 광고 / 컨트롤 노출 여부
        SharedContext.isAdPlaying = hasAnyId(root, AD_IDS)
        SharedContext.isControlsVisible = hasAnyVisibleId(root, CONTROL_IDS)

        // 1) 일반 영상 우선 — reel 계열 ID가 일반 영상에도 존재하는 버전이 있어
        //    쇼츠를 먼저 보면 오탐이 난다 (문제점 5번)
        val regular = findValidRegularPlayer(root, screenWidth, screenHeight)
        if (regular != null) {
            SharedContext.resetShortsIdentity()
            applyMode("regular", regular, screenWidth, screenHeight)
            updatePlaybackUi(root)
            return
        }

        // 2) 쇼츠
        val shorts = ShortsAnalyzer.analyze(root, screenWidth, screenHeight)
        if (shorts != null) {
            applyMode("shorts", shorts, screenWidth, screenHeight)
            val identity = ShortsAnalyzer.readIdentity(root, shorts)
            if (SharedContext.observeShortsIdentity(identity)) {
                Log.d(CaptureConfig.TAG,
                    "쇼츠 화면 식별: epoch=${SharedContext.videoEpoch.get()} channel=${identity?.channel} title=${identity?.title}")
            }
            updatePlaybackUi(root)
            return
        }

        // 3) 둘 다 아님 (홈 피드, 검색, 댓글 화면 등)
        if (SharedContext.youtubePlayerBounds != null) {
            SharedContext.observeShortsIdentity(null)
            shortsScrollDetector.reset()
            SharedContext.updateBounds(null)
            SharedContext.currentVideoMode = null
            lastLoggedMode = null
        }
    }

    private fun applyMode(mode: String, bounds: Rect, screenWidth: Int, screenHeight: Int) {
        if (SharedContext.currentVideoMode != mode) shortsScrollDetector.reset()
        SharedContext.currentVideoMode = mode
        SharedContext.isFullscreen =
            bounds.height() >= screenHeight * 0.92f && bounds.width() >= screenWidth * 0.92f
        SharedContext.updateBounds(bounds)
        SharedContext.playerScreenLandscape = screenWidth > screenHeight

        if (lastLoggedMode != mode) {
            lastLoggedMode = mode
            Log.d(
                CaptureConfig.TAG,
                "$mode 모드: $bounds (${bounds.width()}x${bounds.height()}) " +
                        "fullscreen=${SharedContext.isFullscreen}"
            )
        }
    }

    // ------------------------------------------------------------------

    private fun updatePlaybackUi(root: AccessibilityNodeInfo) {
        for (id in PLAYBACK_ACTION_IDS) {
            for (node in safeFindByViewId(root, id)) {
                if (!node.isVisibleToUser) continue
                val paused = PlaybackUiState.pausedFromAction(node.contentDescription)
                    ?: PlaybackUiState.pausedFromAction(node.text)
                if (paused != null) {
                    SharedContext.updateUiPlaybackState(paused)
                    return
                }
            }
        }
    }

    /**
        일반 영상 플레이어를 찾되, 좌표가 실제 플레이어로 볼 만한지 검증한다.
        미니플레이어(아주 작음)나 전체 화면 컨테이너 오인을 걸러낸다.
    **/
    private fun findValidRegularPlayer(
        root: AccessibilityNodeInfo,
        screenWidth: Int,
        screenHeight: Int
    ): Rect? {
        for (id in REGULAR_PLAYER_IDS) {
            val nodes = safeFindByViewId(root, id)
            for (node in nodes) {
                if (!node.refresh() || !node.isVisibleToUser) continue
                val bounds = Rect()
                node.getBoundsInScreen(bounds)
                if (isPlausiblePlayer(bounds, screenWidth, screenHeight)) return bounds
            }
        }
        return null
    }

    /**
        플레이어로 볼 만한 크기인가.
        - 폭이 화면의 절반 이상
        - 높이가 화면의 MIN_PLAYER_HEIGHT_RATIO 이상 (미니플레이어 제외)
        - 화면 안쪽에 실제로 놓여 있음
    **/
    private fun isPlausiblePlayer(bounds: Rect, screenWidth: Int, screenHeight: Int): Boolean {
        if (bounds.width() <= 0 || bounds.height() <= 0) return false
        if (bounds.width() < screenWidth * 0.5f) return false
        if (bounds.height() < screenHeight * CaptureConfig.MIN_PLAYER_HEIGHT_RATIO) return false
        if (bounds.top >= screenHeight || bounds.bottom <= 0) return false
        return true
    }

    // ------------------------------------------------------------------

    private fun hasAnyId(root: AccessibilityNodeInfo, ids: List<String>): Boolean {
        for (id in ids) if (safeFindByViewId(root, id).isNotEmpty()) return true
        return false
    }

    private fun hasAnyVisibleId(root: AccessibilityNodeInfo, ids: List<String>): Boolean {
        for (id in ids) {
            for (node in safeFindByViewId(root, id)) {
                if (node.isVisibleToUser) return true
            }
        }
        return false
    }

    private fun safeFindByViewId(
        root: AccessibilityNodeInfo,
        id: String
    ): List<AccessibilityNodeInfo> = try {
        root.findAccessibilityNodeInfosByViewId(id) ?: emptyList()
    } catch (t: Throwable) {
        emptyList()
    }

    override fun onInterrupt() {}

    override fun onDestroy() {
        transitionHandler.removeCallbacks(identityPoller)
        SharedContext.observeShortsIdentity(null)
        transitionHandler.removeCallbacks(finishShortsTransition)
        SharedContext.finishShortsTransition(SharedContext.lastScrollAt + CaptureConfig.SCROLL_SETTLE_MS)
        shortsScrollDetector.reset()
        SharedContext.updateBounds(null)
        SharedContext.currentVideoMode = null
        VerdictOverlay.detach()
        super.onDestroy()
    }
}
