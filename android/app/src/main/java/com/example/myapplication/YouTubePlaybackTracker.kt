package com.example.myapplication

import android.content.ComponentName
import android.content.Context
import android.media.MediaMetadata
import android.media.session.MediaController
import android.media.session.MediaSessionManager
import android.media.session.PlaybackState
import android.os.Handler
import android.os.Looper
import android.service.notification.NotificationListenerService
import android.util.Log
import com.example.myapplication.capture.CaptureConfig

/**
    MediaSession으로 유튜브 재생 상태와 "지금 무슨 영상인지"를 추적한다.

    하는 일
      - 재생/일시정지/버퍼링 상태 → SharedContext.isYouTubePlaying
      - 미디어 ID 또는 제목 변경으로 영상 전환 감지 → videoEpoch 증가 → 캡처 세션 분리
        (쇼츠는 접근성 서비스의 페이지 이동 신호로 메타데이터 누락을 보완한다)
      - 재생 위치(position) 주기적 갱신 → 프레임마다 기록해두면 PC에서
        영상 어느 지점의 프레임인지 알 수 있다
**/
class YouTubePlaybackTracker : NotificationListenerService() {

    companion object {
        private const val YOUTUBE_PKG = "com.google.android.youtube"
        private const val POSITION_POLL_MS = 500L
    }

    private var sessionManager: MediaSessionManager? = null
    private var youtubeController: MediaController? = null

    /** 채널과 길이의 지연 갱신은 같은 영상의 정보 보완으로 처리한다. **/
    private val videoIdentityTracker = VideoIdentityTracker()
    private var lastLoggedPlaybackState: Int? = null

    private val handler = Handler(Looper.getMainLooper())

    private val positionPoller = object : Runnable {
        override fun run() {
            val controller = youtubeController
            if (controller != null) {
                // 콜백이 누락되어도 재생 상태와 메타데이터를 함께 갱신한다.
                applyPlaybackState(controller.playbackState)
                handleMetadata(controller.metadata)
            }
            handler.postDelayed(this, POSITION_POLL_MS)
        }
    }

    private val controllerCallback = object : MediaController.Callback() {
        override fun onPlaybackStateChanged(state: PlaybackState?) {
            super.onPlaybackStateChanged(state)
            applyPlaybackState(state)
        }

        override fun onMetadataChanged(metadata: MediaMetadata?) {
            super.onMetadataChanged(metadata)
            handleMetadata(metadata)
        }

        override fun onSessionDestroyed() {
            super.onSessionDestroyed()
            SharedContext.updateReportedPlaybackState(null)
            youtubeController = null
        }
    }

    // ------------------------------------------------------------------

    private fun applyPlaybackState(state: PlaybackState?) {
        val s = state?.state ?: PlaybackState.STATE_NONE

        // 쇼츠는 STATE_PLAYING 대신 STATE_CONNECTING(8)을 보고하는 경우가 있다
        val playing = s == PlaybackState.STATE_PLAYING || s == PlaybackState.STATE_CONNECTING

        // 쇼츠가 별도 플레이어를 쓰면 이전 세션이 STOPPED로 남는다. 이전 영상의 제목이
        // 붙은 채로 남기도 하므로 제목 유무와 상관없이 미보고로 본다.
        // 실제 일시정지는 화면의 재생 버튼으로 따로 확인한다.
        val staleStoppedShorts = SharedContext.currentVideoMode == "shorts" &&
            s == PlaybackState.STATE_STOPPED
        SharedContext.updateReportedPlaybackState(if (staleStoppedShorts) null else state?.state)
        if (state != null) SharedContext.updatePlaybackPosition(state.position)

        if (playing) {
            // 재생이 시작되면 현재 메타데이터를 즉시 확인 (전환 감지 누락 방지)
            handleMetadata(youtubeController?.metadata)
        }

        if (CaptureConfig.VERBOSE && lastLoggedPlaybackState != s) {
            lastLoggedPlaybackState = s
            Log.d(CaptureConfig.TAG, "재생 상태: $s (playing=$playing)")
        }
    }

    /** 메타데이터에서 영상 식별자를 만들고, 바뀌었으면 세션 전환 신호를 보낸다 **/
    private fun handleMetadata(metadata: MediaMetadata?) {
        if (metadata == null) return

        val title = metadata.getString(MediaMetadata.METADATA_KEY_TITLE)
            ?: metadata.getString(MediaMetadata.METADATA_KEY_DISPLAY_TITLE)
        val channel = metadata.getString(MediaMetadata.METADATA_KEY_ARTIST)
            ?: metadata.getString(MediaMetadata.METADATA_KEY_ALBUM_ARTIST)
        val duration = metadata.getLong(MediaMetadata.METADATA_KEY_DURATION)

        val changed = videoIdentityTracker.observe(
            metadata.getString(MediaMetadata.METADATA_KEY_MEDIA_ID), title, channel
        ) ?: return
        if (!changed) {
            SharedContext.updateVideoMetadata(title, channel, duration)
            return
        }
        SharedContext.markVideoChanged(title, channel, duration)
        Log.d(
            CaptureConfig.TAG,
            "영상 전환 감지: title=$title / channel=$channel / duration=${duration}ms"
        )
    }

    // ------------------------------------------------------------------

    override fun onCreate() {
        super.onCreate()
        sessionManager = getSystemService(Context.MEDIA_SESSION_SERVICE) as MediaSessionManager
        val component = ComponentName(this, YouTubePlaybackTracker::class.java)
        try {
            sessionManager?.addOnActiveSessionsChangedListener(sessionListener, component)
            attachYouTubeController(sessionManager?.getActiveSessions(component))
        } catch (t: Throwable) {
            Log.e(CaptureConfig.TAG, "MediaSession 접근 실패(알림 접근 권한 확인): ${t.message}")
        }
        handler.post(positionPoller)
    }

    private val sessionListener =
        MediaSessionManager.OnActiveSessionsChangedListener { controllers ->
            attachYouTubeController(controllers)
        }

    private fun attachYouTubeController(controllers: List<MediaController>?) {
        val youtube = controllers?.firstOrNull { it.packageName == YOUTUBE_PKG }

        if (youtube == null) {
            youtubeController?.let {
                try { it.unregisterCallback(controllerCallback) } catch (_: Throwable) { }
            }
            youtubeController = null
            SharedContext.updateReportedPlaybackState(null)
            return
        }

        if (youtubeController?.sessionToken == youtube.sessionToken) {
            applyPlaybackState(youtube.playbackState)
            return
        }

        youtubeController?.let {
            try { it.unregisterCallback(controllerCallback) } catch (_: Throwable) { }
        }
        youtubeController = youtube
        youtube.registerCallback(controllerCallback)

        applyPlaybackState(youtube.playbackState)
        handleMetadata(youtube.metadata)
        Log.d(CaptureConfig.TAG, "유튜브 MediaSession 연결됨")
    }

    override fun onDestroy() {
        handler.removeCallbacks(positionPoller)
        youtubeController?.let {
            try { it.unregisterCallback(controllerCallback) } catch (_: Throwable) { }
        }
        try {
            sessionManager?.removeOnActiveSessionsChangedListener(sessionListener)
        } catch (_: Throwable) { }
        SharedContext.updateReportedPlaybackState(null)
        super.onDestroy()
    }
}
