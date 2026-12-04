package com.example.myapplication.capture

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.util.Log

/** 품질 검사를 통과한 프레임을 영상별 디스크 세션에 저장한다. **/
class FramePipeline(private val context: Context) {

    private var session: VideoSession? = null
    private var sessionBounds: Rect? = null

    val currentSession: VideoSession? get() = session

    data class SubmitResult(
        val savedToDisk: Boolean,
        val sessionFrames: Int
    )

    /**
        프레임 한 장을 파이프라인에 밀어 넣는다.

        @param frame 레터박스를 제거한 실제 영상 영역 비트맵. 이 함수는 소유권을 갖지 않는다.
    **/
    fun submit(
        frame: Bitmap,
        videoEpoch: Long,
        positionMs: Long,
        playerBounds: Rect?,
        contentRect: Rect?,
        metrics: FrameQuality.Metrics,
        title: String?,
        channel: String?,
        mode: String?
    ): SubmitResult {
        val s = ensureSession(title, channel, mode, playerBounds, videoEpoch)
            ?: return SubmitResult(false, 0)
        val saved = s.saveFrame(frame, metrics, positionMs, contentRect, playerBounds)
        return SubmitResult(saved, s.savedFrames)
    }

    private fun ensureSession(
        title: String?,
        channel: String?,
        mode: String?,
        playerBounds: Rect?,
        videoEpoch: Long
    ): VideoSession? {
        session?.let {
            check(it.videoEpoch == videoEpoch) { "이전 영상 세션에 새 영상 프레임을 저장할 수 없음" }
            it.updateMetadata(title, channel)
            return it
        }
        return try {
            val s = VideoSession.open(context, title, channel, mode, videoEpoch)
            sessionBounds = playerBounds?.let { Rect(it) }
            session = s
            Log.d(CaptureConfig.TAG, "새 세션: ${s.dir.name}")
            s
        } catch (t: Throwable) {
            Log.e(CaptureConfig.TAG, "세션 생성 실패: ${t.message}")
            null
        }
    }

    /** 디스크 세션에 ready 마커를 남긴다 (PC 감시 스크립트가 즉시 처리할 수 있도록) **/
    fun markSessionReady(screenWidth: Int, screenHeight: Int, contentRect: Rect?, durationMs: Long) {
        session?.markReady(screenWidth, screenHeight, contentRect, sessionBounds, durationMs)
    }

    /** 영상이 끝났거나 바뀌었을 때 최종 메타데이터를 기록하고 세션을 닫는다 **/
    fun closeSession(
        reason: String,
        screenWidth: Int,
        screenHeight: Int,
        contentRect: Rect?,
        durationMs: Long
    ) {
        val s = session
        session = null

        if (s != null) {
            try {
                s.finish(screenWidth, screenHeight, contentRect, sessionBounds, durationMs, reason)
                if (s.discardIfEmpty()) Log.d(CaptureConfig.TAG, "빈 세션 삭제: ${s.dir.name}")
            } catch (t: Throwable) {
                Log.e(CaptureConfig.TAG, "세션 종료 실패: ${t.message}")
            }
        }
        sessionBounds = null
    }
}
