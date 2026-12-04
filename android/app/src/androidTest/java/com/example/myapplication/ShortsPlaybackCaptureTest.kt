package com.example.myapplication

import android.graphics.Rect
import android.media.session.PlaybackState
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.example.myapplication.capture.CaptureConfig
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class ShortsPlaybackCaptureTest {
    @Before
    fun setUp() {
        SharedContext.reset()
        SharedContext.currentVideoMode = "shorts"
        SharedContext.updateBounds(Rect(0, 63, 1080, 2022))
        SharedContext.updateReportedPlaybackState(PlaybackState.STATE_NONE)
    }

    @After
    fun tearDown() {
        SharedContext.reset()
    }

    private fun settledAt(): Long = maxOf(
        SharedContext.playbackStartedAt + CaptureConfig.PLAYBACK_WARMUP_MS,
        SharedContext.lastBoundsChangeAt + CaptureConfig.BOUNDS_SETTLE_MS
    )

    @Test
    fun reportedNoneAllowsVisibleShortsAndNewSessionAfterSwipe() {
        assertFalse(SharedContext.isYouTubePlaying)
        assertEquals(PlaybackCaptureSource.SHORTS_VISIBLE, SharedContext.playbackCaptureSource())
        val readyAt = settledAt()
        repeat(20) { SharedContext.updateReportedPlaybackState(PlaybackState.STATE_NONE) }
        assertEquals(CaptureGate.OK, SharedContext.captureAllowed(readyAt))

        val previousEpoch = SharedContext.videoEpoch.get()
        SharedContext.beginShortsTransition(readyAt)
        assertEquals(CaptureGate.SCROLLING, SharedContext.captureAllowed(readyAt))
        val finishedAt = readyAt + CaptureConfig.SCROLL_SETTLE_MS
        SharedContext.finishShortsTransition(finishedAt)
        assertEquals(previousEpoch + 1, SharedContext.videoEpoch.get())
        assertEquals(CaptureGate.WARMUP, SharedContext.captureAllowed(finishedAt))
        assertEquals(CaptureGate.OK, SharedContext.captureAllowed(settledAt()))
    }

    @Test
    fun explicitPauseStopAndBufferingStillBlockCapture() {
        for (state in listOf(PlaybackState.STATE_PAUSED, PlaybackState.STATE_STOPPED,
                PlaybackState.STATE_BUFFERING, PlaybackState.STATE_ERROR)) {
            SharedContext.updateReportedPlaybackState(state)
            assertEquals(CaptureGate.NOT_PLAYING, SharedContext.captureAllowed(settledAt()))
        }
        SharedContext.updateReportedPlaybackState(PlaybackState.STATE_PLAYING)
        assertEquals(PlaybackCaptureSource.MEDIA_SESSION, SharedContext.playbackCaptureSource())
        assertEquals(CaptureGate.OK, SharedContext.captureAllowed(settledAt()))
    }

    @Test
    fun uiPauseSurvivesUnreportedPollsUntilResumeAction() {
        SharedContext.updateUiPlaybackState(PlaybackUiState.pausedFromAction("재생"))
        repeat(20) { SharedContext.updateReportedPlaybackState(PlaybackState.STATE_NONE) }
        SharedContext.updateUiPlaybackState(null)
        assertEquals(CaptureGate.NOT_PLAYING, SharedContext.captureAllowed(settledAt()))
        SharedContext.updateUiPlaybackState(PlaybackUiState.pausedFromAction("일시 중지"))
        assertEquals(CaptureGate.OK, SharedContext.captureAllowed(settledAt()))
    }

    @Test
    fun unknownStateDoesNotEnableHomeRegularVideoOrMissingPlayer() {
        SharedContext.updateBounds(null)
        assertEquals(CaptureGate.NOT_PLAYING, SharedContext.captureAllowed(settledAt()))
        SharedContext.updateBounds(Rect(0, 63, 1080, 2022))
        SharedContext.currentVideoMode = "regular"
        assertEquals(CaptureGate.NOT_PLAYING, SharedContext.captureAllowed(settledAt()))
        SharedContext.currentVideoMode = null
        assertEquals(CaptureGate.NOT_PLAYING, SharedContext.captureAllowed(settledAt()))
    }

    @Test
    fun fallbackStillHonorsAdsAndPlayerControls() {
        SharedContext.isAdPlaying = true
        assertEquals(CaptureGate.AD, SharedContext.captureAllowed(settledAt()))
        SharedContext.isAdPlaying = false
        SharedContext.isControlsVisible = true
        assertEquals(CaptureGate.CONTROLS_VISIBLE, SharedContext.captureAllowed(settledAt()))
        SharedContext.isControlsVisible = false
        assertEquals(CaptureGate.OK, SharedContext.captureAllowed(settledAt()))
    }
}
