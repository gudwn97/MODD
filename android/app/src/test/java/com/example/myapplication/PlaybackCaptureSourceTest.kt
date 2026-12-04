package com.example.myapplication

import android.media.session.PlaybackState
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Before
import org.junit.Test

class PlaybackCaptureSourceTest {
    @Before
    fun setUp() {
        SharedContext.reset()
        SharedContext.currentVideoMode = "shorts"
    }

    @After
    fun tearDown() {
        SharedContext.reset()
    }

    @Test
    fun logReportedNoneUsesVisibleShortsWithoutClaimingConfirmedPlayback() {
        SharedContext.updateReportedPlaybackState(PlaybackState.STATE_NONE)
        assertFalse(SharedContext.isYouTubePlaying)
        assertEquals(PlaybackCaptureSource.SHORTS_VISIBLE, SharedContext.playbackCaptureSource(true))
        assertEquals(PlaybackCaptureSource.BLOCKED, SharedContext.playbackCaptureSource(false))
        SharedContext.updateReportedPlaybackState(null)
        assertEquals(PlaybackCaptureSource.SHORTS_VISIBLE, SharedContext.playbackCaptureSource(true))
    }

    @Test
    fun repeatedNonePollsDoNotRestartWarmup() {
        SharedContext.updateReportedPlaybackState(PlaybackState.STATE_NONE)
        SharedContext.playbackStartedAt = 1000L
        repeat(100) { SharedContext.updateReportedPlaybackState(PlaybackState.STATE_NONE) }
        assertEquals(1000L, SharedContext.playbackStartedAt)
        assertEquals(PlaybackCaptureSource.SHORTS_VISIBLE, SharedContext.playbackCaptureSource(true))
    }

    @Test
    fun explicitBlockedStatesRemainBlockedAndPollingCanRecoverPlayback() {
        for (state in listOf(PlaybackState.STATE_PAUSED, PlaybackState.STATE_STOPPED,
                PlaybackState.STATE_BUFFERING, PlaybackState.STATE_ERROR)) {
            SharedContext.updateReportedPlaybackState(state)
            assertEquals(PlaybackCaptureSource.BLOCKED, SharedContext.playbackCaptureSource(true))
        }
        SharedContext.updateReportedPlaybackState(PlaybackState.STATE_PLAYING)
        assertEquals(PlaybackCaptureSource.MEDIA_SESSION, SharedContext.playbackCaptureSource(true))
    }

    @Test
    fun unknownPollsCannotOverrideUiPauseButResumeCan() {
        SharedContext.updateUiPlaybackState(PlaybackUiState.pausedFromAction("재생"))
        repeat(100) { SharedContext.updateReportedPlaybackState(PlaybackState.STATE_NONE) }
        SharedContext.updateUiPlaybackState(null)
        assertEquals(PlaybackCaptureSource.BLOCKED, SharedContext.playbackCaptureSource(true))
        SharedContext.updateUiPlaybackState(PlaybackUiState.pausedFromAction("일시중지"))
        assertEquals(PlaybackCaptureSource.SHORTS_VISIBLE, SharedContext.playbackCaptureSource(true))
    }

    @Test
    fun unknownStateDoesNotEnableRegularOrUnknownMode() {
        SharedContext.updateReportedPlaybackState(PlaybackState.STATE_NONE)
        SharedContext.currentVideoMode = "regular"
        assertEquals(PlaybackCaptureSource.BLOCKED, SharedContext.playbackCaptureSource(true))
        SharedContext.currentVideoMode = null
        assertEquals(PlaybackCaptureSource.BLOCKED, SharedContext.playbackCaptureSource(true))
    }
}
