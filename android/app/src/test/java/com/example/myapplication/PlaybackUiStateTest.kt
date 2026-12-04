package com.example.myapplication

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class PlaybackUiStateTest {
    @Test
    fun playAndReplayActionsMeanPlaybackIsPaused() {
        for (label in listOf("Play", "Play video", "Replay", "재생", "동영상 재생", "다시 재생")) {
            assertEquals(label, true, PlaybackUiState.pausedFromAction(label))
        }
    }

    @Test
    fun pauseActionMeansPlaybackCanBePaused() {
        for (label in listOf("Pause", "Pause video", "일시중지", "일시 중지", "동영상 일시정지")) {
            assertEquals(label, false, PlaybackUiState.pausedFromAction(label))
        }
    }

    @Test
    fun titlesAndUnrecognizedLabelsAreNotPlaybackActions() {
        for (label in listOf(null, "", "재생목록", "자동 재생", "Play music every day", "Shorts")) {
            assertNull(PlaybackUiState.pausedFromAction(label))
        }
    }
}
