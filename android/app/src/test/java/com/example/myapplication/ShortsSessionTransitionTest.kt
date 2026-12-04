package com.example.myapplication

import com.example.myapplication.capture.CaptureConfig
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class ShortsSessionTransitionTest {
    private val start = 10_000L
    private val settle = CaptureConfig.SCROLL_SETTLE_MS
    private var firstEpoch = 0L

    @Before
    fun setUp() {
        SharedContext.reset()
        SharedContext.currentVideoMode = "shorts"
        SharedContext.isYouTubePlaying = true
        SharedContext.markVideoChanged("첫 쇼츠", "첫 채널", 30_000L)
        SharedContext.updatePlaybackPosition(12_000L)
        firstEpoch = SharedContext.videoEpoch.get()
    }

    @After
    fun tearDown() {
        SharedContext.reset()
    }

    @Test
    fun swipeWithoutMetadataSeparatesBeforeCaptureCanResume() {
        SharedContext.beginShortsTransition(start)
        assertEquals(CaptureGate.SCROLLING, SharedContext.captureAllowed(start + settle + 1))
        assertTrue(SharedContext.finishShortsTransition(start + settle))
        assertEquals(firstEpoch + 1, SharedContext.videoEpoch.get())
        assertEquals(CaptureGate.NO_BOUNDS, SharedContext.captureAllowed(start + settle))
        assertEquals(start + settle, SharedContext.playbackStartedAt)
        assertNull(SharedContext.videoTitle)
        assertNull(SharedContext.videoChannel)
        assertEquals(-1L, SharedContext.durationMs)
        assertEquals(-1L, SharedContext.playbackPositionMs)
        assertFalse(SharedContext.finishShortsTransition(start + settle + 1000))
        assertEquals(firstEpoch + 1, SharedContext.videoEpoch.get())
    }

    @Test
    fun continuedMovementDelaysCommitAndProducesOnlyOneBoundary() {
        SharedContext.beginShortsTransition(start)
        SharedContext.beginShortsTransition(start + 200)
        assertFalse(SharedContext.finishShortsTransition(start + settle))
        assertEquals(firstEpoch, SharedContext.videoEpoch.get())
        assertTrue(SharedContext.finishShortsTransition(start + 200 + settle))
        assertEquals(firstEpoch + 1, SharedContext.videoEpoch.get())
    }

    @Test
    fun metadataDuringSwipeAndItsFollowupDoNotSplitAgain() {
        SharedContext.beginShortsTransition(start)
        SharedContext.markVideoChanged("둘째 쇼츠", null, 20_000L)
        SharedContext.markVideoChanged("둘째 쇼츠", "둘째 채널", 20_000L)
        assertEquals(firstEpoch + 1, SharedContext.videoEpoch.get())
        assertEquals(CaptureGate.SCROLLING, SharedContext.captureAllowed(start + 100))
        assertTrue(SharedContext.finishShortsTransition(start + settle))
        assertEquals(firstEpoch + 1, SharedContext.videoEpoch.get())
        assertEquals("둘째 쇼츠", SharedContext.videoTitle)
    }

    @Test
    fun delayedMetadataUpdatesNewVideoWithoutAnotherBoundary() {
        SharedContext.beginShortsTransition(start)
        SharedContext.finishShortsTransition(start + settle)
        SharedContext.updatePlaybackPosition(13_000L)
        assertEquals(-1L, SharedContext.playbackPositionMs)
        SharedContext.markVideoChanged("둘째 쇼츠", "둘째 채널", 20_000L)
        SharedContext.updatePlaybackPosition(500L)
        assertEquals(firstEpoch + 1, SharedContext.videoEpoch.get())
        assertEquals("둘째 쇼츠", SharedContext.videoTitle)
        assertEquals(20_000L, SharedContext.durationMs)
        assertEquals(500L, SharedContext.playbackPositionMs)
    }

    @Test
    fun consecutiveShortsSeparateEvenIfMetadataNeverChanges() {
        repeat(3) { index ->
            val now = start + index * 1000L
            SharedContext.beginShortsTransition(now)
            assertTrue(SharedContext.finishShortsTransition(now + settle))
            assertEquals(firstEpoch + index + 1, SharedContext.videoEpoch.get())
        }
    }

    @Test
    fun progressNoiseAfterRealPagerSwipeDoesNotKeepOldSessionOrBlockForever() {
        val detector = ShortsScrollDetector()
        fun scroll(source: String, y: Int, delta: Int, now: Long) {
            if (detector.onScroll("shorts", SharedContext.videoEpoch.get(), 1,
                    "com.google.android.youtube:id/$source", true, y, 0, delta)) {
                SharedContext.beginShortsTransition(now)
            }
        }
        scroll("reel_recycler", 0, -1, start)
        scroll("reel_recycler", 500, 500, start)
        repeat(10) { index ->
            scroll("reel_time_bar", index, 1, start + index * 100)
            scroll("reel_recycler", 500, 0, start + index * 100)
        }
        assertTrue(SharedContext.finishShortsTransition(start + settle))
        assertEquals(firstEpoch + 1, SharedContext.videoEpoch.get())
        assertFalse(SharedContext.isScrolling)
    }

    @Test
    fun regularVideoStillUsesMetadataAndIgnoresShortsTransitionRequests() {
        SharedContext.currentVideoMode = "regular"
        val regularEpoch = SharedContext.videoEpoch.get()
        SharedContext.beginShortsTransition(start)
        assertFalse(SharedContext.finishShortsTransition(start + settle))
        assertEquals(regularEpoch, SharedContext.videoEpoch.get())
        SharedContext.markVideoChanged("일반 영상", "채널")
        assertEquals(regularEpoch + 1, SharedContext.videoEpoch.get())
    }
}
