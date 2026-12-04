package com.example.myapplication

import com.example.myapplication.capture.CaptureConfig
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class ShortsScrollDetectorTest {
    private val detector = ShortsScrollDetector()
    private val pager = "com.google.android.youtube:id/reel_recycler"

    @Before
    fun setUp() {
        SharedContext.reset()
        SharedContext.currentVideoMode = "shorts"
        SharedContext.isYouTubePlaying = true
    }

    @After
    fun tearDown() {
        SharedContext.reset()
    }

    private fun scroll(
        sourceId: String? = pager,
        y: Int = 0,
        index: Int = 0,
        delta: Int? = -1,
        epoch: Long = 1L,
        window: Int = 1,
        visible: Boolean = true,
        mode: String? = "shorts"
    ): Boolean = detector.onScroll(mode, epoch, window, sourceId, visible, y, index, delta)

    @Test
    fun continuousPlaybackEventsNeverStartTheScrollGate() {
        repeat(100) { i ->
            val sources = listOf("reel_time_bar", "reel_progress_bar", "comments_recycler")
            for (source in sources) {
                val moved = scroll("com.google.android.youtube:id/$source", y = i, index = i, delta = 10)
                assertFalse(moved)
                if (moved) SharedContext.markScrolled()
            }
            assertFalse(scroll())
        }
        assertEquals(0L, SharedContext.lastScrollAt)
        assertEquals(CaptureGate.NO_BOUNDS, SharedContext.captureAllowed(System.currentTimeMillis()))
    }

    @Test
    fun realSwipeSettlesDespiteContinuingProgressAndStationaryPagerEvents() {
        assertFalse(scroll())
        assertTrue(scroll(y = 120, delta = 120))
        SharedContext.markScrolled()
        val movedAt = SharedContext.lastScrollAt
        assertEquals(CaptureGate.SCROLLING, SharedContext.captureAllowed(movedAt))

        repeat(100) { i ->
            val progress = scroll("com.google.android.youtube:id/reel_time_bar", y = i, delta = 1)
            val stationary = scroll(y = 120, delta = 0)
            assertFalse(progress)
            assertFalse(stationary)
            if (progress || stationary) SharedContext.markScrolled()
        }
        assertEquals(movedAt, SharedContext.lastScrollAt)
        assertEquals(CaptureGate.NO_BOUNDS,
            SharedContext.captureAllowed(movedAt + CaptureConfig.SCROLL_SETTLE_MS))
    }

    @Test
    fun firstEventCanDetectMovementInEitherDirection() {
        assertTrue(scroll(delta = 240))
        detector.reset()
        assertTrue(scroll(delta = -240))
    }

    @Test
    fun missingDeltaUsesPositionOrPageChanges() {
        assertFalse(scroll(y = 500, index = 3, delta = null))
        assertTrue(scroll(y = 700, index = 3, delta = null))
        assertTrue(scroll(y = 700, index = 4, delta = -1))
        assertFalse(scroll(y = 700, index = 4, delta = -1))
    }

    @Test
    fun undefinedValuesAndMissingOrHiddenSourcesAreNotMovement() {
        repeat(20) {
            assertFalse(scroll(y = -1, index = -1))
            assertFalse(scroll(sourceId = null, delta = 100))
            assertFalse(scroll(visible = false, delta = 100))
        }
    }

    @Test
    fun unrelatedEventsDoNotChangePagerBaseline() {
        assertFalse(scroll(y = 500, index = 3))
        assertFalse(scroll("com.google.android.youtube:id/comments_recycler", y = 900, index = 8))
        assertFalse(scroll(y = 500, index = 3))
        assertTrue(scroll(y = 499, index = 3, delta = -1))
    }

    @Test
    fun newVideoWindowOrModeDoesNotCompareAgainstOldPosition() {
        assertFalse(scroll(y = 500, index = 3))
        assertFalse(scroll(y = 0, index = 0, epoch = 2))
        assertFalse(scroll(y = 500, index = 3, epoch = 2, window = 2))
        assertFalse(scroll(delta = 200, mode = "regular"))
        assertFalse(scroll(y = 0, index = 0, epoch = 2, window = 2))
        assertFalse(scroll(delta = 200, mode = null))
    }
}
