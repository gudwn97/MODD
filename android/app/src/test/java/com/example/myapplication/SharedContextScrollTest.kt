package com.example.myapplication

import com.example.myapplication.capture.CaptureConfig
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Before
import org.junit.Test

class SharedContextScrollTest {
    @Before
    fun setUp() {
        SharedContext.reset()
        SharedContext.isYouTubePlaying = true
    }

    @After
    fun tearDown() {
        SharedContext.reset()
    }

    @Test
    fun regularScrollEventsDoNotRecordScrolling() {
        SharedContext.currentVideoMode = "regular"
        repeat(20) { SharedContext.markScrolled() }

        assertEquals(0L, SharedContext.lastScrollAt)
        assertFalse(SharedContext.isScrolling)
        assertEquals(CaptureGate.NO_BOUNDS, SharedContext.captureAllowed(System.currentTimeMillis()))
    }

    @Test
    fun regularCaptureIgnoresEvenARecentScrollRecord() {
        SharedContext.currentVideoMode = "regular"
        val now = System.currentTimeMillis()
        SharedContext.lastScrollAt = now

        assertFalse(SharedContext.isScrolling)
        assertEquals(CaptureGate.NO_BOUNDS, SharedContext.captureAllowed(now))
    }

    @Test
    fun shortsSwipeBlocksUntilSettleTimeEvenWithoutFurtherEvents() {
        SharedContext.currentVideoMode = "shorts"
        SharedContext.markScrolled()
        val scrolledAt = SharedContext.lastScrollAt

        assertEquals(CaptureGate.SCROLLING, SharedContext.captureAllowed(scrolledAt))
        assertEquals(CaptureGate.SCROLLING,
            SharedContext.captureAllowed(scrolledAt + CaptureConfig.SCROLL_SETTLE_MS - 1))
        assertEquals(CaptureGate.NO_BOUNDS,
            SharedContext.captureAllowed(scrolledAt + CaptureConfig.SCROLL_SETTLE_MS))
    }

    @Test
    fun switchingToRegularClearsThePreviousShortsSwipe() {
        SharedContext.currentVideoMode = "shorts"
        SharedContext.markScrolled()
        SharedContext.currentVideoMode = "regular"

        assertEquals(0L, SharedContext.lastScrollAt)
        assertEquals(CaptureGate.NO_BOUNDS, SharedContext.captureAllowed(System.currentTimeMillis()))
        SharedContext.currentVideoMode = "shorts"
        assertFalse(SharedContext.isScrolling)
    }

    @Test
    fun leavingPlayerClearsScrollAndIgnoresUnknownModeEvents() {
        SharedContext.currentVideoMode = "shorts"
        SharedContext.markScrolled()
        SharedContext.currentVideoMode = null
        SharedContext.markScrolled()

        assertEquals(0L, SharedContext.lastScrollAt)
        assertFalse(SharedContext.isScrolling)
    }

    @Test
    fun repeatedShortsDetectionPreservesTheSettleWindow() {
        SharedContext.currentVideoMode = "shorts"
        SharedContext.markScrolled()
        val scrolledAt = SharedContext.lastScrollAt
        SharedContext.currentVideoMode = "shorts"

        assertEquals(scrolledAt, SharedContext.lastScrollAt)
        assertEquals(CaptureGate.SCROLLING, SharedContext.captureAllowed(scrolledAt))
    }
}
