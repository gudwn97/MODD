package com.example.myapplication

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ShortsIdentityTrackerTest {
    @Test
    fun unreadableIdentityStopsBlockingCaptureAfterTimeout() {
        SharedContext.reset()
        try {
            SharedContext.currentVideoMode = "shorts"
            SharedContext.isYouTubePlaying = true
            SharedContext.observeShortsIdentity(first, 1000)
            val epoch = SharedContext.videoEpoch.get()
            SharedContext.observeShortsIdentity(null, 2000)
            SharedContext.observeShortsIdentity(null, 2500)
            val max = com.example.myapplication.capture.CaptureConfig.IDENTITY_PENDING_MAX_MS
            assertEquals(CaptureGate.SCROLLING, SharedContext.captureAllowed(2000 + max - 1))
            assertEquals(CaptureGate.NO_BOUNDS, SharedContext.captureAllowed(2000 + max))
            assertEquals(epoch, SharedContext.videoEpoch.get())
        } finally {
            SharedContext.reset()
        }
    }

    private val first = ShortsIdentity("첫 번째 제목", "@channel")
    private val second = ShortsIdentity("다음 제목", "@other")

    @Test
    fun stableTitleChangeWithoutScrollCoordinatesStartsANewEpoch() {
        val tracker = ShortsIdentityTracker()
        assertFalse(tracker.observe(first, 4, 1000).newEpoch)
        assertTrue(tracker.observe(second, 4, 1100).pending)
        assertTrue(tracker.observe(second, 4, 1300).pending)
        val changed = tracker.observe(second, 4, 1400)
        assertTrue(changed.newEpoch)
        assertEquals(second, changed.identity)
        tracker.acknowledgeEpoch(5)
        assertFalse(tracker.observe(second, 5, 2000).newEpoch)
    }

    @Test
    fun transientTitleAndMissingTreeDoNotSplit() {
        val tracker = ShortsIdentityTracker()
        tracker.observe(first, 4, 1000)
        tracker.observe(second, 4, 1100)
        assertFalse(tracker.observe(first, 4, 1500).pending)
        tracker.observe(second, 4, 1600)
        assertTrue(tracker.observe(null, 4, 1800).pending)
        assertTrue(tracker.observe(second, 4, 2100).pending)
    }

    @Test
    fun existingPagerBoundaryIsNotDuplicatedByDelayedTitle() {
        val tracker = ShortsIdentityTracker()
        tracker.observe(first, 4, 1000)
        tracker.observe(first, 5, 1200)
        tracker.observe(second, 5, 1300)
        assertFalse(tracker.observe(second, 5, 1700).newEpoch)
        tracker.observe(first, 5, 1800)
        assertTrue(tracker.observe(first, 5, 2200).newEpoch)
    }

    @Test
    fun titleChangeWithinSameChannelStillSeparates() {
        val tracker = ShortsIdentityTracker()
        tracker.observe(first, 4, 1000)
        val next = first.copy(title = "새 제목")
        tracker.observe(next, 4, 1100)
        assertTrue(tracker.observe(next, 4, 1500).newEpoch)
    }

    @Test
    fun identityChangeAdvancesSharedSessionAndClearsPreviousVideoMetadata() {
        SharedContext.reset()
        try {
            SharedContext.currentVideoMode = "shorts"
            SharedContext.isYouTubePlaying = true
            SharedContext.observeShortsIdentity(first, 1000)
            val epoch = SharedContext.videoEpoch.get()
            SharedContext.observeShortsIdentity(second, 1100)
            assertEquals(CaptureGate.SCROLLING, SharedContext.captureAllowed(1200))
            SharedContext.observeShortsIdentity(second, 1500)
            assertEquals(epoch + 1, SharedContext.videoEpoch.get())
            assertEquals(second.title, SharedContext.videoTitle)
            assertEquals(second.channel, SharedContext.videoChannel)
            assertEquals(-1L, SharedContext.durationMs)
            assertEquals(CaptureGate.NO_BOUNDS, SharedContext.captureAllowed(1900))
        } finally {
            SharedContext.reset()
        }
    }

    @Test
    fun rapidSkippedPagesAndMissingTitlesNeverResumeThePreviousSession() {
        SharedContext.reset()
        try {
            SharedContext.currentVideoMode = "shorts"
            SharedContext.isYouTubePlaying = true
            SharedContext.observeShortsIdentity(first, 1000)
            val epoch = SharedContext.videoEpoch.get()
            SharedContext.observeShortsIdentity(second, 1200)
            SharedContext.observeShortsIdentity(null, 1300)
            assertEquals(CaptureGate.SCROLLING, SharedContext.captureAllowed(1500))
            val third = ShortsIdentity("짧음", "@third")
            SharedContext.observeShortsIdentity(third, 1600)
            SharedContext.observeShortsIdentity(third, 1950)
            assertEquals(epoch + 1, SharedContext.videoEpoch.get())
            assertEquals(third.title, SharedContext.videoTitle)
            SharedContext.observeShortsIdentity(null, 2100)
            assertEquals(CaptureGate.SCROLLING, SharedContext.captureAllowed(2200))
            SharedContext.observeShortsIdentity(second, 2400)
            SharedContext.observeShortsIdentity(second, 2750)
            assertEquals(epoch + 2, SharedContext.videoEpoch.get())
            SharedContext.observeShortsIdentity(first, 3100)
            SharedContext.observeShortsIdentity(first, 3450)
            assertEquals(epoch + 3, SharedContext.videoEpoch.get())
        } finally {
            SharedContext.reset()
        }
    }

    @Test
    fun temporaryServiceDisconnectPreservesThePreviousIdentity() {
        SharedContext.reset()
        try {
            SharedContext.currentVideoMode = "shorts"
            SharedContext.observeShortsIdentity(first, 1000)
            val epoch = SharedContext.videoEpoch.get()
            SharedContext.observeShortsIdentity(null, 1100)
            SharedContext.currentVideoMode = null
            SharedContext.currentVideoMode = "shorts"
            SharedContext.observeShortsIdentity(second, 1200)
            SharedContext.observeShortsIdentity(second, 1600)
            assertEquals(epoch + 1, SharedContext.videoEpoch.get())
        } finally {
            SharedContext.reset()
        }
    }
}
