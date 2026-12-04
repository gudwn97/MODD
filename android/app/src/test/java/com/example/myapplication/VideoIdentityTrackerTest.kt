package com.example.myapplication

import org.junit.Assert.*
import org.junit.Test

class VideoIdentityTrackerTest {
    @Test
    fun lateChannelAndMediaIdDoNotSplitTheSameVideo() {
        val tracker = VideoIdentityTracker()
        assertEquals(true, tracker.observe(null, "영상", ""))
        assertEquals(false, tracker.observe(null, "영상", "채널"))
        assertEquals(false, tracker.observe("id1", "영상", "채널"))
        assertEquals(false, tracker.observe("id1", "수정 제목", "채널"))
        assertEquals(false, tracker.observe("id1", null, null))
    }

    @Test
    fun differentMediaIdsSeparateEvenWithIdenticalTitles() {
        val tracker = VideoIdentityTracker()
        tracker.observe("id1", "영상", "채널")
        assertEquals(true, tracker.observe("id2", "영상", "채널"))
        assertEquals(false, tracker.observe("id2", "영상", "채널"))
    }

    @Test
    fun absentIdUsesTitleAndIgnoresEmptyMetadata() {
        val tracker = VideoIdentityTracker()
        assertNull(tracker.observe(null, null, "채널"))
        tracker.observe(null, "첫 영상", "채널")
        assertEquals(true, tracker.observe(null, "둘째 영상", "채널"))
        assertEquals(false, tracker.observe(null, "둘째 영상", null))
    }

    @Test
    fun enrichmentPreservesEpochAndUpdatesDuration() {
        SharedContext.reset()
        try {
            SharedContext.currentVideoMode = "regular"
            SharedContext.markVideoChanged("영상", null, 0)
            val epoch = SharedContext.videoEpoch.get()
            SharedContext.updateVideoMetadata("영상", "채널", 5000)
            assertEquals(epoch, SharedContext.videoEpoch.get())
            assertEquals("채널", SharedContext.videoChannel)
            assertEquals(5000L, SharedContext.durationMs)
        } finally {
            SharedContext.reset()
        }
    }
}
