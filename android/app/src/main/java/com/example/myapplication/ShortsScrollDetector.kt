package com.example.myapplication

/**
    쇼츠 페이지 목록의 이동만 감지한다.
    진행바, 댓글 목록, 위치가 그대로인 반복 이벤트는 스와이프로 보지 않는다.
**/
internal class ShortsScrollDetector {
    private var lastEpoch: Long? = null
    private var lastWindowId: Int? = null
    private var lastScrollY: Int? = null
    private var lastFromIndex: Int? = null

    fun reset() {
        lastEpoch = null
        lastWindowId = null
        lastScrollY = null
        lastFromIndex = null
    }

    fun onScroll(
        mode: String?,
        videoEpoch: Long,
        windowId: Int,
        sourceId: String?,
        sourceVisible: Boolean,
        scrollY: Int,
        fromIndex: Int,
        deltaY: Int?
    ): Boolean {
        if (mode != "shorts") {
            reset()
            return false
        }
        if (lastEpoch != videoEpoch || lastWindowId != windowId) {
            reset()
            lastEpoch = videoEpoch
            lastWindowId = windowId
        }
        // 부모가 쇼츠 목록이라는 이유로 진행바나 댓글의 이벤트를 받아들이지 않는다.
        if (!sourceVisible || sourceId != "com.google.android.youtube:id/reel_recycler") {
            return false
        }

        val position = scrollY.takeIf { it >= 0 }
        val index = fromIndex.takeIf { it >= 0 }
        val positionChanged = position != null && lastScrollY != null && position != lastScrollY
        val pageChanged = index != null && lastFromIndex != null && index != lastFromIndex
        // Android의 미제공 이동량은 -1이다. 음수 이동은 -2 이하 또는 좌표 변화로 확인한다.
        val movedByDelta = deltaY != null && deltaY != -1 && deltaY != 0
        lastScrollY = position
        lastFromIndex = index
        return movedByDelta || positionChanged || pageChanged
    }
}
