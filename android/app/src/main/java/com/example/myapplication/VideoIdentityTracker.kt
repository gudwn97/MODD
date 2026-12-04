package com.example.myapplication

/** 미디어 ID를 우선 사용하고 늦게 채워지는 채널과 길이는 영상 전환과 구분한다. **/
internal class VideoIdentityTracker {
    private var mediaId: String? = null
    private var title: String? = null
    private var channel: String? = null

    fun observe(id: String?, name: String?, artist: String?): Boolean? {
        val nextId = id?.takeIf { it.isNotBlank() }
        val nextTitle = name?.takeIf { it.isNotBlank() }
        val nextChannel = artist?.takeIf { it.isNotBlank() }
        if (nextId == null && nextTitle == null) return null
        val changed = when {
            mediaId == null && title == null -> true
            mediaId != null && nextId != null -> mediaId != nextId
            title != null && nextTitle != null && title != nextTitle -> true
            channel != null && nextChannel != null && channel != nextChannel -> true
            else -> false
        }
        if (changed) {
            mediaId = nextId
            title = nextTitle
            channel = nextChannel
        } else {
            if (nextId != null) mediaId = nextId
            if (nextTitle != null) title = nextTitle
            if (nextChannel != null) channel = nextChannel
        }
        return changed
    }
}
