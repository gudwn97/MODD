package com.example.myapplication

/** 플레이어 버튼이 제공하는 다음 동작으로 현재 일시정지 여부를 읽는다. **/
internal object PlaybackUiState {
    fun pausedFromAction(label: CharSequence?): Boolean? {
        val action = label?.toString()?.lowercase()?.replace(Regex("\\s+"), "") ?: return null
        return when (action) {
            "play", "playvideo", "resume", "resumevideo", "replay", "replayvideo",
            "재생", "재생하기", "동영상재생", "동영상재생하기", "다시재생", "계속재생" -> true
            "pause", "pausevideo", "일시중지", "일시정지", "동영상일시중지", "동영상일시정지" -> false
            else -> null
        }
    }
}
