package com.example.myapplication.detect

/**
    실시간 모드에서 화면에 띄울 판정을 정한다.

    RL이 한 구간(보통 5~7장, 1~2초)을 판정하면 정책을 초기화해 바로 다음 구간을 새로 판정한다.
      - 새 구간을 보는 동안에는 직전 판정을 그대로 띄운다 ("분석 중"으로 깜빡이지 않게)
      - 판정이 바뀔 때는 같은 새 판정이 confirm 번 연속 나와야 바꾼다 (한 번 튀는 판정 무시)
      - 얼굴이 한동안 안 보이면(NO_FACE) 이전 판정을 지우고 '얼굴 없음'을 띄운다

    안드로이드 의존성이 없어 JVM에서 바로 테스트할 수 있다.
**/
class RlContinuousDisplay(private val confirm: Int = DetectorConfig.RL_CHANGE_CONFIRM) {

    var shown: Verdict? = null
        private set
    var episodes = 0
        private set
    /** 방금 한 구간 판정이 끝났으면 그 판정 (로그용). 아니면 null **/
    var lastEpisode: Verdict? = null
        private set

    private var pending: VerdictState? = null
    private var pendingCount = 0

    fun reset() {
        shown = null; pending = null; pendingCount = 0; episodes = 0; lastEpisode = null
    }

    /** rl.addFrame 결과(raw)를 받아 화면에 띄울 판정을 돌려준다. 구간이 끝났으면 rl을 초기화한다. **/
    fun update(rl: RlVerdictPolicy, raw: Verdict): Verdict {
        lastEpisode = null
        if (rl.isDecided) {
            rl.reset()
            episodes++
            lastEpisode = raw
            val cur = shown
            if (cur == null || cur.state == raw.state) {
                shown = raw
                pending = null; pendingCount = 0
            } else {
                if (pending == raw.state) pendingCount++ else { pending = raw.state; pendingCount = 1 }
                if (pendingCount >= confirm) {
                    shown = raw
                    pending = null; pendingCount = 0
                }
            }
            return shown ?: raw
        }
        if (raw.state == VerdictState.NO_FACE) {
            shown = null; pending = null; pendingCount = 0
            return raw
        }
        return shown ?: raw
    }
}
