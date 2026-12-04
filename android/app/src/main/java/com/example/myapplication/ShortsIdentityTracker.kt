package com.example.myapplication

internal data class ShortsIdentity(val title: String, val channel: String)

/** 같은 화면의 숫자나 진행 시간 대신 안정된 제목과 채널 변경을 추적한다. **/
internal class ShortsIdentityTracker {
    data class Result(val pending: Boolean, val identity: ShortsIdentity? = null, val newEpoch: Boolean = false)
    private var current: ShortsIdentity? = null
    private var currentEpoch = -1L
    private var candidate: ShortsIdentity? = null
    private var candidateSince = 0L

    fun observe(identity: ShortsIdentity?, epoch: Long, now: Long): Result {
        if (identity == null) {
            candidate = null
            // 빠른 이동 중 식별 불가 상태에서는 이전 영상에 프레임을 추가하지 않는다.
            return Result(true)
        }
        if (current == null) {
            current = identity
            currentEpoch = epoch
            return Result(false, identity)
        }
        if (identity == current) {
            candidate = null
            return Result(false)
        }
        if (candidate != identity) {
            candidate = identity
            candidateSince = now
            return Result(true)
        }
        if (now - candidateSince < 300L) return Result(true)
        val needsEpoch = epoch == currentEpoch
        current = identity
        currentEpoch = epoch
        candidate = null
        return Result(false, identity, needsEpoch)
    }

    fun acknowledgeEpoch(epoch: Long) { currentEpoch = epoch }

    fun reset() {
        current = null
        currentEpoch = -1L
        candidate = null
    }
}
