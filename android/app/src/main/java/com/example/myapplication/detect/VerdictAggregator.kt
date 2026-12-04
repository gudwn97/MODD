package com.example.myapplication.detect

/** UNCERTAIN: RL 정책이 화질·점수가 애매해 판정을 보류한 상태 ("판단 어려움") **/
enum class VerdictState { ANALYZING, NO_FACE, REAL, FAKE, UNCERTAIN }

/**
    @param score 영상 점수(raw logit). 얼굴이 없으면 null
    @param faces 점수를 낸 얼굴 프레임 수
    @param frames 분석한 전체 프레임 수
**/
data class Verdict(
    val state: VerdictState,
    val score: Float?,
    val faces: Int,
    val frames: Int
)

/**
    영상 하나의 프레임별 logit을 모아 판정을 낸다.

    inference.py는 영상 전체에서 고르게 12장을 뽑아 상위 5개 logit을 평균한다.
    재생 중에는 프레임이 계속 쌓이므로 12장까지는 같은 규칙을 쓰고, 그 뒤로는
    같은 비율(상위 5/12)을 평균한다. 상위 5개로 고정하면 프레임 수에 따라 평균이
    커져서 임계값의 의미가 달라지고, 12장을 다시 골라 쓰면 프레임이 하나 늘 때마다
    고른 표본이 바뀌어 판정이 뒤집힌다.
**/
class VerdictAggregator {

    private val logits = ArrayList<Float>()
    private var frames = 0

    fun reset() {
        logits.clear()
        frames = 0
    }

    /** 분석한 프레임 한 장을 반영한다. 쓸 만한 얼굴이 없던 프레임은 logit이 null이다. **/
    fun addFrame(logit: Float?): Verdict {
        frames++
        if (logit != null) logits.add(logit)
        return current()
    }

    fun current(): Verdict {
        val score = videoScore(logits)
        val settled = frames >= DetectorConfig.SETTLE_AFTER_FRAMES
        val state = when {
            score != null && (logits.size >= DetectorConfig.MIN_FACES_FOR_VERDICT || settled) ->
                if (score >= DetectorConfig.VIDEO_THRESHOLD) VerdictState.FAKE else VerdictState.REAL
            score == null && settled -> VerdictState.NO_FACE
            else -> VerdictState.ANALYZING
        }
        return Verdict(state, score, logits.size, frames)
    }

    companion object {
        /** 평균에 넣을 상위 logit 개수. 12장까지는 5개(모자라면 전부), 이후에는 5/12 비율 **/
        internal fun topCount(total: Int): Int =
            if (total <= DetectorConfig.NUM_SAMPLED_FRAMES) {
                minOf(DetectorConfig.TOP_K, total)
            } else {
                (total * DetectorConfig.TOP_K + DetectorConfig.NUM_SAMPLED_FRAMES - 1) /
                    DetectorConfig.NUM_SAMPLED_FRAMES
            }

        /** 상위 logit들의 평균 **/
        internal fun videoScore(logits: List<Float>): Float? {
            if (logits.isEmpty()) return null
            return logits.sortedDescending().take(topCount(logits.size)).average().toFloat()
        }
    }
}
