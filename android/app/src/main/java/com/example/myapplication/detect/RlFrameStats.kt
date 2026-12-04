package com.example.myapplication.detect

import android.graphics.Bitmap
import kotlin.math.max
import kotlin.math.roundToInt

/** Bitmap → RL 정책 입력용 화질 지표 (계산식은 RlImageStats, 학습 쪽 extract_sequences.py 와 같음) **/
object RlFrameStats {

    /** 얼굴 크롭의 64x64 라플라시안 분산 **/
    fun faceSharpness(face: Bitmap): Double {
        val px = pixels(face)
        return RlImageStats.faceSharpness(px, face.width, face.height)
    }

    /**
        프레임 선명도. 전체 해상도 픽셀을 매번 읽지 않도록 긴 변을 RL_FRAME_STATS_MAX_EDGE 로 먼저 줄인다.
        (128 격자로 면적 평균하므로 결과 차이는 작다)
    **/
    fun frameSharpness(frame: Bitmap): Double {
        val edge = max(frame.width, frame.height)
        val limit = DetectorConfig.RL_FRAME_STATS_MAX_EDGE
        val small = if (edge > limit) {
            val s = limit.toFloat() / edge
            Bitmap.createScaledBitmap(frame, (frame.width * s).roundToInt(), (frame.height * s).roundToInt(), true)
        } else frame
        return try {
            RlImageStats.frameSharpness(pixels(small), small.width, small.height)
        } finally {
            if (small !== frame) small.recycle()
        }
    }

    private fun pixels(b: Bitmap): IntArray {
        val px = IntArray(b.width * b.height)
        b.getPixels(px, 0, b.width, 0, 0, b.width, b.height)
        return px
    }
}
