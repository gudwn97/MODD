package com.example.myapplication

import com.example.myapplication.detect.DeepfakeClassifier
import com.example.myapplication.detect.DetectorConfig
import com.example.myapplication.detect.FaceGeometry
import com.example.myapplication.detect.PilResize
import com.example.myapplication.detect.VerdictAggregator
import com.example.myapplication.detect.VerdictState
import java.nio.FloatBuffer
import org.junit.Assert.*
import org.junit.Test

class VerdictAggregatorTest {
    @Test
    fun topCountFollowsReferenceUpToTwelveFramesThenKeepsTheSameRatio() {
        assertEquals(1, VerdictAggregator.topCount(1))
        assertEquals(4, VerdictAggregator.topCount(4))
        assertEquals(5, VerdictAggregator.topCount(5))
        assertEquals(5, VerdictAggregator.topCount(12))
        assertEquals(6, VerdictAggregator.topCount(13))
        assertEquals(10, VerdictAggregator.topCount(24))
        assertEquals(38, VerdictAggregator.topCount(90))
    }

    @Test
    fun scoreIsMeanOfTopFiveRawLogits() {
        assertNull(VerdictAggregator.videoScore(emptyList()))
        assertEquals(1.5f, VerdictAggregator.videoScore(listOf(1f, 2f))!!, 1e-6f)
        val logits = listOf(-3f, 0.2f, 5f, 1f, -1f, 2f, 3f, 4f)
        assertEquals(3f, VerdictAggregator.videoScore(logits)!!, 1e-6f)
    }

    @Test
    fun verdictWaitsForEnoughFacesThenUsesRawLogitThreshold() {
        val aggregator = VerdictAggregator()
        repeat(DetectorConfig.MIN_FACES_FOR_VERDICT - 1) {
            assertEquals(VerdictState.ANALYZING, aggregator.addFrame(2f).state)
        }
        assertEquals(VerdictState.FAKE, aggregator.addFrame(2f).state)

        aggregator.reset()
        // sigmoid를 거치면 0.5를 넘지만 raw logit 임계값에는 못 미치는 점수
        repeat(DetectorConfig.MIN_FACES_FOR_VERDICT) { aggregator.addFrame(0.4f) }
        val verdict = aggregator.current()
        assertEquals(VerdictState.REAL, verdict.state)
        assertEquals(DetectorConfig.MIN_FACES_FOR_VERDICT, verdict.faces)
    }

    @Test
    fun framesWithoutFacesSettleToNoFaceOrAvailableLogits() {
        val aggregator = VerdictAggregator()
        repeat(DetectorConfig.SETTLE_AFTER_FRAMES - 1) {
            assertEquals(VerdictState.ANALYZING, aggregator.addFrame(null).state)
        }
        assertEquals(VerdictState.NO_FACE, aggregator.addFrame(null).state)
        // 뒤늦게 얼굴이 나오면 모인 만큼으로 판정한다
        val verdict = aggregator.addFrame(3f)
        assertEquals(VerdictState.FAKE, verdict.state)
        assertEquals(1, verdict.faces)
    }

    @Test
    fun longVideoKeepsScoreComparableToTwelveFrameReference() {
        val twelve = listOf(2f, 1.5f, 1f, 0.5f, 0f, -0.2f, -0.4f, -0.6f, -0.8f, -1f, -1.2f, -1.4f)
        val reference = VerdictAggregator.videoScore(twelve)!!
        assertEquals(1f, reference, 1e-6f)
        // 같은 분포가 길게 이어져도 점수가 커지지 않는다
        val long = List(7) { twelve }.flatten()
        assertEquals(reference, VerdictAggregator.videoScore(long)!!, 1e-6f)
    }

    @Test
    fun oneMoreFrameDoesNotFlipASettledVerdict() {
        val aggregator = VerdictAggregator()
        // 기기 로그에서 가져온 한 영상의 프레임별 logit. 예전 방식은 판정이 뒤집혔다.
        val logits = listOf(
            -0.82f, -0.54f, -0.66f, -0.88f, -0.42f, -1.79f, -1.80f, -0.36f, 0.30f, 0.10f,
            -0.89f, -0.50f, -0.50f, -0.70f, -0.93f, 1.14f, -0.11f, 0.39f, 0.52f, 0.10f,
            0.62f, -0.18f, -0.39f, -0.69f, -0.10f, -0.02f, -1.14f, -0.57f, 0.13f, -0.01f
        )
        val states = logits.map { aggregator.addFrame(it).state }
        assertTrue(states.drop(DetectorConfig.MIN_FACES_FOR_VERDICT).all { it == VerdictState.REAL })
    }

    @Test
    fun innerCropTrimsFifteenPercentAndClampsToFrame() {
        assertArrayEquals(
            intArrayOf(115, 230, 185, 370),
            FaceGeometry.innerCrop(100f, 200f, 200f, 400f, 1080, 1920)
        )
        assertArrayEquals(
            intArrayOf(0, 0, 70, 70),
            FaceGeometry.innerCrop(-30f, -30f, 100f, 100f, 70, 70)
        )
        assertNull(FaceGeometry.innerCrop(0f, 0f, 40f, 40f, 1080, 1920))
        assertNull(FaceGeometry.innerCrop(2000f, 0f, 2100f, 100f, 1080, 1920))
    }

    @Test
    fun resizeMatchesPillowBilinearBitForBit() {
        // 같은 패턴을 PIL의 Image.resize(BILINEAR)로 바꾼 결과의 해시 (R, G, B 순서로 31진 누적)
        val expected = mapOf(
            listOf(37, 53, 16, 16) to 1062921623,
            listOf(5, 7, 16, 16) to 1358984160,
            listOf(300, 410, 224, 224) to 1423694831,
            listOf(90, 70, 224, 224) to 767828198,
            listOf(224, 224, 224, 224) to 113814016
        )
        for ((shape, hash) in expected) {
            val (w, h, dw, dh) = shape
            val source = IntArray(w * h) { i ->
                val x = i % w
                val y = i / w
                (0xFF shl 24) or ((x * 7 + y * 3) % 256 shl 16) or
                    ((x * 5 + y * 11) % 256 shl 8) or ((x * 13 + y * 2) % 256)
            }
            var actual = 0
            for (pixel in PilResize.resize(source, w, h, dw, dh)) {
                for (shift in intArrayOf(16, 8, 0)) {
                    actual = (actual * 31 + (pixel shr shift and 0xFF)) and 0x7fffffff
                }
            }
            assertEquals("$shape", hash, actual)
        }
    }

    @Test
    fun pixelsAreNormalizedInChannelFirstRgbOrder() {
        val pixels = intArrayOf(0xFFFF0000.toInt(), 0xFF000000.toInt())
        val out = FloatBuffer.allocate(6)
        DeepfakeClassifier.fillNormalized(pixels, out)
        val expected = floatArrayOf(
            (1f - 0.485f) / 0.229f, -0.485f / 0.229f,
            -0.456f / 0.224f, -0.456f / 0.224f,
            -0.406f / 0.225f, -0.406f / 0.225f
        )
        for (i in expected.indices) assertEquals(expected[i], out.get(i), 1e-5f)
    }
}
