package com.example.myapplication.detect

import kotlin.math.abs

/**
    PIL의 Image.resize(BILINEAR)와 비트 단위로 같은 결과를 내는 리사이즈.

    inference.py는 얼굴 크롭을 PIL로 224x224로 바꾼다. PIL은 축소할 때 축소 비율만큼
    넓은 삼각 필터로 평균을 내는데 Bitmap.createScaledBitmap은 주변 2x2만 본다.
    모델이 선명도에 민감해서 이 차이만으로 같은 얼굴의 logit이 평균 0.18 낮게 나왔다.
    Pillow의 Resample.c(8비트 고정소수점, 가로 후 세로)를 그대로 옮겼다.
**/
internal object PilResize {

    private const val PRECISION_BITS = 22
    private const val HALF = 1 shl (PRECISION_BITS - 1)

    private class Coefficients(val start: IntArray, val weights: Array<IntArray>)

    private fun coefficients(inSize: Int, outSize: Int): Coefficients {
        val scale = inSize.toDouble() / outSize
        val filterScale = maxOf(scale, 1.0)
        val start = IntArray(outSize)
        val weights = Array(outSize) { out ->
            val center = (out + 0.5) * scale
            val min = maxOf((center - filterScale + 0.5).toInt(), 0)
            val max = minOf((center + filterScale + 0.5).toInt(), inSize)
            start[out] = min
            val taps = DoubleArray(max - min) { i ->
                val distance = abs((i + min - center + 0.5) / filterScale)
                if (distance < 1.0) 1.0 - distance else 0.0
            }
            val sum = taps.sum()
            IntArray(taps.size) { i ->
                val weight = if (sum != 0.0) taps[i] / sum else taps[i]
                (weight * (1 shl PRECISION_BITS) + 0.5).toInt()
            }
        }
        return Coefficients(start, weights)
    }

    /** @param src ARGB 픽셀 (행 우선). 알파는 무시하고 불투명한 결과를 돌려준다. **/
    fun resize(src: IntArray, srcWidth: Int, srcHeight: Int, dstWidth: Int, dstHeight: Int): IntArray {
        val horizontal = coefficients(srcWidth, dstWidth)
        val rows = IntArray(srcHeight * dstWidth)
        for (y in 0 until srcHeight) {
            val offset = y * srcWidth
            for (x in 0 until dstWidth) {
                val weights = horizontal.weights[x]
                val first = offset + horizontal.start[x]
                var r = HALF
                var g = HALF
                var b = HALF
                for (i in weights.indices) {
                    val pixel = src[first + i]
                    val weight = weights[i]
                    r += (pixel shr 16 and 0xFF) * weight
                    g += (pixel shr 8 and 0xFF) * weight
                    b += (pixel and 0xFF) * weight
                }
                rows[y * dstWidth + x] = pack(r, g, b)
            }
        }

        val vertical = coefficients(srcHeight, dstHeight)
        val out = IntArray(dstHeight * dstWidth)
        for (y in 0 until dstHeight) {
            val weights = vertical.weights[y]
            val first = vertical.start[y]
            for (x in 0 until dstWidth) {
                var r = HALF
                var g = HALF
                var b = HALF
                for (i in weights.indices) {
                    val pixel = rows[(first + i) * dstWidth + x]
                    val weight = weights[i]
                    r += (pixel shr 16 and 0xFF) * weight
                    g += (pixel shr 8 and 0xFF) * weight
                    b += (pixel and 0xFF) * weight
                }
                out[y * dstWidth + x] = pack(r, g, b)
            }
        }
        return out
    }

    private fun pack(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or (clip(r) shl 16) or (clip(g) shl 8) or clip(b)

    private fun clip(value: Int): Int = (value shr PRECISION_BITS).coerceIn(0, 255)
}
