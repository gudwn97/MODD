package com.example.myapplication.capture

import android.graphics.Bitmap
import android.graphics.Rect
import kotlin.math.abs
import kotlin.math.sqrt

/**
    저장 전에 프레임을 걸러내기 위한 순수 계산 유틸.

    교사 모델은 영상 하나에서 유효 프레임 50장을 모아 상위 15개 logit으로 판정한다.
    암전/블러/정지화면이 예산을 잡아먹으면 판정 근거가 얇아지므로 여기서 미리 버린다.

    모든 계산은 128x128 이하 격자로 축소한 뒤 수행하므로
    프레임 해상도와 무관하게 비용이 일정하다.
**/
object FrameQuality {

    /** frames.jsonl에 그대로 기록되는 프레임 품질 지표 **/
    data class Metrics(
        val blackRatio: Float,
        val sharpness: Double,
        val edgeDensity: Float,
        val dHash: Long
    )

    // ------------------------------------------------------------------

    fun measure(bitmap: Bitmap): Metrics {
        val w = bitmap.width
        val h = bitmap.height
        if (w < 4 || h < 4) return Metrics(1f, 0.0, 0f, 0L)

        val gw = minOf(w, 128)
        val gh = minOf(h, 128)
        val gray = toGrayGrid(bitmap, gw, gh)

        var black = 0
        for (v in gray) if (v < CaptureConfig.BLACK_PIXEL_LEVEL) black++

        return Metrics(
            blackRatio = black.toFloat() / gray.size,
            sharpness = laplacianVariance(gray, gw, gh),
            edgeDensity = edgeDensity(gray, gw, gh),
            dHash = dHash(bitmap)
        )
    }

    /** 비트맵을 gw x gh 회색조 격자로 축소 **/
    private fun toGrayGrid(bitmap: Bitmap, gw: Int, gh: Int): IntArray {
        val scaled = if (bitmap.width == gw && bitmap.height == gh) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(bitmap, gw, gh, true)
        }
        val px = IntArray(gw * gh)
        scaled.getPixels(px, 0, gw, 0, 0, gw, gh)
        if (scaled !== bitmap) scaled.recycle()

        val gray = IntArray(px.size)
        for (i in px.indices) gray[i] = luma(px[i])
        return gray
    }

    /** 모션 블러 / 디코딩 중인 프레임 판별 **/
    private fun laplacianVariance(gray: IntArray, w: Int, h: Int): Double {
        if (w < 3 || h < 3) return 0.0
        var sum = 0.0
        var sumSq = 0.0
        var n = 0
        for (y in 1 until h - 1) {
            for (x in 1 until w - 1) {
                val i = y * w + x
                val lap = (-4 * gray[i] + gray[i - 1] + gray[i + 1] +
                        gray[i - w] + gray[i + w]).toDouble()
                sum += lap
                sumSq += lap * lap
                n++
            }
        }
        if (n == 0) return 0.0
        val mean = sum / n
        return sumSq / n - mean * mean
    }

    /**
        Sobel 기반 edge 밀도.
        판정에는 쓰지 않고 메타데이터로만 남긴다 — 교사 모델은 얼굴 크롭 기준
        cv2.Canny로 다시 계산하기 때문. 자막이 많은 프레임을 나중에 골라내는 용도.
    **/
    private fun edgeDensity(gray: IntArray, w: Int, h: Int): Float {
        if (w < 3 || h < 3) return 0f
        var edges = 0
        var total = 0
        for (y in 1 until h - 1) {
            for (x in 1 until w - 1) {
                val i = y * w + x
                val gx = (gray[i - w + 1] + 2 * gray[i + 1] + gray[i + w + 1]) -
                        (gray[i - w - 1] + 2 * gray[i - 1] + gray[i + w - 1])
                val gy = (gray[i + w - 1] + 2 * gray[i + w] + gray[i + w + 1]) -
                        (gray[i - w - 1] + 2 * gray[i - w] + gray[i - w + 1])
                if (sqrt((gx * gx + gy * gy).toDouble()) > 160.0) edges++
                total++
            }
        }
        return if (total == 0) 0f else edges.toFloat() / total
    }

    /** 9x8 difference hash → 64bit. 정지 화면 중복 제거용. **/
    fun dHash(bitmap: Bitmap): Long {
        val w = 9
        val h = 8
        val small = Bitmap.createScaledBitmap(bitmap, w, h, true)
        val px = IntArray(w * h)
        small.getPixels(px, 0, w, 0, 0, w, h)
        if (small !== bitmap) small.recycle()

        var hash = 0L
        var bit = 0
        for (y in 0 until h) {
            for (x in 0 until w - 1) {
                if (luma(px[y * w + x]) > luma(px[y * w + x + 1])) hash = hash or (1L shl bit)
                bit++
            }
        }
        return hash
    }

    private fun luma(p: Int): Int {
        val r = (p shr 16) and 0xFF
        val g = (p shr 8) and 0xFF
        val b = p and 0xFF
        return (r * 299 + g * 587 + b * 114) / 1000
    }

    fun hamming(a: Long, b: Long): Int = java.lang.Long.bitCount(a xor b)

    // ------------------------------------------------------------------
    // 레터박스 제거
    // ------------------------------------------------------------------

    /**
        플레이어 영역 안쪽의 검은 띠(레터박스/필러박스)를 찾아 실제 영상 영역을 돌려준다.

        가로 영상을 세로 화면에서 볼 때 플레이어 bounds에는 위아래 검은 띠가 포함되는데,
        그대로 저장하면 실제 화면비가 왜곡되고 MTCNN이 얼굴을 작게 잡는다.
    **/
    fun detectContentRect(bitmap: Bitmap): Rect {
        val w = bitmap.width
        val h = bitmap.height
        val full = Rect(0, 0, w, h)
        if (w < 16 || h < 16) return full

        val gw = minOf(w, 96)
        val gh = minOf(h, 96)
        val gray = toGrayGrid(bitmap, gw, gh)

        val maxTrimY = (gh * CaptureConfig.MAX_LETTERBOX_TRIM_RATIO).toInt()
        val maxTrimX = (gw * CaptureConfig.MAX_LETTERBOX_TRIM_RATIO).toInt()

        var top = 0
        while (top < maxTrimY && rowIsDark(gray, gw, top)) top++
        var bottom = gh - 1
        while (gh - 1 - bottom < maxTrimY && bottom > top && rowIsDark(gray, gw, bottom)) bottom--
        var left = 0
        while (left < maxTrimX && colIsDark(gray, gw, gh, left)) left++
        var right = gw - 1
        while (gw - 1 - right < maxTrimX && right > left && colIsDark(gray, gw, gh, right)) right--

        if (right - left < gw / 3 || bottom - top < gh / 3) return full

        val sx = w.toFloat() / gw
        val sy = h.toFloat() / gh
        val rect = Rect(
            (left * sx).toInt().coerceIn(0, w - 1),
            (top * sy).toInt().coerceIn(0, h - 1),
            ((right + 1) * sx).toInt().coerceIn(1, w),
            ((bottom + 1) * sy).toInt().coerceIn(1, h)
        )
        return if (rect.width() < 16 || rect.height() < 16) full else rect
    }

    private fun rowIsDark(gray: IntArray, w: Int, y: Int): Boolean {
        var sum = 0
        for (x in 0 until w) sum += gray[y * w + x]
        return sum / w < CaptureConfig.BLACK_PIXEL_LEVEL + 6
    }

    private fun colIsDark(gray: IntArray, w: Int, h: Int, x: Int): Boolean {
        var sum = 0
        for (y in 0 until h) sum += gray[y * w + x]
        return sum / h < CaptureConfig.BLACK_PIXEL_LEVEL + 6
    }

    // ------------------------------------------------------------------

    fun rectsClose(a: Rect?, b: Rect?, tolerance: Int = 4): Boolean {
        if (a == null || b == null) return a == null && b == null
        return abs(a.left - b.left) <= tolerance &&
                abs(a.top - b.top) <= tolerance &&
                abs(a.right - b.right) <= tolerance &&
                abs(a.bottom - b.bottom) <= tolerance
    }
}
