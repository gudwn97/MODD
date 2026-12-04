package com.example.myapplication.detect

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.math.tanh

/**
    강화학습(Fitted Q-Iteration)으로 학습한 품질 인지 판정 정책.

    프레임을 하나 분석할 때마다 지금까지의 점수와 화질을 보고 네 가지 중 하나를 고른다.
      CONTINUE  한 장 더 본다
      REAL      "AI 미검출"로 확정
      FAKE      "AI 의심"으로 확정
      ABSTAIN   "판단 어려움"으로 확정 (화질이 낮거나 점수가 애매할 때)

    학습 코드: rl_frame_policy/rl_policy.py (prefix_features, QNet, action_mask 와 같은 계산)
    가중치: assets/rl_policy.json (rl_policy.py 가 내보낸 policy.json 을 이름만 바꿔 넣는다)

    안드로이드 의존성이 없어 JVM 단위 테스트에서 그대로 검증한다 (RlPolicyParityTest).
**/
/**
    @param maxEpisodeFrames 한 번 판정에 쓸 최대 프레임 수. 넘으면 '더 보기' 대신
        지금까지의 근거로 가장 나은 판정(REAL/FAKE/보류)을 고른다. 기본은 학습 상한(90).
**/
class RlVerdictPolicy(private val w: RlWeights, private val maxEpisodeFrames: Int = w.maxFrames) {

    enum class Action { CONTINUE, REAL, FAKE, ABSTAIN }

    private val logits = ArrayList<Double>()
    private val faceSharp = ArrayList<Double>()
    private val faceArea = ArrayList<Double>()
    private val frameSharp = ArrayList<Double>()
    private var frames = 0
    private var decided: Verdict? = null
    /** 첫 얼굴이 나오기 전까지 지나간 프레임 수 (RL 에피소드에는 넣지 않는다) **/
    private var framesBeforeFace = 0

    val isDecided: Boolean get() = decided != null

    fun reset() {
        logits.clear(); faceSharp.clear(); faceArea.clear(); frameSharp.clear()
        frames = 0
        framesBeforeFace = 0
        decided = null
    }

    /**
        분석한 프레임 한 장을 반영하고 현재 판정을 돌려준다. 확정된 뒤에는 같은 판정을 계속 돌려준다.
        @param logit 얼굴이 없거나 너무 작으면 null
        @param faceSharpness 얼굴 크롭 64x64 라플라시안 분산 (얼굴 없으면 무시)
        @param faceAreaRatio 얼굴 크롭 넓이 / 프레임 넓이 (얼굴 없으면 무시)
        @param frameSharpness 프레임 128 격자 라플라시안 분산
    **/
    fun addFrame(logit: Float?, faceSharpness: Double, faceAreaRatio: Double, frameSharpness: Double): Verdict {
        decided?.let { return it }

        // 첫 얼굴이 나오기 전 프레임은 RL에 넣지 않고 기다린다.
        // (인트로·자막 화면 뒤에 얼굴이 나오는 영상을 '얼굴 없음'으로 끝내 버리지 않기 위함.
        //  학습 데이터도 대부분 첫 프레임부터 얼굴이 있었다.)
        // 얼굴이 끝까지 안 나오면 서비스의 MAX_ANALYZED_FRAMES 상한에서 NO_FACE 로 확정된다.
        if (logits.isEmpty() && logit == null) {
            framesBeforeFace++
            val state = if (framesBeforeFace >= DetectorConfig.SETTLE_AFTER_FRAMES) VerdictState.NO_FACE
                        else VerdictState.ANALYZING
            return Verdict(state, null, 0, framesBeforeFace)
        }

        observe(logit, faceSharpness, faceAreaRatio, frameSharpness)

        var action = act(features())
        // 상한까지 봤는데도 계속 보겠다고 하면 보류로 끝낸다 (학습 환경과 같음)
        if (action == Action.CONTINUE && frames >= w.maxFrames) action = Action.ABSTAIN
        // 구간 상한: 더 보지 않고 지금 근거로 판정한다 (실시간 모드에서 '분석 중'이 오래 가지 않게)
        else if (action == Action.CONTINUE && frames >= maxEpisodeFrames) action = bestTerminal(features())

        val score = scoreOrNull()
        val verdict = when (action) {
            Action.CONTINUE -> Verdict(VerdictState.ANALYZING, score, logits.size, frames)
            Action.REAL -> Verdict(VerdictState.REAL, score, logits.size, frames)
            Action.FAKE -> Verdict(VerdictState.FAKE, score, logits.size, frames)
            Action.ABSTAIN -> Verdict(
                if (logits.isEmpty()) VerdictState.NO_FACE else VerdictState.UNCERTAIN, score, logits.size, frames
            )
        }
        if (action != Action.CONTINUE) decided = verdict
        return verdict
    }

    /** 상태만 갱신한다 (판정은 하지 않음). 단위 테스트에서 매 프레임 특징을 비교할 때도 쓴다. **/
    internal fun observe(logit: Float?, faceSharpness: Double, faceAreaRatio: Double, frameSharpness: Double) {
        frames++
        if (logit != null) {
            logits.add(logit.toDouble())
            faceSharp.add(ln(1.0 + max(faceSharpness, 0.0)) / 7.0)
            faceArea.add(sqrt(max(faceAreaRatio, 0.0)))
        }
        frameSharp.add(ln(1.0 + max(frameSharpness, 0.0)) / 8.0)
    }

    private fun scoreOrNull(): Float? =
        if (logits.isEmpty()) null else topKScore(logits).toFloat()

    // ------------------------------------------------------------------
    // 특징 (rl_policy.py prefix_features 와 같은 순서·식)
    // ------------------------------------------------------------------
    internal fun features(): DoubleArray {
        val th = w.threshold
        val n = frames
        val k = logits.size
        val f = DoubleArray(15)
        f[0] = n.toDouble() / w.maxFrames
        f[1] = k.toDouble() / n
        f[2] = ln(1.0 + k) / ln(1.0 + w.maxFrames)
        f[3] = if (k > 0) 1.0 else 0.0
        if (k > 0) {
            val mean = logits.average()
            var varSum = 0.0
            for (x in logits) varSum += (x - mean) * (x - mean)
            val last3 = logits.subList(max(0, k - 3), k)
            f[4] = topKScore(logits) - th
            f[5] = mean - th
            f[6] = sqrt(varSum / k)
            f[7] = logits.max() - th
            f[8] = logits.min() - th
            f[9] = logits[k - 1] - th
            f[10] = last3.average() - th
            f[11] = logits.count { it >= th }.toDouble() / k
            f[12] = faceSharp.average()
            f[13] = faceArea.average()
        }
        f[14] = frameSharp.average()
        for (i in f.indices) f[i] = f[i].coerceIn(-5.0, 5.0)
        return f
    }

    /** 마스크를 적용한 Q의 argmax (동점이면 앞의 행동) **/
    internal fun act(x: DoubleArray): Action {
        val q = qValues(x)
        val seen = Math.round(x[0] * w.maxFrames).toInt()
        val hasFace = x[3] >= 0.5
        val allowed = BooleanArray(4) { true }
        if (seen < w.minDecisionFrames) {
            allowed[1] = false; allowed[2] = false; allowed[3] = false
        }
        if (!hasFace) {
            allowed[1] = false; allowed[2] = false
        }
        var best = -1
        for (a in 0 until 4) if (allowed[a] && (best < 0 || q[a] > q[best])) best = a
        return Action.entries[best]
    }

    /** CONTINUE를 빼고 Q가 가장 큰 판정. 얼굴을 못 봤으면 보류 **/
    private fun bestTerminal(x: DoubleArray): Action {
        if (x[3] < 0.5) return Action.ABSTAIN
        val q = qValues(x)
        return listOf(Action.REAL, Action.FAKE, Action.ABSTAIN).maxBy { q[it.ordinal] }
    }

    /** [CONTINUE, REAL, FAKE, ABSTAIN] **/
    internal fun qValues(x: DoubleArray): DoubleArray {
        val pLogit = linear(w.pW2, w.pB2, tanhV(linear(w.pW1, w.pB1, x)))[0]
        val p = 1.0 / (1.0 + exp(-pLogit))
        val cont = linear(w.cW3, w.cB3, tanhV(linear(w.cW2, w.cB2, tanhV(linear(w.cW1, w.cB1, x)))))[0]
        return doubleArrayOf(
            cont,
            p * w.miss + (1 - p) * w.correct,
            p * w.correct + (1 - p) * w.falseAlarm,
            w.abstain
        )
    }

    private fun topKScore(xs: List<Double>): Double {
        val top = VerdictAggregator.topCount(xs.size)
        return xs.sortedDescending().take(top).average()
    }

    private fun linear(wm: Array<DoubleArray>, b: DoubleArray, x: DoubleArray): DoubleArray =
        DoubleArray(wm.size) { i ->
            var s = b[i]
            val row = wm[i]
            for (j in row.indices) s += row[j] * x[j]
            s
        }

    private fun tanhV(x: DoubleArray) = DoubleArray(x.size) { tanh(x[it]) }
}

/** rl_policy.py export_json 이 만든 policy.json 의 내용 **/
class RlWeights(
    val pW1: Array<DoubleArray>, val pB1: DoubleArray, val pW2: Array<DoubleArray>, val pB2: DoubleArray,
    val cW1: Array<DoubleArray>, val cB1: DoubleArray, val cW2: Array<DoubleArray>, val cB2: DoubleArray,
    val cW3: Array<DoubleArray>, val cB3: DoubleArray,
    val correct: Double, val falseAlarm: Double, val miss: Double, val abstain: Double,
    val threshold: Double, val maxFrames: Int, val minDecisionFrames: Int,
) {
    companion object {
        val FEATURES = listOf(
            "t_frac", "face_ratio", "log_faces", "has_face",
            "score_topk", "mean", "std", "max", "min", "last", "last3", "frac_above",
            "face_sharp", "face_area", "frame_sharp",
        )

        @Suppress("UNCHECKED_CAST")
        fun fromJson(text: String): RlWeights {
            val root = MiniJson.parse(text) as Map<String, Any?>
            val names = root["features"] as List<Any?>
            require(names == FEATURES) { "정책 특징 순서가 앱과 다릅니다: $names" }
            val wt = root["weights"] as Map<String, Any?>
            fun mat(key: String) = (wt[key] as List<Any?>).map { row ->
                (row as List<Any?>).map { (it as Number).toDouble() }.toDoubleArray()
            }.toTypedArray()
            fun vec(key: String) = (wt[key] as List<Any?>).map { (it as Number).toDouble() }.toDoubleArray()
            val rw = vec("rw")   // [correct, false_alarm, miss, abstain]
            return RlWeights(
                mat("p_body.0.weight"), vec("p_body.0.bias"), mat("p_body.2.weight"), vec("p_body.2.bias"),
                mat("c_body.0.weight"), vec("c_body.0.bias"), mat("c_body.2.weight"), vec("c_body.2.bias"),
                mat("c_body.4.weight"), vec("c_body.4.bias"),
                rw[0], rw[1], rw[2], rw[3],
                (root["threshold"] as Number).toDouble(),
                (root["max_frames"] as Number).toInt(),
                ((root["min_decision_frames"] ?: 5) as Number).toInt(),
            )
        }
    }
}

/** 의존성 없는 최소 JSON 파서 (숫자, 문자열, 배열, 객체, true/false/null) **/
internal object MiniJson {
    fun parse(s: String): Any? = Parser(s).run { val v = value(); ws(); v }

    private class Parser(val s: String) {
        var i = 0
        fun ws() { while (i < s.length && s[i].isWhitespace()) i++ }
        fun value(): Any? {
            ws()
            return when (val c = s[i]) {
                '{' -> obj()
                '[' -> arr()
                '"' -> str()
                't' -> { i += 4; true }
                'f' -> { i += 5; false }
                'n' -> { i += 4; null }
                else -> if (c == '-' || c.isDigit()) num() else error("JSON 오류 위치 $i")
            }
        }
        fun obj(): Map<String, Any?> {
            val m = LinkedHashMap<String, Any?>()
            i++; ws()
            if (s[i] == '}') { i++; return m }
            while (true) {
                ws(); val k = str(); ws(); i++ // ':'
                m[k] = value(); ws()
                if (s[i++] == '}') return m
            }
        }
        fun arr(): List<Any?> {
            val a = ArrayList<Any?>()
            i++; ws()
            if (s[i] == ']') { i++; return a }
            while (true) {
                a.add(value()); ws()
                if (s[i++] == ']') return a
            }
        }
        fun str(): String {
            val sb = StringBuilder()
            i++
            while (s[i] != '"') {
                if (s[i] == '\\') {
                    i++
                    when (s[i]) {
                        'n' -> sb.append('\n'); 't' -> sb.append('\t'); 'r' -> sb.append('\r')
                        'b' -> sb.append('\b'); 'f' -> sb.append('\u000C')
                        'u' -> { sb.append(s.substring(i + 1, i + 5).toInt(16).toChar()); i += 4 }
                        else -> sb.append(s[i])
                    }
                } else sb.append(s[i])
                i++
            }
            i++
            return sb.toString()
        }
        fun num(): Double {
            val st = i
            while (i < s.length && (s[i].isDigit() || s[i] in "+-.eE")) i++
            return s.substring(st, i).toDouble()
        }
    }
}

/**
    화질 지표 계산 (rl_frame_policy/extract_sequences.py 의 face_grid / luma_grid / laplacian_variance 와 같은 식).
    픽셀은 ARGB IntArray. 축소는 OpenCV INTER_AREA 와 같은 면적 평균.
**/
object RlImageStats {

    /** 얼굴 크롭 → 64x64 → 라플라시안 분산 **/
    fun faceSharpness(argb: IntArray, w: Int, h: Int): Double =
        laplacianVariance(areaResizeLuma(argb, w, h, 64, 64), 64, 64)

    /** 프레임 → 긴 쪽 상관없이 각 변 128 이하 격자 → 라플라시안 분산 **/
    fun frameSharpness(argb: IntArray, w: Int, h: Int): Double {
        val gw = min(w, 128)
        val gh = min(h, 128)
        return laplacianVariance(areaResizeLuma(argb, w, h, gw, gh), gw, gh)
    }

    /** 채널별 면적 평균 축소 → 반올림 → 정수 luma (r*299 + g*587 + b*114) / 1000 **/
    fun areaResizeLuma(argb: IntArray, w: Int, h: Int, ow: Int, oh: Int): IntArray {
        // OpenCV INTER_AREA는 한 방향이라도 확대면 bilinear로 동작한다
        if (ow > w || oh > h) return linearResizeLuma(argb, w, h, ow, oh)
        val sx = w.toDouble() / ow
        val sy = h.toDouble() / oh
        val out = IntArray(ow * oh)
        for (oy in 0 until oh) {
            val y0 = oy * sy
            val y1 = y0 + sy
            for (ox in 0 until ow) {
                val x0 = ox * sx
                val x1 = x0 + sx
                var r = 0.0; var g = 0.0; var b = 0.0; var wsum = 0.0
                var yy = y0.toInt()
                while (yy < h && yy < y1) {
                    val wy = min(yy + 1.0, y1) - max(yy.toDouble(), y0)
                    if (wy > 0) {
                        var xx = x0.toInt()
                        while (xx < w && xx < x1) {
                            val wx = min(xx + 1.0, x1) - max(xx.toDouble(), x0)
                            if (wx > 0) {
                                val p = argb[yy * w + xx]
                                val ww = wx * wy
                                r += ((p shr 16) and 0xFF) * ww
                                g += ((p shr 8) and 0xFF) * ww
                                b += (p and 0xFF) * ww
                                wsum += ww
                            }
                            xx++
                        }
                    }
                    yy++
                }
                val ri = Math.round(r / wsum).toInt()
                val gi = Math.round(g / wsum).toInt()
                val bi = Math.round(b / wsum).toInt()
                out[oy * ow + ox] = (ri * 299 + gi * 587 + bi * 114) / 1000
            }
        }
        return out
    }

    /** OpenCV INTER_AREA 의 확대 경로 (resize.cpp: inv_scale 기반 2-tap 계수) **/
    private fun linearResizeLuma(argb: IntArray, w: Int, h: Int, ow: Int, oh: Int): IntArray {
        fun taps(n: Int, on: Int): Array<DoubleArray> {
            val scale = n.toDouble() / on
            val inv = on.toDouble() / n
            return Array(on) { d ->
                val s = Math.floor(d * scale).toInt()
                var f = (d + 1) - (s + 1) * inv
                f = if (f <= 0) 0.0 else f - Math.floor(f)
                val s0 = s.coerceIn(0, n - 1)
                val s1 = (s + 1).coerceIn(0, n - 1)
                doubleArrayOf(s0.toDouble(), s1.toDouble(), 1 - f, f)
            }
        }
        val tx = taps(w, ow)
        val ty = taps(h, oh)
        val out = IntArray(ow * oh)
        for (oy in 0 until oh) {
            val (y0, y1, wy0, wy1) = ty[oy]
            for (ox in 0 until ow) {
                val (x0, x1, wx0, wx1) = tx[ox]
                val ch = IntArray(3)
                for (c in 0..2) {
                    val sh = 16 - 8 * c
                    fun px(x: Double, y: Double) = ((argb[y.toInt() * w + x.toInt()] shr sh) and 0xFF).toDouble()
                    val v = (px(x0, y0) * wx0 + px(x1, y0) * wx1) * wy0 + (px(x0, y1) * wx0 + px(x1, y1) * wx1) * wy1
                    ch[c] = Math.round(v).toInt()
                }
                out[oy * ow + ox] = (ch[0] * 299 + ch[1] * 587 + ch[2] * 114) / 1000
            }
        }
        return out
    }

    /** 4-이웃 라플라시안의 분산 (FrameQuality.laplacianVariance 와 같은 식) **/
    fun laplacianVariance(gray: IntArray, w: Int, h: Int): Double {
        if (w < 3 || h < 3) return 0.0
        var sum = 0.0
        var sumSq = 0.0
        var n = 0
        for (y in 1 until h - 1) for (x in 1 until w - 1) {
            val i = y * w + x
            val lap = (-4 * gray[i] + gray[i - 1] + gray[i + 1] + gray[i - w] + gray[i + w]).toDouble()
            sum += lap; sumSq += lap * lap; n++
        }
        val mean = sum / n
        return sumSq / n - mean * mean
    }
}
