package com.example.myapplication

import com.example.myapplication.detect.MiniJson
import com.example.myapplication.detect.RlImageStats
import com.example.myapplication.detect.RlVerdictPolicy
import com.example.myapplication.detect.RlWeights
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/**
    Kotlin 이식이 Python 학습 코드와 같은 값을 내는지 확인한다.
    resources 의 파일은 rl_frame_policy 에서 만든다:
      rl_policy.json       ← runs/<실행>/policy.json
      rl_parity.json       ← python rl_policy.py parity --run runs/<실행> --data out/celebdf_train.jsonl
      rl_image_parity.json ← python make_image_parity.py
**/
@Suppress("UNCHECKED_CAST")
class RlPolicyParityTest {

    private fun res(name: String): String =
        javaClass.classLoader!!.getResource(name)!!.readText()

    @Test
    fun featuresAndActionsMatchPython() {
        val weights = RlWeights.fromJson(res("rl_policy.json"))
        val root = MiniJson.parse(res("rl_parity.json")) as Map<String, Any?>
        val cases = root["cases"] as List<Map<String, Any?>>
        var steps = 0
        var actionMismatch = 0
        var maxFeatDiff = 0.0
        for (c in cases) {
            val policy = RlVerdictPolicy(weights)
            val frames = c["frames"] as List<Map<String, Any?>>
            val feats = c["features"] as List<List<Number>>
            val acts = c["actions"] as List<Number>
            for ((t, f) in frames.withIndex()) {
                policy.observe(
                    (f["logit"] as Number?)?.toFloat(),
                    (f["face_sharp"] as Number?)?.toDouble() ?: 0.0,
                    (f["face_area_ratio"] as Number?)?.toDouble() ?: 0.0,
                    (f["frame_sharp"] as Number?)?.toDouble() ?: 0.0,
                )
                val x = policy.features()
                for (i in x.indices) maxFeatDiff = maxOf(maxFeatDiff, abs(x[i] - feats[t][i].toDouble()))
                if (policy.act(x).ordinal != acts[t].toInt()) actionMismatch++
                steps++
            }
        }
        println("RL parity: steps=$steps, max feature diff=$maxFeatDiff, action mismatch=$actionMismatch")
        assertTrue("특징 차이 $maxFeatDiff", maxFeatDiff < 1e-3)
        // logit이 float32라 Q가 동점 근처면 드물게 갈릴 수 있다
        assertTrue("행동 불일치 $actionMismatch / $steps", actionMismatch <= steps / 200)
    }

    @Test
    fun imageStatsMatchOpenCv() {
        val root = MiniJson.parse(res("rl_image_parity.json")) as Map<String, Any?>
        for (c in root["cases"] as List<Map<String, Any?>>) {
            val w = (c["w"] as Number).toInt()
            val h = (c["h"] as Number).toInt()
            val px = (c["argb"] as List<Number>).map { it.toLong().toInt() }.toIntArray()
            val face = RlImageStats.faceSharpness(px, w, h)
            val frame = RlImageStats.frameSharpness(px, w, h)
            val pf = (c["face_sharp"] as Number).toDouble()
            val pr = (c["frame_sharp"] as Number).toDouble()
            println("image ${w}x$h face ${"%.1f".format(face)} vs ${"%.1f".format(pf)}, " +
                "frame ${"%.1f".format(frame)} vs ${"%.1f".format(pr)}")
            // 정책 입력은 log1p(선명도)라 수 % 차이는 영향이 거의 없다
            assertEquals(pf, face, pf * 0.05 + 1.0)
            assertEquals(pr, frame, pr * 0.05 + 1.0)
        }
    }
}
