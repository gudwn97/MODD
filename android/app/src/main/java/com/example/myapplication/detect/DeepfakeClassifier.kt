package com.example.myapplication.detect

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
    학생 모델(MobileNetV3-Large)로 얼굴 크롭 한 장의 raw logit을 계산한다.
    값이 클수록 FAKE이며 sigmoid는 적용하지 않는다.

    한 스레드에서만 호출한다 (입력 버퍼를 재사용한다).
**/
class DeepfakeClassifier(context: Context) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String

    private val size = DetectorConfig.INPUT_SIZE
    private val input: FloatBuffer = ByteBuffer
        .allocateDirect(3 * size * size * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()

    init {
        val model = context.assets.open(DetectorConfig.MODEL_ASSET).use { it.readBytes() }
        val options = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(DetectorConfig.INFERENCE_THREADS)
        }
        session = env.createSession(model, options)
        inputName = session.inputNames.first()
    }

    /** @param face RGB 얼굴 크롭. 이 함수는 소유권을 갖지 않는다. **/
    fun score(face: Bitmap): Float {
        val width = face.width
        val height = face.height
        val source = IntArray(width * height)
        face.getPixels(source, 0, width, 0, 0, width, height)

        fillNormalized(PilResize.resize(source, width, height, size, size), input)
        OnnxTensor.createTensor(env, input, longArrayOf(1, 3, size.toLong(), size.toLong())).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { result ->
                @Suppress("UNCHECKED_CAST")
                return (result[0].value as Array<FloatArray>)[0][0]
            }
        }
    }

    override fun close() {
        session.close()
    }

    companion object {
        // ImageNet 정규화 파라미터
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)

        /** ARGB 픽셀을 NCHW(R 전체, G 전체, B 전체) 순서의 정규화된 값으로 채운다. **/
        internal fun fillNormalized(pixels: IntArray, out: FloatBuffer) {
            out.rewind()
            for (c in 0..2) {
                val shift = 16 - 8 * c
                val mean = MEAN[c]
                val std = STD[c]
                for (pixel in pixels) {
                    out.put(((pixel shr shift and 0xFF) / 255f - mean) / std)
                }
            }
            out.rewind()
        }
    }
}
