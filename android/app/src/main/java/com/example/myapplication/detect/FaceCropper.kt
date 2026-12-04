package com.example.myapplication.detect

import android.graphics.Bitmap
import android.graphics.Rect
import android.graphics.RectF
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.TimeUnit
import kotlin.math.roundToInt

/**
    프레임에서 가장 큰 얼굴을 찾아 모델 입력용으로 잘라낸다.

    inference.py의 MTCNN 자리를 ML Kit으로 바꾼 것이고, 가장 큰 얼굴 선택과
    15% 안쪽 크롭은 그대로 따른다. 검출기가 달라 박스 모양이 조금 다르므로
    임계값은 기기에서 다시 확인해야 한다.

    메인 스레드에서 호출하면 안 된다 (검출 결과를 기다리며 블로킹한다).
**/
class FaceCropper : AutoCloseable {

    private val detector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setMinFaceSize(DetectorConfig.FACE_DETECT_MIN_RATIO)
            .build()
    )

    /**
        @param frame 레터박스를 제거한 영상 프레임. 이 함수는 소유권을 갖지 않는다.
        @param exclude 판정 오버레이가 덮은 영역(프레임 좌표). 얼굴이 여기에 걸리면 쓰지 않는다.
        @return 얼굴 크롭. 쓸 만한 얼굴이 없으면 null. 호출한 쪽에서 recycle 한다.
    **/
    fun cropPrimaryFace(frame: Bitmap, exclude: Rect?): Bitmap? {
        for (box in detectFaceBoxes(frame)) {
            val crop = FaceGeometry.innerCrop(
                box.left, box.top, box.right, box.bottom, frame.width, frame.height
            ) ?: continue
            val (left, top, right, bottom) = crop
            if (exclude != null && exclude.intersects(left, top, right, bottom)) return null
            val face = Bitmap.createBitmap(frame, left, top, right - left, bottom - top)
            // 크롭이 프레임 전체와 같으면 원본 인스턴스가 그대로 돌아온다.
            return if (face === frame) face.copy(Bitmap.Config.ARGB_8888, false) else face
        }
        return null
    }

    /** 원본 해상도 좌표의 얼굴 박스를 큰 순서로 돌려준다. 검출은 축소본으로 한다. **/
    private fun detectFaceBoxes(frame: Bitmap): List<RectF> {
        val scale = minOf(
            1f, DetectorConfig.FACE_DETECT_MAX_EDGE.toFloat() / maxOf(frame.width, frame.height)
        )
        val small = if (scale < 1f) {
            Bitmap.createScaledBitmap(
                frame, (frame.width * scale).roundToInt(), (frame.height * scale).roundToInt(), true
            )
        } else {
            frame
        }

        val boxes = try {
            Tasks.await(detector.process(InputImage.fromBitmap(small, 0)), 2, TimeUnit.SECONDS)
                .map { it.boundingBox }
        } finally {
            if (small !== frame) small.recycle()
        }

        return boxes.sortedByDescending { it.width().toLong() * it.height() }.map {
            RectF(it.left / scale, it.top / scale, it.right / scale, it.bottom / scale)
        }
    }

    override fun close() {
        detector.close()
    }
}

internal object FaceGeometry {

    /**
        얼굴 박스를 네 변에서 안쪽으로 잘라낸 좌표 [left, top, right, bottom].
        박스가 너무 작거나 프레임 밖이면 null.
    **/
    fun innerCrop(
        x1: Float, y1: Float, x2: Float, y2: Float,
        frameWidth: Int, frameHeight: Int,
        cropRatio: Float = DetectorConfig.FACE_INNER_CROP_RATIO,
        minFaceSize: Int = DetectorConfig.MIN_FACE_SIZE_PX
    ): IntArray? {
        val boxWidth = x2 - x1
        val boxHeight = y2 - y1
        if (boxWidth < minFaceSize || boxHeight < minFaceSize) return null

        val left = maxOf(0, (x1 + boxWidth * cropRatio).roundToInt())
        val top = maxOf(0, (y1 + boxHeight * cropRatio).roundToInt())
        val right = minOf(frameWidth, (x2 - boxWidth * cropRatio).roundToInt())
        val bottom = minOf(frameHeight, (y2 - boxHeight * cropRatio).roundToInt())

        if (right <= left || bottom <= top) return null
        return intArrayOf(left, top, right, bottom)
    }
}
