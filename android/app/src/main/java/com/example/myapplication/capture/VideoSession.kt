package com.example.myapplication.capture

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.os.Build
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
    영상 1건 = 세션 1개.

    폴더 구조 (앱 외부 저장소 → adb pull 로 통째로 꺼낼 수 있다):

      Android/data/com.example.myapplication/files/captures/
        20260903_142530_shorts_채널명_영상제목/
          meta.json        세션 메타데이터 (교사 모델 실행에 필요한 모든 정보)
          frames.jsonl     프레임 1건당 1줄 — 파일명, 재생위치, 품질지표
          frames/
            frame_00000.jpg
            frame_00001.jpg
            ...

    frames/ 안의 파일명은 frame_%05d.jpg 로 0부터 연속이므로
    PC에서 cv2.VideoCapture("frames/frame_%05d.jpg") 로도 바로 읽을 수 있다.
**/
class VideoSession private constructor(
    val dir: File,
    val startedAt: Long,
    title: String?,
    channel: String?,
    val mode: String?,
    val videoEpoch: Long
) {
    var title: String? = title
        private set
    var channel: String? = channel
        private set

    /** 전환 후 늦게 도착한 메타데이터는 폴더를 다시 열지 않고 보완한다. **/
    fun updateMetadata(title: String?, channel: String?) {
        if (title != null) this.title = title
        if (channel != null) this.channel = channel
    }

    val framesDir = File(dir, "frames").apply { mkdirs() }
    private val manifest = File(dir, "frames.jsonl")

    var savedFrames = 0
        private set
    var skippedBlack = 0
        private set
    var skippedBlur = 0
        private set
    var skippedDuplicate = 0
        private set

    fun noteBlack() { skippedBlack++ }
    fun noteBlur() { skippedBlur++ }
    fun noteDuplicate() { skippedDuplicate++ }

    fun hasEnoughForTeacher(): Boolean = savedFrames >= CaptureConfig.MIN_FRAMES_FOR_TEACHER

    /** 판정 착수 기준을 넘겼는가 **/
    fun isReady(): Boolean = savedFrames >= CaptureConfig.READY_FRAMES

    /** 판정 착수 기준에 도달한 시각까지 걸린 시간(ms). 아직이면 -1 **/
    var readyAfterMs: Long = -1L
        private set

    // ------------------------------------------------------------------

    /**
        프레임 1장을 저장한다.
        파일명은 저장 성공한 순서대로 0부터 연속 부여된다(중간 결번 없음).
    **/
    fun saveFrame(
        frame: Bitmap,
        metrics: FrameQuality.Metrics,
        positionMs: Long,
        contentRect: Rect?,
        playerBounds: Rect?
    ): Boolean {
        val name = String.format(Locale.US, "frame_%05d.jpg", savedFrames)
        val file = File(framesDir, name)

        val toWrite = downscaleIfNeeded(frame, CaptureConfig.FRAME_MAX_EDGE)
        val ok = try {
            FileOutputStream(file).use {
                toWrite.compress(Bitmap.CompressFormat.JPEG, CaptureConfig.JPEG_QUALITY, it)
            }
            true
        } catch (e: Exception) {
            Log.e(CaptureConfig.TAG, "프레임 저장 실패 $name: ${e.message}")
            false
        }
        if (toWrite !== frame) toWrite.recycle()
        if (!ok) return false

        val row = JSONObject().apply {
            put("index", savedFrames)
            put("file", "frames/$name")
            put("ts", System.currentTimeMillis())
            put("elapsed_ms", System.currentTimeMillis() - startedAt)
            put("position_ms", positionMs)
            put("width", toWriteWidth)
            put("height", toWriteHeight)
            put("black_ratio", round3(metrics.blackRatio.toDouble()))
            put("sharpness", round3(metrics.sharpness))
            put("edge_density", round3(metrics.edgeDensity.toDouble()))
            put("dhash", java.lang.Long.toHexString(metrics.dHash))
            put("content_rect", contentRect?.let { rectJson(it) } ?: JSONObject.NULL)
            put("player_bounds", playerBounds?.let { rectJson(it) } ?: JSONObject.NULL)
        }
        try {
            manifest.appendText(row.toString() + "\n")
        } catch (e: Exception) {
            Log.e(CaptureConfig.TAG, "manifest 기록 실패: ${e.message}")
        }

        savedFrames++
        return true
    }

    private var toWriteWidth = 0
    private var toWriteHeight = 0

    private fun downscaleIfNeeded(bmp: Bitmap, maxEdge: Int): Bitmap {
        val longEdge = maxOf(bmp.width, bmp.height)
        if (maxEdge <= 0 || longEdge <= maxEdge) {
            toWriteWidth = bmp.width
            toWriteHeight = bmp.height
            return bmp
        }
        val scale = maxEdge.toFloat() / longEdge
        val w = (bmp.width * scale).toInt().coerceAtLeast(1)
        val h = (bmp.height * scale).toInt().coerceAtLeast(1)
        toWriteWidth = w
        toWriteHeight = h
        return Bitmap.createScaledBitmap(bmp, w, h, true)
    }

    // ------------------------------------------------------------------

    /**
         판정 착수 마커.

        READY_FRAMES장을 채우는 순간 호출된다. 영상이 끝나기를 기다리지 않고
        이 시점에 meta.json(partial)과 ready.json을 먼저 써 두면,
        PC 감시 스크립트가 곧바로 교사 모델을 돌릴 수 있다.
    **/
    fun markReady(
        screenWidth: Int,
        screenHeight: Int,
        contentRect: Rect?,
        playerBounds: Rect?,
        durationMs: Long
    ) {
        if (readyAfterMs >= 0) return
        readyAfterMs = System.currentTimeMillis() - startedAt

        writeMeta(screenWidth, screenHeight, contentRect, playerBounds, durationMs, "ready", true)

        try {
            File(dir, "ready.json").writeText(
                JSONObject().apply {
                    put("ready_at", System.currentTimeMillis())
                    put("ready_after_ms", readyAfterMs)
                    put("frames", savedFrames)
                    put("note", "이 시점부터 교사 모델 실행 가능 — 프레임은 계속 추가된다")
                }.toString(2)
            )
        } catch (e: Exception) {
            Log.e(CaptureConfig.TAG, "ready.json 기록 실패: ${e.message}")
        }

        Log.d(
            CaptureConfig.TAG,
            "판정 착수 가능: ${dir.name} — ${savedFrames}장 / ${readyAfterMs}ms"
        )
    }

    /** 세션 종료 시 meta.json 기록. PC 측 실행 스크립트가 이 파일을 읽는다. **/
    fun finish(
        screenWidth: Int,
        screenHeight: Int,
        contentRect: Rect?,
        playerBounds: Rect?,
        durationMs: Long,
        endedReason: String
    ) {
        writeMeta(screenWidth, screenHeight, contentRect, playerBounds, durationMs, endedReason, false)

        Log.d(
            CaptureConfig.TAG,
            "세션 종료 [$endedReason] ${dir.name}: 저장 ${savedFrames}장 " +
                    "(암전 $skippedBlack, 블러 $skippedBlur, 중복 $skippedDuplicate)"
        )
    }

    private fun writeMeta(
        screenWidth: Int,
        screenHeight: Int,
        contentRect: Rect?,
        playerBounds: Rect?,
        durationMs: Long,
        endedReason: String,
        partial: Boolean
    ) {
        val meta = JSONObject().apply {
            put("schema", "deepfake-capture/3")
            put("partial", partial)
            put("ready", isReady())
            put("ready_after_ms", readyAfterMs)
            put("session_id", dir.name)
            put("video_epoch", videoEpoch)
            put("started_at", startedAt)
            put("ended_at", System.currentTimeMillis())
            put("ended_reason", endedReason)
            put("title", title ?: JSONObject.NULL)
            put("channel", channel ?: JSONObject.NULL)
            put("mode", mode ?: JSONObject.NULL)
            put("duration_ms", durationMs)

            put("frame_pattern", "frames/frame_%05d.jpg")
            put("frame_count", savedFrames)

            put("screen", JSONObject().apply {
                put("width", screenWidth)
                put("height", screenHeight)
            })
            put("player_bounds", playerBounds?.let { rectJson(it) } ?: JSONObject.NULL)
            put("content_rect", contentRect?.let { rectJson(it) } ?: JSONObject.NULL)

            put("device", JSONObject().apply {
                put("model", Build.MODEL)
                put("manufacturer", Build.MANUFACTURER)
                put("sdk", Build.VERSION.SDK_INT)
            })

            // 프레임을 어떻게 뽑았는지 (재현용)
            put("capture", JSONObject().apply {
                put("strategy", "burst-then-steady")
                put("burst_interval_ms", CaptureConfig.BURST_INTERVAL_MS)
                put("burst_frames", CaptureConfig.BURST_FRAMES)
                put("steady_interval_ms", CaptureConfig.STEADY_INTERVAL_MS)
                put("max_interval_ms", CaptureConfig.MAX_SAMPLE_INTERVAL_MS)
                put("ready_frames", CaptureConfig.READY_FRAMES)
                put("target_frames", CaptureConfig.TARGET_FRAMES_PER_SESSION)
                put("jpeg_quality", CaptureConfig.JPEG_QUALITY)
                put("frame_max_edge", CaptureConfig.FRAME_MAX_EDGE)
                put("letterbox_trimmed", true)
                put("skipped_ads", CaptureConfig.SKIP_ADS)
                put("skipped_controls_visible", CaptureConfig.SKIP_WHILE_CONTROLS_VISIBLE)
                put("color_space", "RGB (JPEG)")
                put("face_detection", "none — PC 측 MTCNN에서 수행")
            })

            // PC 측에서 그대로 적용해야 하는 전처리 계약
            put("teacher_contract", JSONObject().apply {
                put("input_size", CaptureConfig.TEACHER_INPUT_SIZE)
                put("face_trim_ratio", CaptureConfig.TEACHER_FACE_TRIM_RATIO.toDouble())
                put("min_face_size", CaptureConfig.TEACHER_MIN_FACE_SIZE)
                put("edge_density_thresh", CaptureConfig.TEACHER_EDGE_DENSITY_THRESH.toDouble())
                put("max_valid_frames", CaptureConfig.TEACHER_MAX_VALID_FRAMES)
                put("min_valid_frames", CaptureConfig.TEACHER_MIN_VALID_FRAMES)
                put("normalize_mean", JSONArray(listOf(0.485, 0.456, 0.406)))
                put("normalize_std", JSONArray(listOf(0.229, 0.224, 0.225)))
            })

            put("counts", JSONObject().apply {
                put("frames", savedFrames)
                put("skipped_black", skippedBlack)
                put("skipped_blur", skippedBlur)
                put("skipped_duplicate", skippedDuplicate)
            })

            put("teacher_ready", hasEnoughForTeacher())
        }

        try {
            // 원자적 교체 — PC 감시 스크립트가 반쯤 쓰인 meta.json을 읽지 않도록
            val tmp = File(dir, "meta.json.tmp")
            tmp.writeText(meta.toString(2))
            val target = File(dir, "meta.json")
            if (!tmp.renameTo(target)) {
                target.writeText(meta.toString(2))
                tmp.delete()
            }
        } catch (e: Exception) {
            Log.e(CaptureConfig.TAG, "meta.json 기록 실패: ${e.message}")
        }
    }

    /** 아무것도 못 건진 세션은 지운다 **/
    fun discardIfEmpty(): Boolean {
        if (savedFrames > 0) return false
        dir.deleteRecursively()
        return true
    }

    private fun rectJson(r: Rect) = JSONObject().apply {
        put("left", r.left); put("top", r.top); put("right", r.right); put("bottom", r.bottom)
        put("width", r.width()); put("height", r.height())
    }

    private fun round3(v: Double) = Math.round(v * 1000.0) / 1000.0

    // ==================================================================

    companion object {
        private val STAMP = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)

        fun rootDir(context: Context): File {
            val base = context.getExternalFilesDir(null) ?: context.filesDir
            return File(base, "captures").apply { mkdirs() }
        }

        fun open(context: Context, title: String?, channel: String?, mode: String?, videoEpoch: Long): VideoSession {
            val root = rootDir(context)
            enforceQuota(root)

            val name = buildString {
                append(STAMP.format(Date()))
                append('_')
                append(mode ?: "unknown")
                val label = listOfNotNull(channel, title).joinToString("_")
                if (label.isNotBlank()) {
                    append('_')
                    append(sanitize(label))
                }
            }.take(120)

            var dir = File(root, name)
            var n = 1
            while (dir.exists()) dir = File(root, "${name}_${n++}")
            dir.mkdirs()
            return VideoSession(dir, System.currentTimeMillis(), title, channel, mode, videoEpoch)
        }

        private fun sanitize(s: String): String =
            s.replace(Regex("[^\\p{L}\\p{N}._-]+"), "_").trim('_').take(60)

        /** 세션 수 / 총 용량 상한을 넘으면 오래된 세션부터 삭제 **/
        fun enforceQuota(root: File) {
            val sessions = root.listFiles { f -> f.isDirectory }?.sortedBy { it.lastModified() }
                ?: return

            val excess = sessions.size - CaptureConfig.MAX_SESSIONS_KEPT + 1
            if (excess > 0) sessions.take(excess).forEach { it.deleteRecursively() }

            val remaining = root.listFiles { f -> f.isDirectory }?.sortedBy { it.lastModified() }
                ?: return
            var totalMb = remaining.sumOf { dirSizeBytes(it) } / (1024 * 1024)
            var i = 0
            while (totalMb > CaptureConfig.MAX_TOTAL_STORAGE_MB && i < remaining.size) {
                totalMb -= dirSizeBytes(remaining[i]) / (1024 * 1024)
                remaining[i].deleteRecursively()
                i++
            }
        }

        fun dirSizeBytes(dir: File): Long =
            dir.walkTopDown().filter { it.isFile }.sumOf { it.length() }
    }
}
