package com.example.myapplication.capture

import android.content.ContentValues
import android.content.Context
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import java.io.File
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
    수집한 세션 폴더를 ZIP 한 개로 묶어 Download 폴더에 내보낸다.

    내보낸 파일은 PC에서
      1) USB/클라우드로 옮긴 뒤 압축 해제
      2) python scripts/run_capture_dir.py <세션폴더>
    로 교사 모델에 바로 태울 수 있다.

    adb를 쓸 수 있으면 내보내기 없이도 아래 경로에서 그대로 꺼낼 수 있다:
      adb pull /sdcard/Android/data/com.example.myapplication/files/captures
**/
object DatasetExporter {

    private val STAMP = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)

    /** 전체 세션을 ZIP으로 내보낸다. 반환값은 사용자에게 보여줄 상태 문자열. **/
    fun exportAll(context: Context): String {
        val root = VideoSession.rootDir(context)
        val sessions = root.listFiles { f -> f.isDirectory }
            ?.filter { File(it, "meta.json").exists() }
            ?.sortedBy { it.name }
            ?: emptyList()

        if (sessions.isEmpty()) return "내보낼 세션이 없습니다"

        val fileName = "deepfake_frames_${STAMP.format(Date())}.zip"

        return try {
            val bytes = openOutput(context, fileName).use { out ->
                ZipOutputStream(out.buffered()).use { zip ->
                    var total = 0L
                    for (session in sessions) {
                        total += addDirToZip(zip, session, session.name)
                    }
                    total
                }
            }
            val mb = bytes / (1024.0 * 1024.0)
            "내보내기 완료: Download/$fileName (세션 ${sessions.size}개, %.1fMB)".format(mb)
        } catch (t: Throwable) {
            Log.e(CaptureConfig.TAG, "내보내기 실패: ${t.message}", t)
            "내보내기 실패: ${t.message}"
        }
    }

    private fun openOutput(context: Context, fileName: String): OutputStream {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, fileName)
                put(MediaStore.Downloads.MIME_TYPE, "application/zip")
                put(MediaStore.Downloads.IS_PENDING, 0)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("Download 폴더에 파일을 만들 수 없음")
            return resolver.openOutputStream(uri)
                ?: throw IllegalStateException("출력 스트림을 열 수 없음")
        }

        @Suppress("DEPRECATION")
        val downloads = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
        downloads.mkdirs()
        return File(downloads, fileName).outputStream()
    }

    private fun addDirToZip(zip: ZipOutputStream, dir: File, prefix: String): Long {
        var written = 0L
        dir.walkTopDown().filter { it.isFile }.forEach { file ->
            val entryName = prefix + "/" + file.relativeTo(dir).path.replace(File.separatorChar, '/')
            zip.putNextEntry(ZipEntry(entryName))
            file.inputStream().use { input -> written += input.copyTo(zip) }
            zip.closeEntry()
        }
        return written
    }

    /** UI 표시용 요약 **/
    fun summarize(context: Context): String {
        val root = VideoSession.rootDir(context)
        val sessions = root.listFiles { f -> f.isDirectory } ?: return "수집된 세션 없음"
        if (sessions.isEmpty()) return "수집된 세션 없음"
        val frames = sessions.sumOf { s ->
            File(s, "frames").listFiles()?.size ?: 0
        }
        val mb = sessions.sumOf { VideoSession.dirSizeBytes(it) } / (1024.0 * 1024.0)
        return "세션 ${sessions.size}개 · 프레임 ${frames}장 · %.1fMB".format(mb)
    }
}
