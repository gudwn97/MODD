package com.example.myapplication

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.text.TextUtils
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import com.example.myapplication.capture.CaptureConfig
import com.example.myapplication.capture.DatasetExporter
import com.example.myapplication.capture.VideoSession
import com.example.myapplication.detect.VerdictOverlay

/**
    탐지, 수집 제어판.
    이 앱이 동작하려면 세 가지가 모두 켜져 있어야 한다.
    1. 접근성 서비스   — 플레이어 영역 좌표 파악, 판정 오버레이 표시
    2. 알림 접근 권한  — MediaSession으로 재생 상태, 영상 전환 감지
    3. 화면 캡처 권한  — MediaProjection (실행할 때마다 동의 필요)
    여기서 각각의 현재 상태를 보여주고 설정 화면으로 바로 보낸다.
**/
class MainActivity : AppCompatActivity() {

    private lateinit var statusView: TextView
    private lateinit var detectButton: Button
    private lateinit var collectButton: Button
    private var pendingDetect = false
    private val handler = Handler(Looper.getMainLooper())

    private val captureResultLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode == RESULT_OK && result.data != null) {
            val intent = Intent(this, FrameStorageService::class.java).apply {
                action = FrameStorageService.ACTION_START
                putExtra(FrameStorageService.EXTRA_DETECT, pendingDetect)
                putExtra("RESULT_CODE", result.resultCode)
                putExtra("RESULT_DATA", result.data)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                startForegroundService(intent)
            } else {
                startService(intent)
            }
            toast(
                (if (pendingDetect) "탐지를" else "수집을") +
                    " 시작했습니다. 유튜브로 이동해 영상을 재생하세요."
            )
        } else {
            Log.e(CaptureConfig.TAG, "화면 캡처 권한이 거부되었습니다")
            toast("화면 캡처 권한이 필요합니다")
        }
        refreshStatus()
    }

    // ==================================================================

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(buildUi())
        requestNotificationPermission()
    }

    override fun onResume() {
        super.onResume()
        handler.post(statusTicker)
    }

    override fun onPause() {
        handler.removeCallbacks(statusTicker)
        super.onPause()
    }

    private val statusTicker = object : Runnable {
        override fun run() {
            refreshStatus()
            handler.postDelayed(this, 1000)
        }
    }

    // ==================================================================

    private fun buildUi(): ViewGroup {
        val pad = dp(20)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }

        root.addView(TextView(this).apply {
            text = "딥페이크 실시간 탐지기"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f)
            setTypeface(typeface, android.graphics.Typeface.BOLD)
        })

        root.addView(TextView(this).apply {
            text = "유튜브 일반 영상과 쇼츠를 재생하면 얼굴을 분석해 " +
                    "AI 생성 여부를 플레이어 위에 작게 표시합니다. " +
                    "수집 모드는 교사 모델 입력용 원본 프레임을 저장합니다."
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setPadding(0, dp(6), 0, dp(16))
        })

        statusView = TextView(this).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setBackgroundColor(Color.parseColor("#11000000"))
            setPadding(dp(12), dp(12), dp(12), dp(12))
            setTextIsSelectable(true)
        }
        root.addView(statusView)

        root.addView(spacer())

        root.addView(button("1. 접근성 서비스 설정") {
            openSettings(Settings.ACTION_ACCESSIBILITY_SETTINGS)
        })
        root.addView(button("2. 알림 접근 권한 설정") {
            openSettings("android.settings.ACTION_NOTIFICATION_LISTENER_SETTINGS")
        })

        root.addView(spacer())

        detectButton = button(DETECT_LABEL) { toggleCapture(detect = true) }
        root.addView(detectButton)

        collectButton = button(COLLECT_LABEL) { toggleCapture(detect = false) }
        root.addView(collectButton)

        root.addView(button("수집 데이터 ZIP으로 내보내기") {
            if (FrameStorageService.isRunning) {
                startService(
                    Intent(this, FrameStorageService::class.java)
                        .setAction(FrameStorageService.ACTION_EXPORT)
                )
                toast("내보내는 중… 완료되면 알림에 표시됩니다")
            } else {
                Thread {
                    val msg = DatasetExporter.exportAll(this)
                    runOnUiThread { toast(msg) }
                }.start()
            }
        })

        val scroll = ScrollView(this)
        scroll.addView(root)
        return scroll
    }

    private fun toggleCapture(detect: Boolean) {
        if (FrameStorageService.isRunning) {
            startService(
                Intent(this, FrameStorageService::class.java)
                    .setAction(FrameStorageService.ACTION_STOP)
            )
            toast("중지했습니다")
        } else {
            pendingDetect = detect
            startCaptureProcess()
        }
    }

    private fun button(label: String, onClick: () -> Unit) = Button(this).apply {
        text = label
        isAllCaps = false
        gravity = Gravity.CENTER
        setOnClickListener { onClick() }
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) }
    }

    private fun spacer() = TextView(this).apply {
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(12)
        )
    }

    private fun dp(v: Int): Int =
        (v * resources.displayMetrics.density).toInt()

    // ==================================================================

    private fun refreshStatus() {
        val accessibility = isAccessibilityEnabled()
        val notifications = isNotificationAccessEnabled()
        val running = FrameStorageService.isRunning

        val detecting = running && FrameStorageService.isDetecting
        val collecting = running && !detecting
        detectButton.text = if (detecting) "탐지 중지" else DETECT_LABEL
        detectButton.isEnabled = !collecting
        collectButton.text = if (collecting) "수집 중지" else COLLECT_LABEL
        collectButton.isEnabled = !detecting

        statusView.text = buildString {
            append(mark(accessibility)).append(" 접근성 서비스\n")
            append(mark(notifications)).append(" 알림 접근 권한\n")
            append(mark(running)).append(" 캡처 서비스")
            if (detecting) append(" (탐지 모드)")
            if (collecting) append(" (수집 모드 — 판정 표시 없음)")
            append("\n\n")

            append("상태: ").append(FrameStorageService.lastStatusLine).append('\n')
            if (detecting) append("판정: ").append(VerdictOverlay.statusLine).append('\n')
            append("모드: ").append(SharedContext.currentVideoMode ?: "-")
            if (SharedContext.isFullscreen) append(" (전체화면)")
            append('\n')
            append("영상: ").append(SharedContext.videoTitle ?: "-").append('\n')
            append("채널: ").append(SharedContext.videoChannel ?: "-").append('\n')
            append("플레이어: ").append(SharedContext.youtubePlayerBounds?.toShortString() ?: "-").append('\n')
            append("영상영역: ").append(SharedContext.contentBounds?.toShortString() ?: "-").append("\n\n")

            append(DatasetExporter.summarize(this@MainActivity)).append('\n')
            append("저장 위치: ").append(VideoSession.rootDir(this@MainActivity).absolutePath)
        }
    }

    private fun mark(on: Boolean) = if (on) "[O]" else "[ ]"

    private fun isAccessibilityEnabled(): Boolean {
        val expected = "$packageName/${YouTubeAccessibilityService::class.java.name}"
        val enabled = Settings.Secure.getString(
            contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES
        ) ?: return false
        val splitter = TextUtils.SimpleStringSplitter(':')
        splitter.setString(enabled)
        while (splitter.hasNext()) {
            if (splitter.next().equals(expected, ignoreCase = true)) return true
        }
        return false
    }

    private fun isNotificationAccessEnabled(): Boolean {
        val enabled = Settings.Secure.getString(
            contentResolver, "enabled_notification_listeners"
        ) ?: return false
        return enabled.contains(packageName)
    }

    // ==================================================================

    private fun startCaptureProcess() {
        val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        captureResultLauncher.launch(manager.createScreenCaptureIntent())
    }

    private fun requestNotificationPermission() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ActivityCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
            != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(
                this, arrayOf(Manifest.permission.POST_NOTIFICATIONS), 101
            )
        }
    }

    private fun openSettings(action: String) {
        try {
            startActivity(Intent(action).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        } catch (t: Throwable) {
            toast("설정 화면을 열 수 없습니다: ${t.message}")
        }
    }

    private fun toast(msg: String) =
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    private companion object {
        const val DETECT_LABEL = "3. 실시간 탐지 시작 (화면 캡처 권한)"
        const val COLLECT_LABEL = "프레임 수집 시작 (데이터셋용)"
    }
}
