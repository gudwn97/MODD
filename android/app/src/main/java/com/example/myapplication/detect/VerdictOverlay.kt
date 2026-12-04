package com.example.myapplication.detect

import android.accessibilityservice.AccessibilityService
import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.TextView
import com.example.myapplication.SharedContext
import com.example.myapplication.capture.CaptureConfig
import java.util.Locale

/**
    플레이어 위쪽 가운데에 판정 결과를 작게 띄운다.

    접근성 서비스의 오버레이 창을 쓰므로 "다른 앱 위에 표시" 권한이 필요 없고
    터치는 그대로 유튜브로 전달된다.

    오버레이도 화면 캡처에 함께 찍힌다. 캡처 서비스는 [screenRect]에 걸친 얼굴을
    분석에서 제외해 글씨가 모델 입력에 섞이지 않게 한다.
**/
object VerdictOverlay {

    private val main = Handler(Looper.getMainLooper())
    private val renderTask = Runnable { render() }

    private var service: AccessibilityService? = null
    private var view: TextView? = null
    private var shownText: String? = null
    private var shownColor = 0
    private var shownX = Int.MIN_VALUE
    private var shownY = Int.MIN_VALUE

    @Volatile private var active = false
    @Volatile private var verdict: Verdict? = null
    @Volatile private var failure: String? = null

    /** 지금 화면에 떠 있는 오버레이 영역(화면 좌표). 떠 있지 않으면 null **/
    @Volatile
    var screenRect: Rect? = null
        private set

    /** 메인 화면 표시용 **/
    val statusLine: String
        get() = failure ?: verdict?.let { label(it) } ?: "-"

    fun attach(service: AccessibilityService) {
        this.service = service
        refresh()
    }

    fun detach() {
        main.removeCallbacks(renderTask)
        removeView()
        service = null
    }

    /** 탐지가 켜져 있는 동안에만 오버레이를 띄운다. **/
    fun setActive(active: Boolean) {
        this.active = active
        if (!active) {
            verdict = null
            failure = null
        }
        refresh()
    }

    fun show(verdict: Verdict) {
        failure = null
        this.verdict = verdict
        refresh()
    }

    fun showFailure(message: String) {
        failure = message
        refresh()
    }

    /** 어느 스레드에서든 호출할 수 있다. 플레이어 좌표가 바뀌었을 때도 호출한다. **/
    fun refresh() {
        main.removeCallbacks(renderTask)
        main.post(renderTask)
    }

    // ------------------------------------------------------------------

    private fun render() {
        val service = service
        val bounds = SharedContext.youtubePlayerBounds
        if (service == null || !active || bounds == null) {
            removeView()
            return
        }

        val current = verdict
        val text = failure ?: current?.let { label(it) } ?: "분석 중"
        val color = if (failure != null) COLOR_NEUTRAL else color(current?.state)

        val wm = service.getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val overlay = view ?: createView(service)
        if (text != shownText || color != shownColor) {
            overlay.text = text
            (overlay.background as GradientDrawable).setColor(color)
        }
        overlay.measure(View.MeasureSpec.UNSPECIFIED, View.MeasureSpec.UNSPECIFIED)

        val metrics = service.resources.displayMetrics
        val portrait = metrics.heightPixels >= metrics.widthPixels
        // 쇼츠는 플레이어가 상태바 밑까지 깔리므로 상태바(카메라 홀) 아래로 내린다.
        val safeTop = if (portrait) statusBarHeight(service) else 0
        val x = bounds.centerX() - overlay.measuredWidth / 2
        val y = maxOf(bounds.top, safeTop) + dp(service, MARGIN_TOP_DP)

        try {
            if (view == null) {
                wm.addView(overlay, layoutParams(x, y))
                view = overlay
            } else if (x != shownX || y != shownY) {
                wm.updateViewLayout(overlay, layoutParams(x, y))
            }
        } catch (t: Throwable) {
            Log.e(CaptureConfig.TAG, "오버레이 표시 실패: ${t.javaClass.simpleName} ${t.message}")
            removeView()
            return
        }

        shownText = text
        shownColor = color
        shownX = x
        shownY = y
        screenRect = Rect(x, y, x + overlay.measuredWidth, y + overlay.measuredHeight)
    }

    private fun removeView() {
        val overlay = view
        if (overlay != null) {
            try {
                (service?.getSystemService(Context.WINDOW_SERVICE) as? WindowManager)?.removeView(overlay)
            } catch (_: Throwable) { }
        }
        view = null
        shownText = null
        shownX = Int.MIN_VALUE
        shownY = Int.MIN_VALUE
        screenRect = null
    }

    private fun createView(context: Context) = TextView(context).apply {
        setTextColor(Color.WHITE)
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
        setTypeface(typeface, Typeface.BOLD)
        setSingleLine(true)
        setPadding(dp(context, 10), dp(context, 4), dp(context, 10), dp(context, 4))
        background = GradientDrawable().apply { cornerRadius = dp(context, 12).toFloat() }
        // 오버레이 갱신이 접근성 이벤트로 되돌아오지 않게 한다.
        importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    private fun layoutParams(x: Int, y: Int) = WindowManager.LayoutParams(
        WindowManager.LayoutParams.WRAP_CONTENT,
        WindowManager.LayoutParams.WRAP_CONTENT,
        WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
        WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
        PixelFormat.TRANSLUCENT
    ).apply {
        // 플레이어 좌표가 화면 절대 좌표이므로 상태바와 카메라 홀 영역까지 같은 기준으로 놓는다.
        gravity = Gravity.TOP or Gravity.START
        this.x = x
        this.y = y
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            fitInsetsTypes = 0
            layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
        } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
        }
    }

    // ------------------------------------------------------------------

    private const val MARGIN_TOP_DP = 6

    private val COLOR_NEUTRAL = Color.parseColor("#CC212121")
    private val COLOR_REAL = Color.parseColor("#E637474F")
    private val COLOR_FAKE = Color.parseColor("#E6C62828")

    private fun color(state: VerdictState?) = when (state) {
        VerdictState.FAKE -> COLOR_FAKE
        VerdictState.REAL -> COLOR_REAL
        else -> COLOR_NEUTRAL
    }

    private fun label(verdict: Verdict): String {
        val base = when (verdict.state) {
            VerdictState.ANALYZING -> "분석 중"
            VerdictState.NO_FACE -> "얼굴 없음"
            // 얼굴에서 합성 흔적을 못 찾았다는 뜻이지 실제 영상이라는 보증이 아니다.
            VerdictState.REAL -> "AI 미검출"
            VerdictState.FAKE -> "AI 의심"
            // RL 정책이 화질이 낮거나 점수가 애매해 판정을 보류한 경우
            VerdictState.UNCERTAIN -> "판단 어려움"
        }
        val score = verdict.score
        val judged = verdict.state == VerdictState.REAL || verdict.state == VerdictState.FAKE
        return if (DetectorConfig.SHOW_SCORE && judged && score != null) {
            "$base ${String.format(Locale.US, "%.2f", score)}"
        } else {
            base
        }
    }

    private fun dp(context: Context, value: Int): Int =
        (value * context.resources.displayMetrics.density).toInt()

    private fun statusBarHeight(context: Context): Int {
        val id = context.resources.getIdentifier("status_bar_height", "dimen", "android")
        return if (id > 0) context.resources.getDimensionPixelSize(id) else 0
    }
}
