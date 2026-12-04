package com.example.myapplication

import android.graphics.Rect
import android.view.accessibility.AccessibilityNodeInfo
import android.util.Log
import com.example.myapplication.capture.CaptureConfig

/**
    쇼츠 화면에서 영상 영역을 찾아낸다.
    탐색 순서
    1. 쇼츠 전용 인디케이터가 있는지 확인 (없으면 즉시 포기 — 홈 피드 오탐 방지)
    2. 쇼츠 플레이어 후보 ID로 직접 탐색
    3. ID가 모두 실패하면 트리를 훑어 세로형 영상 표면(SurfaceView/TextureView)을 찾는다

    설계 메모
    - recycle()은 호출하지 않는다 (API 33+ deprecated, 이중 recycle 크래시 원인).
    - 트리 순회는 깊이/노드 수 상한을 두어 최악의 경우에도 프레임을 잡아먹지 않게 한다.
**/
object ShortsAnalyzer {

    private const val YOUTUBE_PKG = "com.google.android.youtube"

    /** 쇼츠 전용 인디케이터 — 일반 영상 화면에는 존재하지 않아야 한다 **/
    private val SHORTS_INDICATOR_IDS = listOf(
        "$YOUTUBE_PKG:id/reel_recycler",
        "$YOUTUBE_PKG:id/reel_time_bar",
        "$YOUTUBE_PKG:id/reel_progress_bar"
    )

    /** 쇼츠 영상 영역 후보 (좁은 것부터 — reel_recycler는 최후의 폴백) **/
    private val SHORTS_PLAYER_IDS = listOf(
        "$YOUTUBE_PKG:id/reel_player_page_container",
        "$YOUTUBE_PKG:id/reel_watch_player",
        "$YOUTUBE_PKG:id/shorts_player_view",
        "$YOUTUBE_PKG:id/reel_recycler"
    )

    private const val MAX_NODES_VISITED = 600
    private const val MAX_DEPTH = 25

    /** 현재 페이지의 하단 영역만 읽어 추천 목록과 우측 반응 숫자를 제외한다. **/
    internal fun readIdentity(root: AccessibilityNodeInfo, player: Rect): ShortsIdentity? {
        val footers = safeFind(root, "$YOUTUBE_PKG:id/reel_player_footer_container")
            .filter { node ->
                if (!node.refresh()) return@filter false
                val rect = Rect()
                node.getBoundsInScreen(rect)
                node.isVisibleToUser && rect.width() > 0 && rect.height() > 0 &&
                    rect.top >= player.top && rect.bottom <= player.bottom && rect.width() >= player.width() * 0.8f
            }
        if (footers.size != 1) return null
        data class Label(val text: String, val bounds: Rect)
        val labels = mutableListOf<Label>()
        val queue = ArrayDeque<Pair<AccessibilityNodeInfo, Int>>()
        queue.add(footers.single() to 0)
        var visited = 0
        while (queue.isNotEmpty() && visited++ < MAX_NODES_VISITED) {
            val (node, depth) = queue.removeFirst()
            if (!node.refresh()) continue
            val rect = Rect()
            node.getBoundsInScreen(rect)
            if (node.isVisibleToUser && rect.width() > 0 && rect.height() > 0) {
                val text = (node.text?.takeIf { it.isNotBlank() } ?: node.contentDescription)?.toString()
                    ?.replace(Regex("[\\u200B-\\u200D\\uFEFF]"), "")?.trim()
                if (!text.isNullOrBlank()) labels.add(Label(text, rect))
            }
            if (depth < MAX_DEPTH) {
                for (i in 0 until node.childCount) node.getChild(i)?.let { queue.add(it to depth + 1) }
            }
        }
        val channel = labels.firstOrNull {
            it.text.startsWith("@") && !it.text.contains('\n') &&
                it.bounds.left < player.left + player.width() * 0.5f
        } ?: return null
        val title = labels.filter {
            it.bounds.top >= channel.bounds.bottom &&
                it.bounds.left < player.left + player.width() * 0.3f &&
                it.bounds.right <= player.left + player.width() * 0.9f &&
                it.bounds.width() > 0 && !it.text.startsWith("@")
        }.minByOrNull { it.bounds.top } ?: return null
        return ShortsIdentity(title.text, channel.text)
    }

    fun analyze(rootNode: AccessibilityNodeInfo?, screenWidth: Int, screenHeight: Int): Rect? {
        if (rootNode == null) return null

        // 1. 쇼츠 모드인지 먼저 확인
        if (!isShortsMode(rootNode)) return null

        // 2. ID 직접 탐색
        for (id in SHORTS_PLAYER_IDS) {
            val nodes = safeFind(rootNode, id).filter { it.refresh() && it.isVisibleToUser }
            for (node in nodes) {
                val bounds = Rect()
                node.getBoundsInScreen(bounds)
                if (id.endsWith("/reel_player_page_container") &&
                    (bounds.height() < screenHeight * 0.8f || bounds.top < 0 || bounds.bottom > screenHeight)
                ) continue
                if (isPlausibleShortsArea(bounds, screenWidth, screenHeight)) {
                    return bounds
                }
            }
            // 슬라이드 중 잘린 페이지를 전체 목록 영역으로 대체하면 두 영상이 섞인다.
            if (id.endsWith("/reel_player_page_container") && nodes.isNotEmpty()) return null
        }

        // 3. 트리 순회 폴백 — SurfaceView/TextureView만 영상 표면으로 인정
        val fallback = findVideoSurface(rootNode, screenHeight)
        if (fallback != null && CaptureConfig.VERBOSE) {
            Log.d(CaptureConfig.TAG, "쇼츠 폴백 탐색으로 영상 영역 확보: $fallback")
        }
        return fallback
    }

    private fun isShortsMode(root: AccessibilityNodeInfo): Boolean {
        for (id in SHORTS_INDICATOR_IDS) {
            if (safeFind(root, id).isNotEmpty()) return true
        }
        return false
    }

    /**
        쇼츠 영상 영역으로 볼 만한가.
         - 화면 높이의 50% 이상
         - 폭이 화면의 절반 이상
         - 세로형(높이/폭 > 1.0) — 쇼츠 플레이어는 항상 세로로 꽉 찬다
    **/
    private fun isPlausibleShortsArea(bounds: Rect, screenWidth: Int, screenHeight: Int): Boolean {
        if (bounds.width() <= 0 || bounds.height() <= 0) return false
        if (bounds.height() < screenHeight * 0.5f) return false
        if (bounds.width() < screenWidth * 0.5f) return false
        return bounds.height().toFloat() / bounds.width() > 1.0f
    }

    /** 트리를 BFS로 훑어 세로형 영상 표면을 찾는다 **/
    private fun findVideoSurface(root: AccessibilityNodeInfo, screenHeight: Int): Rect? {
        val queue = ArrayDeque<Pair<AccessibilityNodeInfo, Int>>()
        for (i in 0 until root.childCount) {
            root.getChild(i)?.let { queue.add(it to 1) }
        }

        var visited = 0
        while (queue.isNotEmpty() && visited < MAX_NODES_VISITED) {
            val (node, depth) = queue.removeFirst()
            visited++

            val className = node.className?.toString()?.substringAfterLast('.') ?: ""
            val isVideoSurface =
                className.contains("SurfaceView") || className.contains("TextureView")

            if (isVideoSurface && node.isVisibleToUser) {
                val bounds = Rect()
                node.getBoundsInScreen(bounds)
                if (bounds.width() > 0 &&
                    bounds.height() >= screenHeight * 0.70f &&
                    bounds.height().toFloat() / bounds.width() > 1.3f
                ) {
                    return bounds
                }
            }

            if (depth < MAX_DEPTH) {
                for (i in 0 until node.childCount) {
                    node.getChild(i)?.let { queue.add(it to depth + 1) }
                }
            }
        }
        return null
    }

    private fun safeFind(root: AccessibilityNodeInfo, id: String): List<AccessibilityNodeInfo> =
        try {
            root.findAccessibilityNodeInfosByViewId(id) ?: emptyList()
        } catch (t: Throwable) {
            emptyList()
        }
}
