package com.fgmtk.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.concurrent.thread
import kotlin.math.roundToInt

class ZygiskFpsOverlayService : Service() {

    companion object {
        private const val CHANNEL_ID = "fgmtk_zygisk_hud"
        private const val NOTIF_ID = 4202
        const val PREFS_NAME = "fgmtk_overlay_prefs"
        const val KEY_SHOW_RES_SCALE = "show_res_scale"
        const val ACTION_REFRESH_PREFS = "com.fgmtk.app.REFRESH_OVERLAY_PREFS"
        @Volatile
        var isRunning: Boolean = false
            private set
    }

    private lateinit var wm: WindowManager
    private var rootView: LinearLayout? = null
    private var lineTop: TextView? = null
    private var lineBot: TextView? = null
    private var lineRes: TextView? = null
    private var dotView: View? = null
    @Volatile private var showResScale: Boolean = true
    private var lp: WindowManager.LayoutParams? = null

    private val mainHandler = Handler(Looper.getMainLooper())
    @Volatile private var activeLoop = true
    @Volatile private var logProc: Process? = null
    @Volatile private var lastPacketMs = 0L

    private val idleChecker = object : Runnable {
        override fun run() {
            if (!activeLoop) return
            val now = System.currentTimeMillis()
            if (lastPacketMs == 0L || now - lastPacketMs > 2500L) {
                setIdleState()
            }
            mainHandler.postDelayed(this, 1000L)
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun loadOverlayPrefs() {
        showResScale = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getBoolean(KEY_SHOW_RES_SCALE, true)
    }

    override fun onCreate() {
        super.onCreate()
        isRunning = true
        loadOverlayPrefs()
        wm = getSystemService(WINDOW_SERVICE) as WindowManager
        startForegroundNotif()
        createOverlayPill()
        mainHandler.postDelayed(idleChecker, 1000L)
        startLogcatReader()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        loadOverlayPrefs()
        mainHandler.post {
            lineRes?.visibility = if (showResScale) View.VISIBLE else View.GONE
        }
        return START_STICKY
    }

    override fun onDestroy() {
        isRunning = false
        activeLoop = false
        mainHandler.removeCallbacksAndMessages(null)
        try { logProc?.destroyForcibly() } catch (_: Exception) {}
        logProc = null
        rootView?.let {
            try { wm.removeView(it) } catch (_: Exception) {}
        }
        rootView = null
        super.onDestroy()
    }

    private fun dp(v: Float): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, resources.displayMetrics).roundToInt()

    private fun startForegroundNotif() {
        val nm = getSystemService(NotificationManager::class.java)
        val ch = NotificationChannel(CHANNEL_ID, "FG-MTK Live FPS Monitor", NotificationManager.IMPORTANCE_LOW)
        ch.setShowBadge(false)
        nm.createNotificationChannel(ch)
        val notif = Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("FG-MTK FPS Monitor")
            .setContentText("Monitoring ReZygisk in-process frame generation")
            .setSmallIcon(android.R.drawable.ic_media_play)
            .setOngoing(true)
            .build()
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }

    private fun createOverlayPill() {
        val bg = GradientDrawable().apply {
            setColor(Color.argb(218, 16, 18, 24))
            cornerRadius = dp(12f).toFloat()
            setStroke(dp(1f), Color.argb(90, 96, 165, 250))
        }

        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = bg
            setPadding(dp(10f), dp(6f), dp(10f), dp(6f))
        }

        val headerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val dot = View(this).apply {
            val d = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(Color.parseColor("#8E8E93"))
            }
            background = d
            layoutParams = LinearLayout.LayoutParams(dp(7f), dp(7f)).apply {
                rightMargin = dp(6f)
            }
        }
        dotView = dot

        val topTv = TextView(this).apply {
            text = "FG-MTK · IDLE"
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            typeface = Typeface.MONOSPACE
            setTypeface(typeface, Typeface.BOLD)
        }
        lineTop = topTv

        headerRow.addView(dot)
        headerRow.addView(topTv)

        val botTv = TextView(this).apply {
            text = "Waiting for hooked Vulkan/GL app"
            setTextColor(Color.parseColor("#A1A8B8"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
            typeface = Typeface.MONOSPACE
        }
        lineBot = botTv

        val resTv = TextView(this).apply {
            text = "RES · Waiting for swapchain"
            setTextColor(Color.parseColor("#7DD3FC"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 9.5f)
            typeface = Typeface.MONOSPACE
            visibility = if (showResScale) View.VISIBLE else View.GONE
        }
        lineRes = resTv

        container.addView(headerRow)
        container.addView(botTv)
        container.addView(resTv)

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = dp(12f)
            y = dp(48f)
        }
        lp = params

        var startX = 0
        var startY = 0
        var touchX = 0f
        var touchY = 0f
        container.setOnTouchListener { _, ev ->
            when (ev.action) {
                MotionEvent.ACTION_DOWN -> {
                    startX = params.x
                    startY = params.y
                    touchX = ev.rawX
                    touchY = ev.rawY
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    params.x = startX + (ev.rawX - touchX).roundToInt()
                    params.y = startY + (ev.rawY - touchY).roundToInt()
                    try { wm.updateViewLayout(container, params) } catch (_: Exception) {}
                    true
                }
                else -> false
            }
        }

        rootView = container
        wm.addView(container, params)
    }

    private fun setDotColor(hex: String) {
        (dotView?.background as? GradientDrawable)?.setColor(Color.parseColor(hex))
    }

    private fun setIdleState() {
        setDotColor("#8E8E93")
        lineTop?.text = "FG-MTK · IDLE"
        lineBot?.text = "Waiting for hooked Vulkan/GL app"
        lineRes?.text = "RES · Waiting for swapchain"
    }

    private fun buildResQualityLine(inRes: String, outRes: String, upTag: String): String {
        if (outRes.isEmpty()) return ""
        val effIn = if (inRes.isNotEmpty()) inRes else outRes
        val inParts = effIn.split('x')
        val outParts = outRes.split('x')
        val inW = inParts.getOrNull(0)?.toIntOrNull() ?: 0
        val outW = outParts.getOrNull(0)?.toIntOrNull() ?: 0
        val ratio = if (inW > 0 && outW > 0) outW.toFloat() / inW.toFloat() else 1f
        val qual = when {
            ratio >= 2.40f -> "Ultra Perf"
            ratio >= 1.85f -> "Performance"
            ratio >= 1.55f -> "Balanced"
            ratio >= 1.30f -> "Quality"
            ratio > 1.04f  -> "Ultra Quality"
            else           -> "Native"
        }
        val upLabel = when {
            upTag.equals("fsr4lite", ignoreCase = true) || upTag.equals("FSR4", ignoreCase = true) -> "FSR 4.1 Lite"
            upTag.equals("sgsr1", ignoreCase = true) -> "SGSR1"
            upTag.equals("off", ignoreCase = true) -> if (ratio > 1.04f) "Scale" else "Native"
            else -> upTag
        }
        val suffix = if (upLabel == "Native") "Native" else "$upLabel ($qual)"
        return "$effIn --> ${outRes}p · $suffix"
    }

    private fun applyStatLine(raw: String) {
        val map = HashMap<String, String>()
        for (tok in raw.trim().split(Regex("\\s+"))) {
            val eq = tok.indexOf('=')
            if (eq > 0 && eq < tok.length - 1) {
                map[tok.substring(0, eq)] = tok.substring(eq + 1)
            }
        }
        val api = map["api"] ?: return
        val base = map["base"]?.toFloatOrNull() ?: 0f
        val gen = map["gen"]?.toFloatOrNull() ?: 0f
        val out = map["out"]?.toFloatOrNull() ?: (base + gen)
        val target = map["target"]?.toFloatOrNull() ?: 120f
        val rawRes = map["res"] ?: ""
        val inRes = map["inres"] ?: ""
        val upTag = map["up"] ?: "off"
        val res = when {
            rawRes.isEmpty() -> ""
            upTag != "off" && inRes.isNotEmpty() && inRes != rawRes -> "$inRes->$rawRes $upTag"
            upTag != "off" -> "$rawRes $upTag(1x)"
            else -> rawRes
        }
        val eng = map["eng"] ?: "NPU"
        val ms = map["ms"]?.toFloatOrNull() ?: 0f
        val why = map["why"] ?: ""
        val active = (map["active"] == "1") && gen >= 1f

        val apiTag = when {
            api.equals("Vulkan", ignoreCase = true) -> "VK"
            api.contains("GL", ignoreCase = true) -> "GLES"
            else -> api
        }
        lastPacketMs = System.currentTimeMillis()
        mainHandler.post {
            if (!activeLoop) return@post
            setDotColor(if (active) "#30D158" else "#FF9F0A")
            lineTop?.text = String.format(
                "%s · %.0f -> %.0f FPS (+%.0f)",
                apiTag, base, out, gen
            )
            val stateStr = if (active) {
                if (ms > 0.05f) String.format("%s %.1fms", eng, ms) else "$eng ON"
            } else {
                if (why.isNotEmpty() && why != "ok") "BYPASS:$why" else "BYPASS"
            }
            val showScale = showResScale
            lineBot?.text = String.format(
                "%s · T%.0f%s",
                stateStr, target, if (!showScale && res.isNotEmpty()) " · $res" else ""
            )
            val resLine = buildResQualityLine(inRes, rawRes, upTag)
            if (showScale && resLine.isNotEmpty()) {
                lineRes?.visibility = View.VISIBLE
                lineRes?.text = resLine
            } else {
                lineRes?.visibility = View.GONE
            }
        }
    }

    private fun startLogcatReader() {
        thread(name = "fgmtk-stat-reader") {
            while (activeLoop) {
                try {
                    val p = ProcessBuilder("su", "-c", "logcat -T 1 -v raw -s FGMTK_STAT")
                        .redirectErrorStream(true)
                        .start()
                    logProc = p
                    p.inputStream.bufferedReader().useLines { lines ->
                        for (ln in lines) {
                            if (!activeLoop) break
                            if (ln.contains("api=") && ln.contains("base=")) {
                                applyStatLine(ln)
                            }
                        }
                    }
                    p.waitFor()
                } catch (_: Exception) {
                }
                if (activeLoop) {
                    try { Thread.sleep(1000L) } catch (_: InterruptedException) {}
                }
            }
        }
    }
}
