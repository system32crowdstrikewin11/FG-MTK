package com.fgmtk.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.ColorSpace
import android.graphics.PixelFormat
import android.graphics.Paint
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.Rect
import android.graphics.Typeface
import android.hardware.HardwareBuffer
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.view.Gravity
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.WindowManager
import android.widget.TextView
import kotlin.math.max
import kotlin.math.min

class FgOverlayService : Service() {

    companion object {
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_DATA = "data"
        const val EXTRA_SHARPNESS = "sharpness"
        @Volatile var isRunning = false
        @Volatile var lastTelemetry = "Idle"
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val pipelineLock = Any()
    private val blitPaint = Paint(Paint.FILTER_BITMAP_FLAG).apply { xfermode = PorterDuffXfermode(PorterDuff.Mode.SRC) }

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var overlayView: SurfaceView? = null
    private var hudPill: TextView? = null
    private var windowManager: WindowManager? = null
    private var workerThread: HandlerThread? = null
    private var workerHandler: Handler? = null

    private var daemonHandle: Long = 0L
    private var outHwBufs: Array<HardwareBuffer>? = null
    private var outRingIdx = 0
    private var prevImage: Image? = null
    private var sharpness = 0.0f

    private var curCapW = 0
    private var curCapH = 0
    private var curSurfW = 0
    private var curSurfH = 0

    private var lastFrameNs = 0L
    private var fpsWindowStartNs = 0L
    private var inFramesInWindow = 0
    private var outFramesInWindow = 0

    override fun onBind(intent: Intent?): IBinder? = null

    private fun setUntrustedTouchBypass(enable: Boolean, blocking: Boolean = true) {
        val cmd = if (enable) {
            "settings put global block_untrusted_touches 0; settings put global maximum_obscuring_opacity_for_touch 1.0"
        } else {
            "settings delete global block_untrusted_touches; settings delete global maximum_obscuring_opacity_for_touch"
        }
        try {
            val proc = Runtime.getRuntime().exec(arrayOf("su", "-c", cmd))
            if (blocking) proc.waitFor()
        } catch (_: Exception) {}
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        startForegroundNotification()
        if (intent == null) return START_NOT_STICKY

        val resultCode = intent.getIntExtra(EXTRA_RESULT_CODE, 0)
        @Suppress("DEPRECATION")
        val data = intent.getParcelableExtra<Intent>(EXTRA_DATA) ?: return START_NOT_STICKY
        sharpness = intent.getFloatExtra(EXTRA_SHARPNESS, 0.0f)

        windowManager = getSystemService(WindowManager::class.java)
        workerThread = HandlerThread("FgMtkPipeline").apply { start() }
        workerHandler = Handler(workerThread!!.looper)

        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val mp = mpm.getMediaProjection(resultCode, data) ?: run {
            stopSelf()
            return START_NOT_STICKY
        }
        mediaProjection = mp
        mp.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                stopSelf()
            }
        }, workerHandler)

        isRunning = true
        showHudPill("FG-MTK | Connecting MDLA 5.0...")

        workerHandler?.post {
            setUntrustedTouchBypass(enable = true, blocking = true)
            val (handle, msg) = FgNative.deployAndConnect(this)
            if (handle == 0L) {
                setUntrustedTouchBypass(enable = false, blocking = false)
                lastTelemetry = msg
                updateHud("FG-MTK ERR | $msg", Color.parseColor("#CC7A1C1C"))
                mainHandler.postDelayed({ stopSelf() }, 2500)
                return@post
            }
            synchronized(pipelineLock) {
                daemonHandle = handle
            }
            lastTelemetry = msg
            updateHud("FG-MTK | MDLA Connected, awaiting frames...", Color.parseColor("#CC1E3A5F"))
            mainHandler.post { attachOverlaySurface(mp) }
        }
        return START_NOT_STICKY
    }

    private fun startForegroundNotification() {
        val chId = "fgmtk_live"
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(chId, "FG-MTK Engine", NotificationManager.IMPORTANCE_LOW))
        val notif = Notification.Builder(this, chId)
            .setContentTitle("FG-MTK Active (MDLA 5.0)")
            .setContentText("Zero-copy 120Hz frame generation running")
            .setSmallIcon(android.R.drawable.ic_media_play)
            .build()
        startForeground(101, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
    }

    private fun showHudPill(initialText: String) {
        val wm = windowManager ?: return
        val tv = TextView(this).apply {
            text = initialText
            textSize = 11f
            setTextColor(Color.WHITE)
            typeface = Typeface.MONOSPACE
            setBackgroundColor(Color.parseColor("#CC14532D"))
            setPadding(18, 6, 18, 6)
        }
        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
            y = 12
        }
        wm.addView(tv, lp)
        hudPill = tv
    }

    private fun updateHud(text: String, bgColor: Int = Color.parseColor("#CC14532D")) {
        mainHandler.post {
            hudPill?.let {
                it.text = text
                it.setBackgroundColor(bgColor)
            }
        }
    }

    private fun attachOverlaySurface(mp: MediaProjection) {
        val wm = windowManager ?: return
        val sv = SurfaceView(this)
        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS or
                WindowManager.LayoutParams.FLAG_HARDWARE_ACCELERATED,
            PixelFormat.OPAQUE
        ).apply {
            preferredRefreshRate = 120f
            layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
        }

        sv.holder.setFormat(PixelFormat.OPAQUE)
        sv.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {}
            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                if (width <= 0 || height <= 0) return
                workerHandler?.post { reconfigurePipeline(mp, holder, width, height) }
            }
            override fun surfaceDestroyed(holder: SurfaceHolder) {}
        })

        wm.addView(sv, lp)
        overlayView = sv
        hudPill?.let { pill ->
            val pillLp = pill.layoutParams
            wm.removeView(pill)
            wm.addView(pill, pillLp)
        }
    }

    private fun reconfigurePipeline(mp: MediaProjection, holder: SurfaceHolder, surfW: Int, surfH: Int) {
        synchronized(pipelineLock) {
            if (daemonHandle == 0L) return

            val maxDim = 1920
            val scale = if (max(surfW, surfH) > maxDim) maxDim.toFloat() / max(surfW, surfH) else 1.0f
            val capW = max(64, ((surfW * scale).toInt() / 8) * 8)
            val capH = max(64, ((surfH * scale).toInt() / 8) * 8)

            curSurfW = surfW
            curSurfH = surfH
            if (capW == curCapW && capH == curCapH && imageReader != null) return
            curCapW = capW
            curCapH = capH

            prevImage?.close()
            prevImage = null
            imageReader?.close()
            imageReader = null
            outHwBufs?.forEach { it.close() }
            outHwBufs = null
            outRingIdx = 0

            val initRes = FgNative.nativeInitSession(daemonHandle, capW, capH, capW, capH)
            if (initRes[0] != 0f) {
                lastTelemetry = "MDLA init failed for ${capW}x${capH}"
                updateHud("FG-MTK ERR | MDLA init failed", Color.parseColor("#CC7A1C1C"))
                return
            }

            // Triple-buffer output ring so SurfaceFlinger never reads a buffer being written by Vulkan
            val ring = Array(3) {
                HardwareBuffer.create(
                    capW, capH, HardwareBuffer.RGBA_8888, 1,
                    HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or HardwareBuffer.USAGE_GPU_COLOR_OUTPUT
                )
            }
            outHwBufs = ring

            val reader = ImageReader.newInstance(
                capW, capH, PixelFormat.RGBA_8888, 4,
                HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE
            )
            imageReader = reader
            val srgb = ColorSpace.get(ColorSpace.Named.SRGB)
            val dpi = resources.displayMetrics.densityDpi

            fpsWindowStartNs = System.nanoTime()
            inFramesInWindow = 0
            outFramesInWindow = 0
            lastFrameNs = 0L

            reader.setOnImageAvailableListener({ r ->
                onCapturedFrame(r, holder, srgb)
            }, workerHandler)

            val vd = virtualDisplay
            if (vd == null) {
                virtualDisplay = mp.createVirtualDisplay(
                    "FGMTK_Capture", capW, capH, dpi,
                    DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                    reader.surface, null, workerHandler
                )
            } else {
                vd.resize(capW, capH, dpi)
                vd.surface = reader.surface
            }

            lastTelemetry = "Active ${capW}x${capH} | MDLA load ${"%.1f".format(initRes[1])}ms | Fences=${if (initRes[2] > 0f) "ON" else "OFF"}"
            updateHud("FG-MTK LIVE | ${capW}x${capH} | Fences:${if (initRes[2] > 0f) "ON" else "OFF"}")
        }
    }

    private fun onCapturedFrame(reader: ImageReader, holder: SurfaceHolder, srgb: ColorSpace) {
        synchronized(pipelineLock) {
            if (daemonHandle == 0L || reader != imageReader) return
            val ring = outHwBufs ?: return
            val currImg = try { reader.acquireLatestImage() } catch (_: Exception) { null } ?: return
            val nowNs = System.nanoTime()

            val prev = prevImage
            if (prev == null) {
                prevImage = currImg
                lastFrameNs = nowNs
                return
            }

            val dtMs = if (lastFrameNs > 0L) (nowNs - lastFrameNs) / 1_000_000.0 else 16.6
            lastFrameNs = nowNs

            val b0 = prev.hardwareBuffer
            val b1 = currImg.hardwareBuffer
            val surface = holder.surface

            try {
                if (b0 != null && b1 != null && surface.isValid) {
                    val outBuf = ring[outRingIdx]
                    outRingIdx = (outRingIdx + 1) % ring.size

                    val res = FgNative.nativeStepBuffers(daemonHandle, b0, b1, outBuf, sharpness, false)
                    if (res[0] == 0f) {
                        val dstRect = Rect(0, 0, curSurfW, curSurfH)
                        drawHwBuffer(surface, outBuf, srgb, dstRect)
                        outFramesInWindow++

                        val synthMs = res[1].toDouble()
                        val targetHalfMs = min(14.0, max(2.0, dtMs * 0.5))
                        val sleepMs = (targetHalfMs - synthMs).toLong()
                        if (sleepMs in 1..12) {
                            try { Thread.sleep(sleepMs) } catch (_: InterruptedException) {}
                        }
                        drawHwBuffer(surface, b1, srgb, dstRect)
                        outFramesInWindow++
                        inFramesInWindow++

                    val winSec = (System.nanoTime() - fpsWindowStartNs) / 1_000_000_000.0
                    if (winSec >= 0.5) {
                        val inFps = (inFramesInWindow / winSec).toInt()
                        val outFps = (outFramesInWindow / winSec).toInt()
                        val fencesStr = if (res[2] > 0f) "ON" else "OFF"
                        val hud = "FG-MTK LIVE | ${curCapW}x${curCapH} | ${inFps}->${outFps} FPS | ${"%.2f".format(synthMs)}ms | F:$fencesStr"
                        lastTelemetry = hud
                        updateHud(hud)
                        fpsWindowStartNs = System.nanoTime()
                        inFramesInWindow = 0
                        outFramesInWindow = 0
                    }
                }
                }
            } finally {
                b0?.close()
                b1?.close()
            }
            prev.close()
            prevImage = currImg
        }
    }

    private fun drawHwBuffer(surface: android.view.Surface, buf: HardwareBuffer, cs: ColorSpace, dstRect: Rect) {
        val bmp = Bitmap.wrapHardwareBuffer(buf, cs) ?: return
        val canvas = surface.lockHardwareCanvas()
        try {
            canvas.drawBitmap(bmp, null, dstRect, blitPaint)
        } finally {
            surface.unlockCanvasAndPost(canvas)
        }
    }

    override fun onDestroy() {
        isRunning = false
        setUntrustedTouchBypass(enable = false, blocking = false)
        synchronized(pipelineLock) {
            virtualDisplay?.release()
            virtualDisplay = null
            imageReader?.close()
            imageReader = null
            prevImage?.close()
            prevImage = null
            outHwBufs?.forEach { it.close() }
            outHwBufs = null
            mediaProjection?.stop()
            mediaProjection = null
            if (daemonHandle != 0L) {
                FgNative.nativeStopAndClose(daemonHandle)
                daemonHandle = 0L
            }
        }
        mainHandler.post {
            overlayView?.let { try { windowManager?.removeView(it) } catch (_: Exception) {} }
            hudPill?.let { try { windowManager?.removeView(it) } catch (_: Exception) {} }
            overlayView = null
            hudPill = null
        }
        workerThread?.quitSafely()
        super.onDestroy()
    }
}
