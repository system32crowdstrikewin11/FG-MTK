package com.fgmtk.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.ColorSpace
import android.graphics.PixelFormat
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
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.WindowManager

class FgOverlayService : Service() {

    companion object {
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_DATA = "data"
        const val EXTRA_SHARPNESS = "sharpness"
        @Volatile var isRunning = false
        @Volatile var lastTelemetry = "Idle"
    }

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var overlayView: SurfaceView? = null
    private var windowManager: WindowManager? = null
    private var workerThread: HandlerThread? = null
    private var workerHandler: Handler? = null

    private var daemonHandle: Long = 0L
    private var outHwBuf: HardwareBuffer? = null
    private var prevImage: Image? = null
    private var sharpness = 0.0f
    private var frameCount = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        startForegroundNotification()
        if (intent == null) return START_NOT_STICKY

        val resultCode = intent.getIntExtra(EXTRA_RESULT_CODE, 0)
        @Suppress("DEPRECATION")
        val data = intent.getParcelableExtra<Intent>(EXTRA_DATA) ?: return START_NOT_STICKY
        sharpness = intent.getFloatExtra(EXTRA_SHARPNESS, 0.0f)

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

        setupOverlayAndPipeline(mp)
        isRunning = true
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

    private fun setupOverlayAndPipeline(mp: MediaProjection) {
        val wm = getSystemService(WindowManager::class.java)
        windowManager = wm
        val bounds = wm.currentWindowMetrics.bounds
        val w = bounds.width()
        val h = bounds.height()
        val dpi = resources.displayMetrics.densityDpi

        val sv = SurfaceView(this)
        val lp = WindowManager.LayoutParams(
            w, h,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS or
                WindowManager.LayoutParams.FLAG_HARDWARE_ACCELERATED,
            PixelFormat.TRANSLUCENT
        ).apply {
            preferredRefreshRate = 120f
        }
        sv.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                workerHandler?.post { startZeroCopyLoop(mp, w, h, dpi, holder) }
            }
            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {}
            override fun surfaceDestroyed(holder: SurfaceHolder) {}
        })
        wm.addView(sv, lp)
        overlayView = sv
    }

    private fun startZeroCopyLoop(mp: MediaProjection, w: Int, h: Int, dpi: Int, holder: SurfaceHolder) {
        val (handle, msg) = FgNative.deployAndConnect(this)
        if (handle == 0L) {
            lastTelemetry = msg
            stopSelf()
            return
        }
        daemonHandle = handle
        val initRes = FgNative.nativeInitSession(handle, w, h, w, h)
        if (initRes[0] != 0f) {
            lastTelemetry = "MDLA session init failed"
            stopSelf()
            return
        }
        lastTelemetry = "MDLA ready (${"%.1f".format(initRes[1])} ms, fences=${if (initRes[2] > 0f) "ON" else "OFF"})"

        val outBuf = HardwareBuffer.create(
            w, h, HardwareBuffer.RGBA_8888, 1,
            HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or HardwareBuffer.USAGE_GPU_COLOR_OUTPUT
        )
        outHwBuf = outBuf

        val reader = ImageReader.newInstance(
            w, h, PixelFormat.RGBA_8888, 4,
            HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE
        )
        imageReader = reader
        val srgb = ColorSpace.get(ColorSpace.Named.SRGB)

        reader.setOnImageAvailableListener({ r ->
            val currImg = r.acquireLatestImage() ?: return@setOnImageAvailableListener
            val prev = prevImage
            if (prev == null) {
                prevImage = currImg
                return@setOnImageAvailableListener
            }

            val b0 = prev.hardwareBuffer
            val b1 = currImg.hardwareBuffer
            val surface = holder.surface
            if (b0 != null && b1 != null && surface.isValid && daemonHandle != 0L) {
                val res = FgNative.nativeStepBuffers(daemonHandle, b0, b1, outBuf, sharpness, false)
                if (res[0] == 0f) {
                    // 1. Present MDLA 5.0 synthesized mid-frame T0.5
                    drawHwBuffer(surface, outBuf, srgb)
                    // 2. Pace half-frame interval then present real frame T1
                    try { Thread.sleep(4) } catch (_: InterruptedException) {}
                    drawHwBuffer(surface, b1, srgb)

                    frameCount++
                    if (frameCount % 30L == 0L) {
                        lastTelemetry = "Live ${w}x${h} | Synth: ${"%.2f".format(res[1])} ms | Fences: ${if (res[2] > 0f) "ON" else "OFF"}"
                    }
                }
            }
            prev.close()
            prevImage = currImg
        }, workerHandler)

        virtualDisplay = mp.createVirtualDisplay(
            "FGMTK_Capture", w, h, dpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface, null, workerHandler
        )
    }

    private fun drawHwBuffer(surface: android.view.Surface, buf: HardwareBuffer, cs: ColorSpace) {
        val bmp = Bitmap.wrapHardwareBuffer(buf, cs) ?: return
        val canvas = surface.lockHardwareCanvas()
        try {
            canvas.drawBitmap(bmp, 0f, 0f, null)
        } finally {
            surface.unlockCanvasAndPost(canvas)
        }
    }

    override fun onDestroy() {
        isRunning = false
        virtualDisplay?.release()
        imageReader?.close()
        prevImage?.close()
        outHwBuf?.close()
        mediaProjection?.stop()
        if (daemonHandle != 0L) {
            FgNative.nativeStopAndClose(daemonHandle)
            daemonHandle = 0L
        }
        overlayView?.let { windowManager?.removeView(it) }
        workerThread?.quitSafely()
        super.onDestroy()
    }
}
