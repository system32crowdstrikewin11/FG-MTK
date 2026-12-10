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
import android.graphics.Paint
import android.graphics.PixelFormat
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
import android.view.Choreographer
import android.view.Gravity
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.WindowManager
import kotlin.math.roundToInt
import kotlin.math.min
import kotlin.math.abs
import android.os.Build
import android.widget.TextView
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.max

class FgOverlayService : Service() {

    companion object {
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_DATA = "data"
        const val EXTRA_SHARPNESS = "sharpness"
        const val EXTRA_CAPTURE_SCALE = "capture_scale"
        const val EXTRA_OUT_CAP = "out_cap"           // 0 = Native, 1920 = 1080p, 1600 = 900p
        const val EXTRA_UPSCALE_MODE = "upscale_mode" // 0 = Off, 1 = SGSR v1, 2 = FSR 1
        const val EXTRA_TARGET_MODE = "target_mode"   // 0 = 2x Frame Gen, 1 = Upscale Only (0ms FG lag)
        const val EXTRA_SPLIT_FSR = "split_fsr"
        const val EXTRA_USE_NPU = "use_npu"
        const val EXTRA_SUPER_RES = "super_res"

        const val FLAG_PASSTHROUGH_T1 = 1
        const val FLAG_SPLIT_WIPE = 2
        const val FLAG_USE_NPU_FLOW = 4

        fun packUpscaleBits(mode: Int): Int = (mode.coerceIn(0, 2) shl 3)

        @Volatile var isRunning = false
        @Volatile var lastTelemetry = "Idle"
    }

    private class RefImage(val image: Image) {
        private var refs = 1
        @Synchronized fun retain(): RefImage { refs++; return this }
        @Synchronized fun release() {
            refs--
            if (refs == 0) try { image.close() } catch (_: Exception) {}
        }
    }

    private data class QueuedFrame(
        val outBuf: HardwareBuffer?,
        val rawRef: RefImage?,
        val isSynth: Boolean,
        var earliestShowNs: Long
    ) {
        fun release() { rawRef?.release() }
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val pipelineLock = Any()
    private val presentLock = Any()

    private val blitPaint = Paint(Paint.FILTER_BITMAP_FLAG).apply {
        xfermode = PorterDuffXfermode(PorterDuff.Mode.SRC)
    }
    private val srgbColorSpace = ColorSpace.get(ColorSpace.Named.SRGB)

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var overlayView: SurfaceView? = null
    private var hudPill: TextView? = null
    private var windowManager: WindowManager? = null

    private var workerThread: HandlerThread? = null
    private var workerHandler: Handler? = null
    private var presentThread: HandlerThread? = null
    private var presentHandler: Handler? = null
    private var choreographer: Choreographer? = null

    private var daemonHandle: Long = 0L
    private var outHwBufs: Array<HardwareBuffer>? = null
    private var outRingIdx = 0
    private var prevImage: RefImage? = null

    private var sharpness = 0.55f
    private var captureScale = 0.75f
    private var outCapDim = -1
    private var upscaleMode = 1
    private var targetMode = 0
    private var splitFsr = false
    private var useNpuFlow = false
    private var superRes = false

    private var curCapW = 0
    private var curCapH = 0
    private var curOutW = 0
    private var curOutH = 0
    private var curSurfW = 0
    private var curSurfH = 0
    private var activeSurface: Surface? = null
    @Volatile private var capturedContentW = 0
    @Volatile private var capturedContentH = 0
    @Volatile private var detectedGameLongEdge = 0
    private var projectionCallback: MediaProjection.Callback? = null
    private var gameProbeScheduled = false

    // Strict 2-slot low-latency FIFO queue (never buffers old pairs)
    private val presentQueue = ArrayDeque<QueuedFrame>(4)
    private var smoothedDtNs: Long = 16_666_667L
    private var lastMidPresentedNs: Long = 0L
    private var lastRealPresentedNs: Long = 0L
    private var prevVsyncNs: Long = 0L
    @Volatile private var vsyncIntervalNs: Long = 8_333_333L

    private var lastCaptureNs: Long = 0L
    private var fpsWindowStartNs: Long = 0L
    private val inFramesCounter = AtomicInteger(0)
    private val outFramesCounter = AtomicInteger(0)
    @Volatile private var lastSynthMs = 0.0

    private val vsyncCallback = object : Choreographer.FrameCallback {
        override fun doFrame(frameTimeNanos: Long) {
            if (!isRunning) return
            choreographer?.postFrameCallback(this)
            if (prevVsyncNs > 0L) {
                val vd = frameTimeNanos - prevVsyncNs
                if (vd in 6_000_000L..25_000_000L) {
                    vsyncIntervalNs = (vsyncIntervalNs * 7L + vd) / 8L
                }
            }
            prevVsyncNs = frameTimeNanos

            synchronized(presentLock) {
                val surf = activeSurface ?: return
                if (!surf.isValid || curSurfW <= 0 || curSurfH <= 0) return
                val head = presentQueue.firstOrNull() ?: return
                if (frameTimeNanos < head.earliestShowNs) return

                presentQueue.removeFirst()
                val dstRect = Rect(0, 0, curSurfW, curSurfH)

                if (head.outBuf != null) {
                    drawHwBuffer(surf, head.outBuf, srgbColorSpace, dstRect)
                    outFramesCounter.incrementAndGet()
                } else if (head.rawRef != null) {
                    val hb = try { head.rawRef.image.hardwareBuffer } catch (_: Exception) { null }
                    if (hb != null) {
                        try {
                            drawHwBuffer(surf, hb, srgbColorSpace, dstRect)
                            outFramesCounter.incrementAndGet()
                        } finally {
                            hb.close()
                        }
                    }
                }
                head.release()

                val vNs = vsyncIntervalNs
                val halfDelay = if (smoothedDtNs <= 21_000_000L && vNs <= 10_000_000L) {
                    (vNs * 6L) / 10L
                } else {
                    (smoothedDtNs / 2L - vNs / 3L).coerceIn(4_500_000L, 20_000_000L)
                }
                if (head.isSynth) {
                    lastMidPresentedNs = frameTimeNanos
                } else {
                    lastRealPresentedNs = frameTimeNanos
                }
                presentQueue.firstOrNull()?.let { next ->
                    next.earliestShowNs = frameTimeNanos + halfDelay
                }
            }
        }
    }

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
        sharpness = intent.getFloatExtra(EXTRA_SHARPNESS, 0.55f).coerceIn(0f, 1f)
        captureScale = intent.getFloatExtra(EXTRA_CAPTURE_SCALE, 0.75f).coerceIn(0.50f, 1f)
        outCapDim = intent.getIntExtra(EXTRA_OUT_CAP, -1)
        upscaleMode = intent.getIntExtra(EXTRA_UPSCALE_MODE, 1).coerceIn(0, 2)
        targetMode = intent.getIntExtra(EXTRA_TARGET_MODE, 0).coerceIn(0, 1)
        splitFsr = intent.getBooleanExtra(EXTRA_SPLIT_FSR, false)
        useNpuFlow = intent.getBooleanExtra(EXTRA_USE_NPU, false)
        superRes = intent.getBooleanExtra(EXTRA_SUPER_RES, false)

        windowManager = getSystemService(WindowManager::class.java)
        workerThread = HandlerThread("FgMtkPipeline").apply { start() }
        workerHandler = Handler(workerThread!!.looper)
        presentThread = HandlerThread("FgMtkPresent").apply { start() }
        presentHandler = Handler(presentThread!!.looper)

        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val mp = mpm.getMediaProjection(resultCode, data) ?: run {
            stopSelf()
            return START_NOT_STICKY
        }
        mediaProjection = mp
        mp.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() { stopSelf() }
        }, workerHandler)

        isRunning = true
        presentHandler?.post {
            choreographer = Choreographer.getInstance()
            choreographer?.postFrameCallback(vsyncCallback)
        }
        showHudPill("FG-MTK | Starting Engine...")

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
            synchronized(pipelineLock) { daemonHandle = handle }
            lastTelemetry = msg
            updateHud("FG-MTK | Ready, awaiting frames...", Color.parseColor("#CC1E3A5F"))
            mainHandler.post { attachOverlaySurface(mp) }
        }
        return START_NOT_STICKY
    }

    private fun startForegroundNotification() {
        val chId = "fgmtk_live"
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(chId, "FG-MTK Engine", NotificationManager.IMPORTANCE_LOW))
        val notif = Notification.Builder(this, chId)
            .setContentTitle("FG-MTK Active")
            .setContentText("Zero-copy 120Hz frame generation + SGSR1/FSR1 running")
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

    private fun clearPresentQueueLocked() {
        while (presentQueue.isNotEmpty()) {
            presentQueue.removeFirst().release()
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
            gravity = Gravity.TOP or Gravity.START
            preferredRefreshRate = 120f
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
                fitInsetsTypes = 0
            } else {
                layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
        }

        if (projectionCallback == null) {
            val cb = object : MediaProjection.Callback() {
                override fun onCapturedContentResize(width: Int, height: Int) {
                    if (width > 0 && height > 0) {
                        capturedContentW = width
                        capturedContentH = height
                        val h = overlayView?.holder
                        if (h != null && curSurfW > 0 && curSurfH > 0) {
                            workerHandler?.post { reconfigurePipeline(mp, h, curSurfW, curSurfH) }
                        }
                    }
                }
                override fun onStop() {
                    mainHandler.post { stopSelf() }
                }
            }
            projectionCallback = cb
            try { mp.registerCallback(cb, mainHandler) } catch (_: Exception) {}
        }

        sv.holder.setFormat(PixelFormat.OPAQUE)
        sv.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {}
            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                if (width <= 0 || height <= 0) return
                workerHandler?.post { reconfigurePipeline(mp, holder, width, height) }
            }
            override fun surfaceDestroyed(holder: SurfaceHolder) {
                synchronized(presentLock) {
                    activeSurface = null
                    clearPresentQueueLocked()
                }
            }
        })

        wm.addView(sv, lp)
        overlayView = sv
        hudPill?.let { pill ->
            val pillLp = pill.layoutParams
            wm.removeView(pill)
            wm.addView(pill, pillLp)
        }
    }

    private fun aspectLockedEven(srcW: Int, srcH: Int, scale: Float): Pair<Int, Int> {
        val aspect = srcW.toDouble() / srcH.toDouble().coerceAtLeast(1.0)
        val targetW = max(64, ((srcW * scale).roundToInt() / 2) * 2)
        var bestW = targetW
        var bestH = max(64, ((targetW / aspect).roundToInt() / 2) * 2)
        var bestErr = abs((bestW.toDouble() / bestH.toDouble()) - aspect)
        for (dw in -6..6 step 2) {
            val cw = max(64, targetW + dw)
            val ch = max(64, ((cw / aspect).roundToInt() / 2) * 2)
            val err = abs((cw.toDouble() / ch.toDouble()) - aspect)
            if (err < bestErr) {
                bestErr = err
                bestW = cw
                bestH = ch
            }
        }
        return bestW to bestH
    }

    private fun detectActiveGameLongEdge(): Int {
        return try {
            val cmd = """dumpsys SurfaceFlinger | grep -E -A 10 'SurfaceView\[' | grep -v 'com.fgmtk.app' | head -n 80"""
            val proc = ProcessBuilder("su", "-c", cmd).redirectErrorStream(true).start()
            val out = proc.inputStream.bufferedReader().readText()
            proc.waitFor()
            val rxBracket = Regex("""activeBuffer=\[(\d+)x(\d+)""")
            val rxSize = Regex("""(?:size|buffer|Buffer)[^\n]{0,40}?(\d{3,4})\s*[x×,]\s*(\d{3,4})""")
            var bestLong = 0
            for (line in out.lineSequence()) {
                val m = rxBracket.find(line) ?: rxSize.find(line) ?: continue
                val w = m.groupValues[1].toIntOrNull() ?: continue
                val h = m.groupValues[2].toIntOrNull() ?: continue
                val longEdge = max(w, h)
                val shortEdge = min(w, h)
                if (longEdge in 800..4096 && shortEdge >= 360 && longEdge > bestLong) {
                    bestLong = longEdge
                }
            }
            bestLong
        } catch (_: Exception) { 0 }
    }

    private fun scheduleGameResProbe(mp: MediaProjection, holder: SurfaceHolder, delayMs: Long) {
        if ((outCapDim != -1 && !superRes) || gameProbeScheduled) return
        gameProbeScheduled = true
        workerHandler?.postDelayed({
            gameProbeScheduled = false
            if (!isRunning || (outCapDim != -1 && !superRes) || curSurfW <= 0 || curSurfH <= 0) return@postDelayed
            val found = detectActiveGameLongEdge()
            if (found > 0 && abs(found - detectedGameLongEdge) >= 32) {
                detectedGameLongEdge = found
                reconfigurePipeline(mp, holder, curSurfW, curSurfH)
            }
        }, delayMs)
    }

    private fun reconfigurePipeline(mp: MediaProjection, holder: SurfaceHolder, surfW: Int, surfH: Int) {
        synchronized(pipelineLock) {
            if (daemonHandle == 0L) return

            // Match physical/captured content aspect ratio exactly so VirtualDisplay adds 0 pillarbox bars
            val maxBounds = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                windowManager?.maximumWindowMetrics?.bounds
            } else null
            val orientIsLand = surfW >= surfH
            val physW = if (maxBounds != null) {
                if ((maxBounds.width() >= maxBounds.height()) == orientIsLand) maxBounds.width() else maxBounds.height()
            } else surfW
            val physH = if (maxBounds != null) {
                if ((maxBounds.width() >= maxBounds.height()) == orientIsLand) maxBounds.height() else maxBounds.width()
            } else surfH

            val useCaptured = capturedContentW > 0 && capturedContentH > 0 &&
                ((capturedContentW >= capturedContentH) == orientIsLand)
            val srcW = if (useCaptured) capturedContentW else physW
            val srcH = if (useCaptured) capturedContentH else physH
            val srcLong = max(srcW, srcH)

            if (outCapDim == -1 || superRes) {
                scheduleGameResProbe(mp, holder, 2000L)
            }
            val targetLong = when {
                superRes && upscaleMode != 0 -> if (outCapDim > 0) min(srcLong, outCapDim) else srcLong
                outCapDim == -1 -> if (detectedGameLongEdge > 0) min(srcLong, detectedGameLongEdge) else min(srcLong, 1920)
                outCapDim > 0 -> min(srcLong, outCapDim)
                else -> srcLong
            }

            val outScale = targetLong.toFloat() / srcLong.toFloat().coerceAtLeast(1f)
            val (outW, outH) = aspectLockedEven(srcW, srcH, outScale)
            val (capW, capH) = when {
                upscaleMode == 0 -> outW to outH
                superRes -> {
                    val baseLong = if (detectedGameLongEdge in 640 until targetLong) {
                        detectedGameLongEdge
                    } else {
                        (targetLong * captureScale.coerceIn(0.55f, 0.80f)).roundToInt()
                    }
                    val baseScale = baseLong.toFloat() / srcLong.toFloat().coerceAtLeast(1f)
                    aspectLockedEven(srcW, srcH, baseScale)
                }
                captureScale >= 0.995f -> outW to outH
                else -> aspectLockedEven(srcW, srcH, outScale * captureScale)
            }

            val surface = holder.surface
            try {
                surface.setFrameRate(
                    120f,
                    Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE,
                    Surface.CHANGE_FRAME_RATE_ALWAYS
                )
            } catch (_: Throwable) {}

            synchronized(presentLock) {
                curSurfW = surfW
                curSurfH = surfH
                activeSurface = surface
            }

            if (capW == curCapW && capH == curCapH && outW == curOutW && outH == curOutH && imageReader != null) return
            curCapW = capW; curCapH = capH
            curOutW = outW; curOutH = outH

            synchronized(presentLock) {
                clearPresentQueueLocked()
                outHwBufs?.forEach { it.close() }
                outHwBufs = null
            }

            virtualDisplay?.setSurface(null)
            prevImage?.release()
            prevImage = null
            imageReader?.close()
            imageReader = null
            outRingIdx = 0
            synchronized(presentLock) {
                lastMidPresentedNs = 0L
                lastRealPresentedNs = 0L
            }

            val initRes = FgNative.nativeInitSession(daemonHandle, capW, capH, outW, outH)
            if (initRes[0] != 0f) {
                lastTelemetry = "Engine init failed for ${capW}x${capH}->${outW}x${outH}"
                updateHud("FG-MTK ERR | Init failed", Color.parseColor("#CC7A1C1C"))
                return
            }

            val ring = Array(12) {
                HardwareBuffer.create(
                    outW, outH, HardwareBuffer.RGBA_8888, 1,
                    HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or HardwareBuffer.USAGE_GPU_COLOR_OUTPUT
                )
            }
            synchronized(presentLock) { outHwBufs = ring }

            val reader = ImageReader.newInstance(
                capW, capH, PixelFormat.RGBA_8888, 5,
                HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE
            )
            imageReader = reader
            val dpi = resources.displayMetrics.densityDpi

            fpsWindowStartNs = System.nanoTime()
            inFramesCounter.set(0)
            outFramesCounter.set(0)
            lastCaptureNs = 0L

            reader.setOnImageAvailableListener({ r -> onCapturedFrame(r) }, workerHandler)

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

            updateHud("FG-MTK | ${capW}x${capH}->${outW}x${outH}")
        }
    }

    private fun nextOutBuf(ring: Array<HardwareBuffer>): HardwareBuffer {
        val b = ring[outRingIdx]
        outRingIdx = (outRingIdx + 1) % ring.size
        return b
    }

    private fun upTag(): String = when (upscaleMode) {
        1 -> "SGSR1"
        2 -> "FSR1"
        else -> "RAW"
    }

    private fun onCapturedFrame(reader: ImageReader) {
        synchronized(pipelineLock) {
            if (daemonHandle == 0L || reader != imageReader) return
            val ring = outHwBufs ?: return
            val rawImg = try { reader.acquireLatestImage() } catch (_: Exception) { null } ?: return
            val currRef = RefImage(rawImg)
            val nowNs = System.nanoTime()

            val splitBit = if (splitFsr) FLAG_SPLIT_WIPE else 0
            val flowBit = if (useNpuFlow) FLAG_USE_NPU_FLOW else 0
            val upBits = packUpscaleBits(upscaleMode)
            val needT1Process = (upscaleMode != 0) && ((curCapW != curOutW) || (curCapH != curOutH) || (sharpness > 0.005f) || splitFsr)

            // Target Mode 1: Upscale Only (0 ms Frame-Gen latency)
            if (targetMode == 1) {
                val b1 = try { currRef.image.hardwareBuffer } catch (_: Exception) { null }
                try {
                    if (b1 != null) {
                        var outReal: HardwareBuffer? = null
                        var stepMs = 0.0
                        if (needT1Process) {
                            val cand = nextOutBuf(ring)
                            val r = FgNative.nativeStepBuffers(
                                daemonHandle, b1, b1, cand, sharpness, FLAG_PASSTHROUGH_T1 or splitBit or upBits
                            )
                            if (r[0] == 0f) {
                                outReal = cand
                                stepMs = r[1].toDouble()
                            }
                        }
                        lastSynthMs = stepMs
                        inFramesCounter.incrementAndGet()
                        synchronized(presentLock) {
                            clearPresentQueueLocked()
                            if (outReal != null) {
                                presentQueue.addLast(QueuedFrame(outReal, null, false, 0L))
                            } else {
                                presentQueue.addLast(QueuedFrame(null, currRef.retain(), false, 0L))
                            }
                        }
                        val hz = (1_000_000_000.0 / vsyncIntervalNs.coerceAtLeast(1L)).roundToInt()
                        maybeUpdateHud("${if (superRes) "SR" else "UP"}-${upTag()}@${hz}Hz")
                    }
                } finally {
                    b1?.close()
                }
                currRef.release()
                return
            }

            // Target Mode 0: 2x Frame Gen
            val prev = prevImage
            if (prev == null) {
                prevImage = currRef
                lastCaptureNs = nowNs
                synchronized(presentLock) {
                    presentQueue.addLast(QueuedFrame(null, currRef.retain(), false, 0L))
                }
                return
            }

            val rawDtNs = nowNs - lastCaptureNs
            if (rawDtNs < 6_500_000L) {
                currRef.release()
                return
            }
            val dtNs = rawDtNs.coerceIn(8_000_000L, 45_000_000L)
            lastCaptureNs = nowNs

            val b0 = try { prev.image.hardwareBuffer } catch (_: Exception) { null }
            val b1 = try { currRef.image.hardwareBuffer } catch (_: Exception) { null }

            try {
                if (b0 != null && b1 != null) {
                    val outMid = nextOutBuf(ring)
                    val resMid = FgNative.nativeStepBuffers(
                        daemonHandle, b0, b1, outMid, sharpness, splitBit or flowBit or upBits
                    )
                    if (resMid[0] == 0f) {
                        var totalMs = resMid[1].toDouble()
                        inFramesCounter.incrementAndGet()

                        // Push T0.5 with strict chronological ordering and symmetric VSYNC pacing
                        synchronized(presentLock) {
                            smoothedDtNs = ((smoothedDtNs * 4L) + dtNs) / 5L
                            if (presentQueue.any { it.isSynth }) {
                                clearPresentQueueLocked()
                            } else {
                                while (presentQueue.size >= 2) {
                                    presentQueue.removeFirst().release()
                                }
                            }
                            val vNs = vsyncIntervalNs
                            val halfDelay = if (smoothedDtNs <= 21_000_000L && vNs <= 10_000_000L) {
                                (vNs * 6L) / 10L
                            } else {
                                (smoothedDtNs / 2L - vNs / 3L).coerceIn(4_500_000L, 20_000_000L)
                            }
                            val midDueNs = when {
                                presentQueue.isNotEmpty() -> Long.MAX_VALUE
                                lastRealPresentedNs > 0L -> lastRealPresentedNs + halfDelay
                                else -> 0L
                            }
                            presentQueue.addLast(QueuedFrame(outMid, null, true, midDueNs))
                        }

                        var outReal: HardwareBuffer? = null
                        if (needT1Process) {
                            val candReal = nextOutBuf(ring)
                            val resReal = FgNative.nativeStepBuffers(
                                daemonHandle, b1, b1, candReal, sharpness, FLAG_PASSTHROUGH_T1 or splitBit or upBits
                            )
                            if (resReal[0] == 0f) {
                                outReal = candReal
                                totalMs += resReal[1].toDouble()
                            }
                        }
                        lastSynthMs = totalMs

                        synchronized(presentLock) {
                            val midStillQueued = presentQueue.any { it.isSynth }
                            val vNs = vsyncIntervalNs
                            val halfDelay = if (smoothedDtNs <= 21_000_000L && vNs <= 10_000_000L) {
                                (vNs * 6L) / 10L
                            } else {
                                (smoothedDtNs / 2L - vNs / 3L).coerceIn(4_500_000L, 20_000_000L)
                            }
                            val dueNs = when {
                                midStillQueued -> Long.MAX_VALUE
                                lastMidPresentedNs > 0L -> lastMidPresentedNs + halfDelay
                                else -> 0L
                            }
                            if (outReal != null) {
                                presentQueue.addLast(QueuedFrame(outReal, null, false, dueNs))
                            } else {
                                presentQueue.addLast(QueuedFrame(null, currRef.retain(), false, dueNs))
                            }
                        }

                        val engTag = if (useNpuFlow) "NPU" else "FLOW"
                        val hz = (1_000_000_000.0 / vsyncIntervalNs.coerceAtLeast(1L)).roundToInt()
                        val uTag = if (superRes && upscaleMode != 0) "SR-${upTag()}" else upTag()
                        maybeUpdateHud("$engTag+$uTag@${hz}Hz")
                    } else {
                        synchronized(presentLock) {
                            clearPresentQueueLocked()
                            presentQueue.addLast(QueuedFrame(null, currRef.retain(), false, 0L))
                        }
                        if (nowNs - fpsWindowStartNs >= 500_000_000L) {
                            fpsWindowStartNs = nowNs
                            updateHud("FG-MTK ERR | step=${resMid[0].toInt()}", Color.parseColor("#CC7A1C1C"))
                        }
                    }
                }
            } finally {
                b0?.close()
                b1?.close()
            }

            prev.release()
            prevImage = currRef
        }
    }

    private fun maybeUpdateHud(modeTag: String) {
        val winSec = (System.nanoTime() - fpsWindowStartNs) / 1_000_000_000.0
        if (winSec >= 0.5) {
            val inFps = (inFramesCounter.getAndSet(0) / winSec).toInt()
            val outFps = (outFramesCounter.getAndSet(0) / winSec).toInt()
            val resTag = if (curCapW != curOutW) "${curCapW}x${curCapH}->${curOutW}x${curOutH}" else "${curOutW}x${curOutH}"
            val hud = "FG-MTK $modeTag | $resTag | ${inFps}->${outFps} FPS | ${"%.2f".format(lastSynthMs)}ms"
            lastTelemetry = hud
            updateHud(hud)
            fpsWindowStartNs = System.nanoTime()
        }
    }

    private fun drawHwBuffer(surface: Surface, buf: HardwareBuffer, cs: ColorSpace, dstRect: Rect) {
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
            synchronized(presentLock) {
                activeSurface = null
                clearPresentQueueLocked()
                outHwBufs?.forEach { it.close() }
                outHwBufs = null
            }
            projectionCallback?.let { cb -> try { mediaProjection?.unregisterCallback(cb) } catch (_: Exception) {} }
            projectionCallback = null
            virtualDisplay?.release()
            virtualDisplay = null
            imageReader?.close()
            imageReader = null
            prevImage?.release()
            prevImage = null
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
        presentThread?.quitSafely()
        workerThread?.quitSafely()
        super.onDestroy()
    }
}
