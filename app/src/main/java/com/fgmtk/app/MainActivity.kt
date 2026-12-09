package com.fgmtk.app

import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.hardware.HardwareBuffer
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.view.Gravity
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import kotlin.concurrent.thread

class MainActivity : AppCompatActivity() {

    private lateinit var logView: TextView
    private lateinit var sharpLabel: TextView
    private var sharpness = 0.0f

    private val projectionLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { res ->
        if (res.resultCode == RESULT_OK && res.data != null) {
            val svc = Intent(this, FgOverlayService::class.java).apply {
                putExtra(FgOverlayService.EXTRA_RESULT_CODE, res.resultCode)
                putExtra(FgOverlayService.EXTRA_DATA, res.data)
                putExtra(FgOverlayService.EXTRA_SHARPNESS, sharpness)
            }
            startForegroundService(svc)
            appendLog("Started Live MDLA 5.0 Overlay Service (pick single app in prompt for zero feedback)")
        } else {
            appendLog("MediaProjection cancelled")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.BLACK)
            setPadding(44, 72, 44, 44)
        }

        val title = TextView(this).apply {
            text = "FG-MTK // MDLA 5.0 Engine"
            textSize = 22f
            setTextColor(Color.WHITE)
            typeface = Typeface.MONOSPACE
        }
        val subtitle = TextView(this).apply {
            text = "Dimensity 8300 Zero-Copy AHardwareBuffer + Hardware Sync Fences (SDK 36)"
            textSize = 12f
            setTextColor(Color.parseColor("#88A0B8"))
            typeface = Typeface.MONOSPACE
            setPadding(0, 8, 0, 32)
        }

        sharpLabel = TextView(this).apply {
            text = "Fused RCAS Sharpness: 0.00 (Pure Warp)"
            textSize = 13f
            setTextColor(Color.parseColor("#D0DCE8"))
            typeface = Typeface.MONOSPACE
        }

        val sharpSeek = SeekBar(this).apply {
            max = 50
            progress = 0
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                    sharpness = p / 100f
                    sharpLabel.text = "Fused RCAS Sharpness: ${"%.2f".format(sharpness)}" +
                        if (p == 0) " (Pure Warp)" else ""
                }
                override fun onStartTrackingTouch(sb: SeekBar?) {}
                override fun onStopTrackingTouch(sb: SeekBar?) {}
            })
        }

        fun makeBtn(label: String, bgHex: String, onClick: () -> Unit) = Button(this).apply {
            text = label
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.parseColor(bgHex))
            typeface = Typeface.MONOSPACE
            gravity = Gravity.CENTER
            val lp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { setMargins(0, 20, 0, 0) }
            layoutParams = lp
            setOnClickListener { onClick() }
        }

        val btnSelfTest = makeBtn("RUN 1080P ZERO-COPY SELF-TEST (100 FRAMES)", "#1E3A5F") {
            runSelfTest()
        }
        val btnStartLive = makeBtn("START LIVE 120HZ OVERLAY (PICK TARGET APP)", "#14532D") {
            if (!Settings.canDrawOverlays(this)) {
                appendLog("Grant 'Display over other apps' permission first...")
                startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
                return@makeBtn
            }
            val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            projectionLauncher.launch(mpm.createScreenCaptureIntent())
        }
        val btnStopLive = makeBtn("STOP OVERLAY SERVICE", "#5C1B1B") {
            stopService(Intent(this, FgOverlayService::class.java))
            appendLog("Stopped overlay service. Last status: ${FgOverlayService.lastTelemetry}")
        }

        logView = TextView(this).apply {
            text = "Ready. Tap Self-Test to verify root fgmtkd reverse-connect + MDLA 5.0.\n"
            textSize = 12f
            setTextColor(Color.parseColor("#8CF0A8"))
            typeface = Typeface.MONOSPACE
            setPadding(0, 32, 0, 0)
        }

        root.addView(title)
        root.addView(subtitle)
        root.addView(sharpLabel)
        root.addView(sharpSeek)
        root.addView(btnSelfTest)
        root.addView(btnStartLive)
        root.addView(btnStopLive)
        root.addView(logView)

        val scroll = ScrollView(this).apply {
            setBackgroundColor(Color.BLACK)
            addView(root)
        }
        setContentView(scroll)
    }

    private fun appendLog(line: String) {
        runOnUiThread { logView.append("$line\n") }
    }

    private fun runSelfTest() {
        appendLog("--- Starting App -> Root fgmtkd Zero-Copy Self-Test ---")
        thread {
            val (handle, msg) = FgNative.deployAndConnect(this)
            appendLog(msg)
            if (handle == 0L) return@thread

            val initRes = FgNative.nativeInitSession(handle, 1920, 1080, 1920, 1080)
            if (initRes[0] != 0f) {
                appendLog("Session init failed (status=${initRes[0]})")
                FgNative.nativeStopAndClose(handle)
                return@thread
            }
            appendLog("MDLA 5.0 load: ${"%.2f".format(initRes[1])} ms | HW Fences: ${if (initRes[2] > 0f) "ON" else "OFF"}")

            val usage = HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or HardwareBuffer.USAGE_GPU_COLOR_OUTPUT
            val b0 = HardwareBuffer.create(1920, 1080, HardwareBuffer.RGBA_8888, 1, usage)
            val b1 = HardwareBuffer.create(1920, 1080, HardwareBuffer.RGBA_8888, 1, usage)
            val bO = HardwareBuffer.create(1920, 1080, HardwareBuffer.RGBA_8888, 1, usage)

            repeat(15) { FgNative.nativeStepBuffers(handle, b0, b1, bO, sharpness, false) }

            val rtt = DoubleArray(100)
            val eng = DoubleArray(100)
            var fences = false
            for (i in 0 until 100) {
                val t0 = System.nanoTime()
                val res = FgNative.nativeStepBuffers(handle, b0, b1, bO, sharpness, false)
                val t1 = System.nanoTime()
                if (res[0] != 0f) {
                    appendLog("Step failed at iter $i")
                    break
                }
                eng[i] = res[1].toDouble()
                rtt[i] = (t1 - t0) / 1_000_000.0
                fences = res[2] > 0f
            }

            eng.sort(); rtt.sort()
            val avgEng = eng.average()
            val avgRtt = rtt.average()
            appendLog("1080p (100 frames, fences=${if (fences) "ON" else "OFF"}):")
            appendLog("  Daemon MDLA+Vulkan: avg=${"%.3f".format(avgEng)} ms | min=${"%.3f".format(eng[0])} ms")
            appendLog("  Full App JNI RTT  : avg=${"%.3f".format(avgRtt)} ms | min=${"%.3f".format(rtt[0])} ms")
            appendLog("  Max Throughput    : ${"%.1f".format(1000.0 / avgRtt)} FPS")

            b0.close(); b1.close(); bO.close()
            FgNative.nativeStopAndClose(handle)
            appendLog("--- Self-Test Complete ---")
        }
    }
}
