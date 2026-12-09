package com.fgmtk.app

import android.content.Context
import android.content.Intent
import android.hardware.HardwareBuffer
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import top.yukonga.miuix.kmp.basic.ButtonDefaults
import top.yukonga.miuix.kmp.basic.Card
import top.yukonga.miuix.kmp.basic.Slider
import top.yukonga.miuix.kmp.basic.Text
import top.yukonga.miuix.kmp.basic.TextButton
import top.yukonga.miuix.kmp.theme.MiuixTheme
import top.yukonga.miuix.kmp.theme.darkColorScheme
import kotlin.concurrent.thread

class MainActivity : ComponentActivity() {

    private val logs = mutableStateListOf("Ready. Tap Self-Test to verify root fgmtkd + MDLA 5.0.")
    private var sharpness by mutableFloatStateOf(0.0f)
    private var selfTesting by mutableStateOf(false)
    private var overlayRunning by mutableStateOf(FgOverlayService.isRunning)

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
            overlayRunning = true
            appendLog("Started Live MDLA 5.0 VSYNC Overlay (single-app capture)")
        } else {
            appendLog("MediaProjection cancelled")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MiuixTheme(colors = darkColorScheme()) {
                FgMtkScreen()
            }
        }
    }

    override fun onResume() {
        super.onResume()
        overlayRunning = FgOverlayService.isRunning
    }

    private fun appendLog(line: String) {
        runOnUiThread {
            logs.add(line)
            if (logs.size > 60) logs.removeAt(0)
        }
    }

    @Composable
    private fun FgMtkScreen() {
        val scroll = rememberScrollState()
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(Color(0xFF0A0B0F))
                .systemBarsPadding()
                .verticalScroll(scroll)
                .padding(horizontal = 16.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Column(modifier = Modifier.padding(horizontal = 4.dp, vertical = 4.dp)) {
                Text(
                    text = "FG-MTK",
                    fontSize = 26.sp,
                    fontWeight = FontWeight.Bold,
                    color = Color(0xFFF3F4F6)
                )
                Text(
                    text = "Dimensity 8300 · MDLA 5.0 + Mali-G615 AFBC · SDK 36",
                    fontSize = 12.sp,
                    color = Color(0xFF9CA3AF)
                )
            }

            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = androidx.compose.foundation.layout.PaddingValues(16.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "SGSR v1 / FSR1 Sharpness",
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium,
                        color = Color(0xFFF3F4F6)
                    )
                    Text(
                        text = if (sharpness <= 0.005f) "OFF (Pure Warp)" else "${"%.2f".format(sharpness)}",
                        fontSize = 13.sp,
                        color = Color(0xFF38BDF8)
                    )
                }
                Spacer(modifier = Modifier.height(8.dp))
                Slider(
                    progress = sharpness / 0.80f,
                    onProgressChange = { p -> sharpness = (p * 0.80f).coerceIn(0f, 0.80f) },
                    modifier = Modifier.fillMaxWidth()
                )
            }

            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = androidx.compose.foundation.layout.PaddingValues(16.dp)
            ) {
                TextButton(
                    text = if (selfTesting) "Running 1080p Zero-Copy Test..." else "Run 1080p Zero-Copy Self-Test",
                    onClick = { if (!selfTesting) runSelfTest() },
                    enabled = !selfTesting,
                    modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.textButtonColorsPrimary()
                )
                Spacer(modifier = Modifier.height(10.dp))
                TextButton(
                    text = if (overlayRunning) "Restart Live 120Hz Overlay" else "Start Live 120Hz Overlay (Pick App)",
                    onClick = { startLiveOverlay() },
                    modifier = Modifier.fillMaxWidth()
                )
                Spacer(modifier = Modifier.height(10.dp))
                TextButton(
                    text = "Stop Overlay Service",
                    onClick = {
                        stopService(Intent(this@MainActivity, FgOverlayService::class.java))
                        overlayRunning = false
                        appendLog("Stopped overlay. Last: ${FgOverlayService.lastTelemetry}")
                    },
                    modifier = Modifier.fillMaxWidth()
                )
            }

            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = androidx.compose.foundation.layout.PaddingValues(14.dp)
            ) {
                Text(
                    text = "Engine Telemetry",
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = Color(0xFF9CA3AF)
                )
                Spacer(modifier = Modifier.height(8.dp))
                Text(
                    text = logs.joinToString("\n"),
                    fontSize = 11.sp,
                    lineHeight = 16.sp,
                    fontFamily = FontFamily.Monospace,
                    color = Color(0xFF8CF0A8)
                )
            }
        }
    }

    private fun startLiveOverlay() {
        if (!Settings.canDrawOverlays(this)) {
            appendLog("Grant 'Display over other apps' permission first...")
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
            return
        }
        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        projectionLauncher.launch(mpm.createScreenCaptureIntent())
    }

    private fun runSelfTest() {
        selfTesting = true
        appendLog("--- Starting 1080p Zero-Copy Self-Test ---")
        thread {
            try {
                val (handle, msg) = FgNative.deployAndConnect(this)
                appendLog(msg)
                if (handle == 0L) return@thread

                val initRes = FgNative.nativeInitSession(handle, 1920, 1080, 1920, 1080)
                if (initRes[0] != 0f) {
                    appendLog("Session init failed (status=${initRes[0]})")
                    FgNative.nativeStopAndClose(handle)
                    return@thread
                }
                appendLog("MDLA load: ${"%.2f".format(initRes[1])} ms | Fences: ${if (initRes[2] > 0f) "ON" else "OFF"}")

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
                appendLog("1080p (100f, fences=${if (fences) "ON" else "OFF"}):")
                appendLog("  Engine: avg=${"%.3f".format(avgEng)} ms | min=${"%.3f".format(eng[0])} ms")
                appendLog("  JNI RTT: avg=${"%.3f".format(avgRtt)} ms | ${"%.1f".format(1000.0 / avgRtt)} FPS")

                b0.close(); b1.close(); bO.close()
                FgNative.nativeStopAndClose(handle)
                appendLog("--- Self-Test Complete ---")
            } finally {
                runOnUiThread { selfTesting = false }
            }
        }
    }
}
