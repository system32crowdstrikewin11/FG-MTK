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
import androidx.compose.foundation.layout.PaddingValues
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

    private val logs = mutableStateListOf("Ready. GPU Pyramid Flow + True FSR1 EASU/RCAS loaded.")
    private var sharpness by mutableFloatStateOf(0.60f)
    private var captureScale by mutableFloatStateOf(0.75f)
    private var splitFsr by mutableStateOf(false)
    private var useNpuFlow by mutableStateOf(false)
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
                putExtra(FgOverlayService.EXTRA_CAPTURE_SCALE, captureScale)
                putExtra(FgOverlayService.EXTRA_SPLIT_FSR, splitFsr)
                putExtra(FgOverlayService.EXTRA_USE_NPU, useNpuFlow)
            }
            startForegroundService(svc)
            overlayRunning = true
            val eng = if (useNpuFlow) "MDLA 5.0 NPU" else "GPU Pyramid Flow"
            appendLog("Started Live 120Hz ($eng | ${(captureScale * 100).toInt()}%->100% | RCAS ${"%.2f".format(sharpness)} | Split=$splitFsr)")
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
                    text = "Dimensity 8300 · Pyramid Flow / MDLA 5.0 + FSR1 EASU · SDK 36",
                    fontSize = 12.sp,
                    color = Color(0xFF9CA3AF)
                )
            }

            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = PaddingValues(16.dp)
            ) {
                Text(
                    text = "Optical Flow Backend",
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                    color = Color(0xFFF3F4F6)
                )
                Spacer(modifier = Modifier.height(8.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    TextButton(
                        text = "GPU Flow (Smooth)",
                        onClick = { useNpuFlow = false },
                        modifier = Modifier.weight(1f),
                        colors = if (!useNpuFlow) ButtonDefaults.textButtonColorsPrimary() else ButtonDefaults.textButtonColors()
                    )
                    TextButton(
                        text = "MDLA 5.0 (NPU)",
                        onClick = { useNpuFlow = true },
                        modifier = Modifier.weight(1f),
                        colors = if (useNpuFlow) ButtonDefaults.textButtonColorsPrimary() else ButtonDefaults.textButtonColors()
                    )
                }
            }

            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = PaddingValues(16.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "FSR 1 EASU + RCAS Sharpness",
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium,
                        color = Color(0xFFF3F4F6)
                    )
                    Text(
                        text = if (sharpness <= 0.005f) "OFF" else "${"%.2f".format(sharpness)}",
                        fontSize = 13.sp,
                        color = Color(0xFF38BDF8)
                    )
                }
                Spacer(modifier = Modifier.height(6.dp))
                Slider(
                    progress = sharpness,
                    onProgressChange = { p -> sharpness = p.coerceIn(0f, 1f) },
                    modifier = Modifier.fillMaxWidth()
                )
                Spacer(modifier = Modifier.height(10.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    TextButton(
                        text = "67% (1.5x)",
                        onClick = { captureScale = 0.67f },
                        modifier = Modifier.weight(1f),
                        colors = if (captureScale < 0.70f) ButtonDefaults.textButtonColorsPrimary() else ButtonDefaults.textButtonColors()
                    )
                    TextButton(
                        text = "75% (1.33x)",
                        onClick = { captureScale = 0.75f },
                        modifier = Modifier.weight(1f),
                        colors = if (captureScale in 0.70f..0.90f) ButtonDefaults.textButtonColorsPrimary() else ButtonDefaults.textButtonColors()
                    )
                    TextButton(
                        text = "100% Native",
                        onClick = { captureScale = 1.0f },
                        modifier = Modifier.weight(1f),
                        colors = if (captureScale > 0.90f) ButtonDefaults.textButtonColorsPrimary() else ButtonDefaults.textButtonColors()
                    )
                }
                Spacer(modifier = Modifier.height(8.dp))
                TextButton(
                    text = if (splitFsr) "Split A/B Wipe: ON (Left=Raw | Right=FSR1)" else "Split A/B Wipe: OFF (Full Screen)",
                    onClick = {
                        splitFsr = !splitFsr
                        if (splitFsr && sharpness < 0.35f) sharpness = 0.70f
                    },
                    modifier = Modifier.fillMaxWidth()
                )
            }

            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = PaddingValues(16.dp)
            ) {
                TextButton(
                    text = if (selfTesting) "Running Zero-Copy Self-Test..." else "Run 75%->1080p Zero-Copy Self-Test",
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
                insideMargin = PaddingValues(14.dp)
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
        appendLog("--- Starting 1440x810 -> 1920x1080 Self-Test ---")
        thread {
            try {
                val (handle, msg) = FgNative.deployAndConnect(this)
                appendLog(msg)
                if (handle == 0L) return@thread

                val inW = 1440; val inH = 810; val outW = 1920; val outH = 1080
                val initRes = FgNative.nativeInitSession(handle, inW, inH, outW, outH)
                if (initRes[0] != 0f) {
                    appendLog("Session init failed (status=${initRes[0]})")
                    FgNative.nativeStopAndClose(handle)
                    return@thread
                }
                appendLog("Init OK | MDLA: ${"%.2f".format(initRes[1])} ms | Fences: ${if (initRes[2] > 0f) "ON" else "OFF"}")

                val usage = HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or HardwareBuffer.USAGE_GPU_COLOR_OUTPUT
                val b0 = HardwareBuffer.create(inW, inH, HardwareBuffer.RGBA_8888, 1, usage)
                val b1 = HardwareBuffer.create(inW, inH, HardwareBuffer.RGBA_8888, 1, usage)
                val bO = HardwareBuffer.create(outW, outH, HardwareBuffer.RGBA_8888, 1, usage)

                val stepFlags = if (useNpuFlow) FgOverlayService.FLAG_USE_NPU_FLOW else 0
                repeat(15) { FgNative.nativeStepBuffers(handle, b0, b1, bO, sharpness, stepFlags) }

                val rtt = DoubleArray(100)
                val eng = DoubleArray(100)
                for (i in 0 until 100) {
                    val t0 = System.nanoTime()
                    val res = FgNative.nativeStepBuffers(handle, b0, b1, bO, sharpness, stepFlags)
                    val t1 = System.nanoTime()
                    if (res[0] != 0f) {
                        appendLog("Step failed at iter $i")
                        break
                    }
                    eng[i] = res[1].toDouble()
                    rtt[i] = (t1 - t0) / 1_000_000.0
                }

                eng.sort(); rtt.sort()
                val tag = if (useNpuFlow) "MDLA 5.0 + FSR1" else "GPU Flow + FSR1"
                appendLog("$tag (1440x810->1080p):")
                appendLog("  Engine : avg=${"%.3f".format(eng.average())} ms | min=${"%.3f".format(eng[0])} ms")
                appendLog("  JNI RTT: avg=${"%.3f".format(rtt.average())} ms | ${"%.1f".format(1000.0 / rtt.average())} FPS")

                b0.close(); b1.close(); bO.close()
                FgNative.nativeStopAndClose(handle)
                appendLog("--- Self-Test Complete ---")
            } finally {
                runOnUiThread { selfTesting = false }
            }
        }
    }
}
