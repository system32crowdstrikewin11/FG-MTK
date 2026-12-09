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
import androidx.compose.runtime.mutableIntStateOf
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
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {

    private val logs = mutableStateListOf(
        "Official profile active: MDLA 5.0 RIFE v4.17L (NPU) + SGSR v1 + 75% -> 1080p.",
        "Tip: To show PerfCat on top right now, toggle PerfCat overlay off & on after starting FG-MTK."
    )

    // Preset: 0 = Official Recommended, 1 = Performance, 2 = Quality, 3 = Custom
    private var presetIdx by mutableIntStateOf(0)
    private var targetMode by mutableIntStateOf(0)    // 0 = 2x FG, 1 = Upscale Only
    private var useNpuFlow by mutableStateOf(true)
    private var upscaleMode by mutableIntStateOf(1)   // 0 = Off, 1 = SGSR v1, 2 = FSR 1
    private var outCapDim by mutableIntStateOf(1920)  // 0 = Native, 1920 = 1080p, 1600 = 900p
    private var captureScale by mutableFloatStateOf(0.75f)
    private var sharpness by mutableFloatStateOf(0.55f)
    private var splitFsr by mutableStateOf(false)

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
                putExtra(FgOverlayService.EXTRA_OUT_CAP, outCapDim)
                putExtra(FgOverlayService.EXTRA_UPSCALE_MODE, upscaleMode)
                putExtra(FgOverlayService.EXTRA_TARGET_MODE, targetMode)
                putExtra(FgOverlayService.EXTRA_SPLIT_FSR, splitFsr)
                putExtra(FgOverlayService.EXTRA_USE_NPU, useNpuFlow)
            }
            startForegroundService(svc)
            overlayRunning = true
            val upName = when (upscaleMode) { 1 -> "SGSR v1"; 2 -> "FSR 1"; else -> "Off" }
            val capName = if (outCapDim == 0) "Native" else "${outCapDim}p-cap"
            appendLog("Started ${if (targetMode == 0) "2x FG" else "Upscale Only"} | $upName | ${(captureScale * 100).roundToInt()}% -> $capName")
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

    private fun applyPreset(idx: Int) {
        presetIdx = idx
        when (idx) {
            0 -> { // Official Recommended (best smoothness / latency / clarity balance)
                targetMode = 0; useNpuFlow = true; upscaleMode = 1
                outCapDim = 1920; captureScale = 0.75f; sharpness = 0.55f; splitFsr = false
                appendLog("Profile: Official Recommended (Smooth Flow + SGSR v1 + 75%->1080p)")
            }
            1 -> { // Performance (lowest GPU load & latency)
                targetMode = 0; useNpuFlow = true; upscaleMode = 1
                outCapDim = 1600; captureScale = 0.67f; sharpness = 0.50f; splitFsr = false
                appendLog("Profile: Performance (Smooth Flow + SGSR v1 + 67%->900p)")
            }
            2 -> { // Quality (Full Native output + 12-tap FSR 1 EASU)
                targetMode = 0; useNpuFlow = false; upscaleMode = 2
                outCapDim = 0; captureScale = 0.80f; sharpness = 0.65f; splitFsr = false
                appendLog("Profile: Quality (Smooth Flow + FSR 1 EASU + 80%->Native)")
            }
        }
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
                    text = "Dimensity 8300 · Smooth Flow / MDLA 5.0 · SGSR v1 / FSR 1 · SDK 36",
                    fontSize = 12.sp,
                    color = Color(0xFF9CA3AF)
                )
            }

            // 1. Official Recommended & Presets
            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = PaddingValues(14.dp)
            ) {
                Text(
                    text = "Config Profile",
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                    color = Color(0xFFF3F4F6)
                )
                Spacer(modifier = Modifier.height(8.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    listOf("Official", "Perf", "Quality", "Custom").forEachIndexed { idx, label ->
                        TextButton(
                            text = label,
                            onClick = { if (idx < 3) applyPreset(idx) else presetIdx = 3 },
                            modifier = Modifier.weight(1f),
                            colors = if (presetIdx == idx) ButtonDefaults.textButtonColorsPrimary() else ButtonDefaults.textButtonColors()
                        )
                    }
                }
            }

            // 2. Target Mode & Flow Backend
            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = PaddingValues(14.dp)
            ) {
                Text(
                    text = "Target Mode & Flow Engine",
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
                        text = "2x Frame Gen",
                        onClick = { targetMode = 0; presetIdx = 3 },
                        modifier = Modifier.weight(1f),
                        colors = if (targetMode == 0) ButtonDefaults.textButtonColorsPrimary() else ButtonDefaults.textButtonColors()
                    )
                    TextButton(
                        text = "Upscale Only",
                        onClick = { targetMode = 1; presetIdx = 3 },
                        modifier = Modifier.weight(1f),
                        colors = if (targetMode == 1) ButtonDefaults.textButtonColorsPrimary() else ButtonDefaults.textButtonColors()
                    )
                }
                if (targetMode == 0) {
                    Spacer(modifier = Modifier.height(8.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        TextButton(
                            text = "GPU Flow (Clean)",
                            onClick = { useNpuFlow = false; presetIdx = 3 },
                            modifier = Modifier.weight(1f),
                            colors = if (!useNpuFlow) ButtonDefaults.textButtonColorsPrimary() else ButtonDefaults.textButtonColors()
                        )
                        TextButton(
                            text = "MDLA 5.0 (RIFE v4.17L)",
                            onClick = { useNpuFlow = true; presetIdx = 3 },
                            modifier = Modifier.weight(1f),
                            colors = if (useNpuFlow) ButtonDefaults.textButtonColorsPrimary() else ButtonDefaults.textButtonColors()
                        )
                    }
                }
            }

            // 3. Upscaler & Dynamic Resolution
            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = PaddingValues(14.dp)
            ) {
                Text(
                    text = "Upscaler Engine",
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                    color = Color(0xFFF3F4F6)
                )
                Spacer(modifier = Modifier.height(8.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    listOf("Off", "SGSR v1", "FSR 1").forEachIndexed { idx, label ->
                        TextButton(
                            text = label,
                            onClick = { upscaleMode = idx; presetIdx = 3 },
                            modifier = Modifier.weight(1f),
                            colors = if (upscaleMode == idx) ButtonDefaults.textButtonColorsPrimary() else ButtonDefaults.textButtonColors()
                        )
                    }
                    TextButton(
                        text = "FSR 3*",
                        onClick = {
                            appendLog("FSR 3 requires offline Vulkan layer hooking (planned after Option A root capture).")
                        },
                        modifier = Modifier.weight(1f)
                    )
                }

                Spacer(modifier = Modifier.height(12.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "Render Scale (Dynamic)",
                        fontSize = 13.sp,
                        color = Color(0xFFF3F4F6)
                    )
                    Text(
                        text = "${(captureScale * 100).roundToInt()}%",
                        fontSize = 13.sp,
                        color = Color(0xFF38BDF8)
                    )
                }
                Spacer(modifier = Modifier.height(4.dp))
                Slider(
                    progress = ((captureScale - 0.50f) / 0.50f).coerceIn(0f, 1f),
                    onProgressChange = { p ->
                        captureScale = (0.50f + p * 0.50f).coerceIn(0.50f, 1.0f)
                        presetIdx = 3
                    },
                    modifier = Modifier.fillMaxWidth()
                )

                Spacer(modifier = Modifier.height(8.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    listOf("Native" to 0, "1080p Cap" to 1920, "900p Cap" to 1600).forEach { (lbl, cap) ->
                        TextButton(
                            text = lbl,
                            onClick = { outCapDim = cap; presetIdx = 3 },
                            modifier = Modifier.weight(1f),
                            colors = if (outCapDim == cap) ButtonDefaults.textButtonColorsPrimary() else ButtonDefaults.textButtonColors()
                        )
                    }
                }

                Spacer(modifier = Modifier.height(10.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "RCAS Sharpness",
                        fontSize = 13.sp,
                        color = Color(0xFFF3F4F6)
                    )
                    Text(
                        text = if (sharpness <= 0.005f) "OFF" else "${"%.2f".format(sharpness)}",
                        fontSize = 13.sp,
                        color = Color(0xFF38BDF8)
                    )
                }
                Spacer(modifier = Modifier.height(4.dp))
                Slider(
                    progress = sharpness,
                    onProgressChange = { p -> sharpness = p.coerceIn(0f, 1f); presetIdx = 3 },
                    modifier = Modifier.fillMaxWidth()
                )
                Spacer(modifier = Modifier.height(8.dp))
                TextButton(
                    text = if (splitFsr) "Split A/B Wipe: ON (Right=Upscaled)" else "Split A/B Wipe: OFF",
                    onClick = { splitFsr = !splitFsr; presetIdx = 3 },
                    modifier = Modifier.fillMaxWidth()
                )
            }

            // 4. Actions
            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = PaddingValues(14.dp)
            ) {
                TextButton(
                    text = if (selfTesting) "Running Zero-Copy Self-Test..." else "Run 75%->1080p Self-Test",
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

            // 5. Telemetry Log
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

                val stepFlags = (if (useNpuFlow) FgOverlayService.FLAG_USE_NPU_FLOW else 0) or
                    FgOverlayService.packUpscaleBits(upscaleMode)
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
                val upName = when (upscaleMode) { 1 -> "SGSR1"; 2 -> "FSR1"; else -> "RAW" }
                val tag = "${if (useNpuFlow) "MDLA" else "GPU Flow"}+$upName"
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
