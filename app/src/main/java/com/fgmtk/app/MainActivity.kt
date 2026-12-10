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
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.concurrent.thread
import kotlin.math.roundToInt
import top.yukonga.miuix.kmp.basic.BasicComponent
import top.yukonga.miuix.kmp.basic.Card
import top.yukonga.miuix.kmp.basic.Scaffold
import top.yukonga.miuix.kmp.basic.Slider
import top.yukonga.miuix.kmp.basic.SmallTitle
import top.yukonga.miuix.kmp.basic.Switch
import top.yukonga.miuix.kmp.basic.Text
import top.yukonga.miuix.kmp.basic.TopAppBar
import top.yukonga.miuix.kmp.theme.MiuixTheme
import top.yukonga.miuix.kmp.theme.darkColorScheme
import top.yukonga.miuix.kmp.theme.lightColorScheme

class MainActivity : ComponentActivity() {

    // 0 = FG + Upscaling (Official), 1 = FG Only, 2 = Upscale Only
    private var runMode by mutableIntStateOf(0)
    private var presetIdx by mutableIntStateOf(0) // 0 = Official, 1 = Perf, 2 = Quality, 3 = Custom
    private var useNpuFlow by mutableStateOf(true)
    private var upscaleAlgo by mutableIntStateOf(1) // 1 = SGSR v1, 2 = FSR 1
    private var outCapDim by mutableIntStateOf(-1) // -1 = Auto Game Res, 0 = Native, 1920 = 1080p, 1600 = 900p
    private var captureScale by mutableFloatStateOf(0.75f)
    private var sharpness by mutableFloatStateOf(0.55f)
    private var splitFsr by mutableStateOf(false)

    private var selfTesting by mutableStateOf(false)
    private var overlayRunning by mutableStateOf(FgOverlayService.isRunning)

    private val logs = mutableStateListOf(
        "Official: FG + Upscaling (MDLA 5.0 RIFE v4.17L + SGSR v1 · Auto Game Res)."
    )

    private val projectionLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { res ->
        if (res.resultCode == RESULT_OK && res.data != null) {
            val svcTargetMode = if (runMode == 2) 1 else 0
            val svcUpscaleMode = when (runMode) {
                1 -> 0
                else -> upscaleAlgo
            }
            val svcScale = if (runMode == 1) 1.0f else captureScale
            val svcSharp = if (runMode == 1) 0f else sharpness
            val svcSplit = if (runMode == 1) false else splitFsr

            val svc = Intent(this, FgOverlayService::class.java).apply {
                putExtra(FgOverlayService.EXTRA_RESULT_CODE, res.resultCode)
                putExtra(FgOverlayService.EXTRA_DATA, res.data)
                putExtra(FgOverlayService.EXTRA_SHARPNESS, svcSharp)
                putExtra(FgOverlayService.EXTRA_CAPTURE_SCALE, svcScale)
                putExtra(FgOverlayService.EXTRA_OUT_CAP, outCapDim)
                putExtra(FgOverlayService.EXTRA_UPSCALE_MODE, svcUpscaleMode)
                putExtra(FgOverlayService.EXTRA_TARGET_MODE, svcTargetMode)
                putExtra(FgOverlayService.EXTRA_SPLIT_FSR, svcSplit)
                putExtra(FgOverlayService.EXTRA_USE_NPU, useNpuFlow)
            }
            startForegroundService(svc)
            overlayRunning = true
            appendLog("Started ${modeLabel(runMode)} · ${if (runMode == 2) "" else if (useNpuFlow) "NPU " else "GPU "}${if (runMode == 1) "" else if (upscaleAlgo == 1) "SGSR v1" else "FSR 1"}")
        } else {
            appendLog("Screen capture cancelled")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            val isDark = isSystemInDarkTheme()
            val colors = remember(isDark) {
                if (isDark) darkColorScheme() else lightColorScheme()
            }
            MiuixTheme(colors = colors) {
                FgMtkScreen(isDark = isDark)
            }
        }
    }

    override fun onResume() {
        super.onResume()
        overlayRunning = FgOverlayService.isRunning
    }

    private fun modeLabel(mode: Int): String = when (mode) {
        1 -> "FG Only"
        2 -> "Upscale Only"
        else -> "FG + Upscaling"
    }

    private fun applyPreset(idx: Int) {
        presetIdx = idx
        when (idx) {
            0 -> { // Official Recommended
                runMode = 0; useNpuFlow = true; upscaleAlgo = 1
                outCapDim = -1; captureScale = 0.75f; sharpness = 0.55f; splitFsr = false
                appendLog("Profile: Official (FG + SGSR v1 · MDLA 5.0)")
            }
            1 -> { // Performance (FG Only, zero upscaling)
                runMode = 1; useNpuFlow = true; upscaleAlgo = 1
                outCapDim = -1; captureScale = 1.0f; sharpness = 0f; splitFsr = false
                appendLog("Profile: FG Only (MDLA 5.0 · 100% Native)")
            }
            2 -> { // Quality (FG + FSR 1 at Native output)
                runMode = 0; useNpuFlow = true; upscaleAlgo = 2
                outCapDim = 0; captureScale = 0.80f; sharpness = 0.65f; splitFsr = false
                appendLog("Profile: Quality (FG + FSR 1 · 80% -> Native)")
            }
        }
    }

    private fun appendLog(line: String) {
        runOnUiThread {
            logs.add(line)
            if (logs.size > 40) logs.removeAt(0)
        }
    }

    @Composable
    private fun FgMtkScreen(isDark: Boolean) {
        val context = LocalContext.current
        val successColor = if (isDark) Color(0xFF30D158) else Color(0xFF28CD41)
        val dangerColor = if (isDark) Color(0xFFFF453A) else Color(0xFFFF3B30)
        val hasUpscale = runMode != 1
        val hasFg = runMode != 2

        Scaffold(
            topBar = { TopAppBar(title = "FG-MTK") }
        ) { padding ->
            LazyColumn(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(padding),
                contentPadding = PaddingValues(bottom = 28.dp)
            ) {
                item(key = "hero") {
                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp, vertical = 6.dp)
                    ) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(16.dp)
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Box(
                                    modifier = Modifier
                                        .size(10.dp)
                                        .clip(CircleShape)
                                        .background(if (overlayRunning) successColor else MiuixTheme.colorScheme.primary)
                                )
                                Spacer(modifier = Modifier.width(12.dp))
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(
                                        text = if (overlayRunning) "Overlay Active" else "Ready",
                                        fontSize = 17.sp,
                                        fontWeight = FontWeight.Medium,
                                        color = MiuixTheme.colorScheme.onSurface
                                    )
                                    Spacer(modifier = Modifier.height(2.dp))
                                    Text(
                                        text = if (overlayRunning) FgOverlayService.lastTelemetry else "${modeLabel(runMode)} · Dimensity 8300",
                                        fontSize = 13.sp,
                                        color = MiuixTheme.colorScheme.onSurfaceVariantSummary
                                    )
                                }
                            }

                            Spacer(modifier = Modifier.height(14.dp))

                            Box(
                                contentAlignment = Alignment.Center,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(14.dp))
                                    .background(if (overlayRunning) dangerColor else MiuixTheme.colorScheme.primary)
                                    .clickable {
                                        if (overlayRunning) {
                                            context.stopService(Intent(context, FgOverlayService::class.java))
                                            overlayRunning = false
                                            appendLog("Stopped. Last: ${FgOverlayService.lastTelemetry}")
                                        } else {
                                            startLiveOverlay(context)
                                        }
                                    }
                                    .padding(vertical = 13.dp)
                            ) {
                                Text(
                                    text = if (overlayRunning) "Stop 120Hz Overlay" else "Start 120Hz Overlay",
                                    fontSize = 15.sp,
                                    fontWeight = FontWeight.Medium,
                                    color = Color.White
                                )
                            }
                        }
                    }
                }

                item(key = "mode") {
                    SmallTitle(text = "Mode & Profile")
                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp)
                    ) {
                        val modeNames = listOf("FG + Upscale", "FG Only", "Upscale Only")
                        modeNames.forEachIndexed { idx, label ->
                            BasicComponent(
                                title = label,
                                summary = when (idx) {
                                    0 -> "2x frame interpolation with spatial upscaling"
                                    1 -> "Pure 2x frame interpolation at 100% native scale"
                                    else -> "Spatial upscaling only (0 ms frame-gen latency)"
                                },
                                rightActions = {
                                    Text(
                                        text = if (runMode == idx) "Active" else "",
                                        fontSize = 13.sp,
                                        fontWeight = FontWeight.Medium,
                                        color = MiuixTheme.colorScheme.primary
                                    )
                                },
                                modifier = Modifier.clickable {
                                    runMode = idx
                                    presetIdx = 3
                                }
                            )
                        }
                        val presetNames = listOf("Official", "Perf", "Quality", "Custom")
                        BasicComponent(
                            title = "Preset",
                            summary = presetNames[presetIdx],
                            rightActions = {
                                Text(
                                    text = "Cycle ›",
                                    fontSize = 13.5.sp,
                                    fontWeight = FontWeight.Medium,
                                    color = MiuixTheme.colorScheme.primary
                                )
                            },
                            modifier = Modifier.clickable {
                                val next = (presetIdx + 1) % 4
                                if (next < 3) applyPreset(next) else presetIdx = 3
                            }
                        )
                    }
                }

                if (hasFg) {
                    item(key = "fg_engine") {
                        SmallTitle(text = "Frame Generation")
                        Card(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 12.dp)
                        ) {
                            BasicComponent(
                                title = "Flow Engine",
                                summary = if (useNpuFlow) "MDLA 5.0 NPU (RIFE v4.17L · clean, no artifacts)" else "GPU Flow (smooth, slight edge artifacts)",
                                rightActions = {
                                    Text(
                                        text = if (useNpuFlow) "MDLA 5.0" else "GPU",
                                        fontSize = 13.5.sp,
                                        fontWeight = FontWeight.Medium,
                                        color = MiuixTheme.colorScheme.primary
                                    )
                                },
                                modifier = Modifier.clickable {
                                    useNpuFlow = !useNpuFlow
                                    presetIdx = 3
                                }
                            )
                            val capLabel = when (outCapDim) {
                                -1 -> "Auto (Game Res)"
                                0 -> "Native"
                                1920 -> "1080p Cap"
                                else -> "900p Cap"
                            }
                            BasicComponent(
                                title = "Output Resolution",
                                summary = "Target output cap for frame synthesis",
                                rightActions = {
                                    Text(
                                        text = capLabel,
                                        fontSize = 13.5.sp,
                                        fontWeight = FontWeight.Medium,
                                        color = MiuixTheme.colorScheme.primary
                                    )
                                },
                                modifier = Modifier.clickable {
                                    outCapDim = when (outCapDim) { -1 -> 0; 0 -> 1920; 1920 -> 1600; else -> -1 }
                                    presetIdx = 3
                                }
                            )
                        }
                    }
                }

                if (hasUpscale) {
                    item(key = "upscale") {
                        SmallTitle(text = "Upscaling")
                        Card(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 12.dp)
                        ) {
                            val algoLabel = if (upscaleAlgo == 1) "SGSR v1" else "FSR 1"
                            BasicComponent(
                                title = "Algorithm",
                                summary = if (upscaleAlgo == 1) "Fast 5-tap edge-directed upscaler + RCAS" else "12-tap EASU edge reconstruction + RCAS",
                                rightActions = {
                                    Text(
                                        text = algoLabel,
                                        fontSize = 13.5.sp,
                                        fontWeight = FontWeight.Medium,
                                        color = MiuixTheme.colorScheme.primary
                                    )
                                },
                                modifier = Modifier.clickable {
                                    upscaleAlgo = if (upscaleAlgo == 1) 2 else 1
                                    presetIdx = 3
                                }
                            )
                            BasicComponent(
                                title = "FSR 3 (Offline Vulkan Hook)",
                                summary = "Planned next via VK_LAYER_FGMTK_fsr3 for offline Vulkan games",
                                rightActions = {
                                    Text(
                                        text = "Next",
                                        fontSize = 13.sp,
                                        color = MiuixTheme.colorScheme.onSurfaceVariantSummary
                                    )
                                }
                            )

                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 16.dp, vertical = 12.dp)
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    modifier = Modifier.fillMaxWidth()
                                ) {
                                    Text(
                                        text = "Render Scale",
                                        fontSize = 15.sp,
                                        fontWeight = FontWeight.Medium,
                                        color = MiuixTheme.colorScheme.onSurface,
                                        modifier = Modifier.weight(1f)
                                    )
                                    Text(
                                        text = "${(captureScale * 100f).roundToInt()}%",
                                        fontSize = 13.5.sp,
                                        fontWeight = FontWeight.Medium,
                                        color = MiuixTheme.colorScheme.primary
                                    )
                                }
                                Slider(
                                    progress = ((captureScale - 0.50f) / 0.50f).coerceIn(0f, 1f),
                                    onProgressChange = { p ->
                                        captureScale = (0.50f + p * 0.50f).coerceIn(0.50f, 1.0f)
                                        presetIdx = 3
                                    },
                                    modifier = Modifier.padding(top = 8.dp)
                                )
                            }

                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 16.dp, vertical = 12.dp)
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    modifier = Modifier.fillMaxWidth()
                                ) {
                                    Text(
                                        text = "RCAS Sharpness",
                                        fontSize = 15.sp,
                                        fontWeight = FontWeight.Medium,
                                        color = MiuixTheme.colorScheme.onSurface,
                                        modifier = Modifier.weight(1f)
                                    )
                                    Text(
                                        text = if (sharpness <= 0.005f) "OFF" else "${(sharpness * 100f).roundToInt()}%",
                                        fontSize = 13.5.sp,
                                        fontWeight = FontWeight.Medium,
                                        color = MiuixTheme.colorScheme.primary
                                    )
                                }
                                Slider(
                                    progress = sharpness,
                                    onProgressChange = { p -> sharpness = p.coerceIn(0f, 1f); presetIdx = 3 },
                                    modifier = Modifier.padding(top = 8.dp)
                                )
                            }

                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable {
                                        splitFsr = !splitFsr
                                        presetIdx = 3
                                    }
                            ) {
                                BasicComponent(
                                    title = "Split A/B Wipe",
                                    summary = "Left = Raw · Right = Upscaled",
                                    rightActions = {
                                        Switch(
                                            checked = splitFsr,
                                            onCheckedChange = { splitFsr = it; presetIdx = 3 }
                                        )
                                    }
                                )
                            }
                        }
                    }
                }

                item(key = "diag") {
                    SmallTitle(text = "Diagnostics")
                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable(enabled = !selfTesting) { runSelfTest() }
                        ) {
                            BasicComponent(
                                title = "Zero-Copy Benchmark",
                                summary = "1440x810 -> 1080p loop test",
                                rightActions = {
                                    Text(
                                        text = if (selfTesting) "Running" else "Run ›",
                                        fontSize = 13.5.sp,
                                        fontWeight = FontWeight.Medium,
                                        color = MiuixTheme.colorScheme.primary
                                    )
                                }
                            )
                        }
                        Text(
                            text = logs.joinToString("\n"),
                            fontSize = 11.sp,
                            lineHeight = 16.sp,
                            fontFamily = FontFamily.Monospace,
                            color = MiuixTheme.colorScheme.onSurfaceVariantSummary,
                            modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp)
                        )
                    }
                }
            }
        }
    }

    private fun startLiveOverlay(context: Context) {
        if (!Settings.canDrawOverlays(context)) {
            appendLog("Grant 'Display over other apps' permission first.")
            context.startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:${context.packageName}")))
            return
        }
        val mpm = context.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        projectionLauncher.launch(mpm.createScreenCaptureIntent())
    }

    private fun runSelfTest() {
        selfTesting = true
        appendLog("Running 1440x810 -> 1080p benchmark...")
        thread {
            try {
                val (handle, msg) = FgNative.deployAndConnect(this)
                appendLog(msg)
                if (handle == 0L) return@thread

                val inW = 1440; val inH = 810; val outW = 1920; val outH = 1080
                val initRes = FgNative.nativeInitSession(handle, inW, inH, outW, outH)
                if (initRes[0] != 0f) {
                    appendLog("Init failed (${initRes[0]})")
                    FgNative.nativeStopAndClose(handle)
                    return@thread
                }

                val usage = HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or HardwareBuffer.USAGE_GPU_COLOR_OUTPUT
                val b0 = HardwareBuffer.create(inW, inH, HardwareBuffer.RGBA_8888, 1, usage)
                val b1 = HardwareBuffer.create(inW, inH, HardwareBuffer.RGBA_8888, 1, usage)
                val bO = HardwareBuffer.create(outW, outH, HardwareBuffer.RGBA_8888, 1, usage)

                val stepMode = when (runMode) { 1 -> 0; else -> upscaleAlgo }
                val stepFlags = (if (useNpuFlow && runMode != 2) FgOverlayService.FLAG_USE_NPU_FLOW else 0) or
                    FgOverlayService.packUpscaleBits(stepMode)
                repeat(15) { FgNative.nativeStepBuffers(handle, b0, b1, bO, sharpness, stepFlags) }

                val eng = DoubleArray(100)
                val rtt = DoubleArray(100)
                for (i in 0 until 100) {
                    val t0 = System.nanoTime()
                    val res = FgNative.nativeStepBuffers(handle, b0, b1, bO, sharpness, stepFlags)
                    val t1 = System.nanoTime()
                    if (res[0] != 0f) break
                    eng[i] = res[1].toDouble()
                    rtt[i] = (t1 - t0) / 1_000_000.0
                }
                eng.sort(); rtt.sort()
                appendLog("Avg: ${"%.2f".format(eng.average())} ms | Min: ${"%.2f".format(eng[0])} ms | RTT: ${"%.2f".format(rtt.average())} ms")

                b0.close(); b1.close(); bO.close()
                FgNative.nativeStopAndClose(handle)
            } finally {
                runOnUiThread { selfTesting = false }
            }
        }
    }
}
