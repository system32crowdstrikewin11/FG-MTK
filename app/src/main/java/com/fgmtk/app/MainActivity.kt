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
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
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
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import top.yukonga.miuix.kmp.basic.ButtonDefaults
import top.yukonga.miuix.kmp.basic.Card
import top.yukonga.miuix.kmp.basic.Slider
import top.yukonga.miuix.kmp.basic.Switch
import top.yukonga.miuix.kmp.basic.Text
import top.yukonga.miuix.kmp.basic.TextButton
import top.yukonga.miuix.kmp.theme.MiuixTheme
import top.yukonga.miuix.kmp.theme.darkColorScheme
import kotlin.concurrent.thread
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {

    private val logs = mutableStateListOf(
        "Official profile: MDLA 5.0 (RIFE v4.17L) + SGSR v1 · 75% -> 1080p.",
        "Turn Upscaling OFF for pure 100% Native FG-Only mode."
    )

    // Preset: 0 = Official, 1 = FG Only, 2 = Quality, 3 = Custom
    private var presetIdx by mutableIntStateOf(0)
    private var targetMode by mutableIntStateOf(0)      // 0 = 2x Frame Gen, 1 = Upscale Only
    private var useNpuFlow by mutableStateOf(true)      // true = MDLA 5.0 RIFE v4.17L, false = GPU Flow
    private var upscaleEnabled by mutableStateOf(true)  // false = FG Only (upscaleMode = 0)
    private var upscaleAlgo by mutableIntStateOf(1)     // 1 = SGSR v1, 2 = FSR 1
    private var outCapDim by mutableIntStateOf(1920)    // 0 = Native, 1920 = 1080p, 1600 = 900p
    private var captureScale by mutableFloatStateOf(0.75f)
    private var sharpness by mutableFloatStateOf(0.55f)
    private var splitFsr by mutableStateOf(false)

    private var selfTesting by mutableStateOf(false)
    private var overlayRunning by mutableStateOf(FgOverlayService.isRunning)

    private val effectiveUpscaleMode: Int
        get() = if (!upscaleEnabled && targetMode == 0) 0 else upscaleAlgo

    private val projectionLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { res ->
        if (res.resultCode == RESULT_OK && res.data != null) {
            val upMode = effectiveUpscaleMode
            val svc = Intent(this, FgOverlayService::class.java).apply {
                putExtra(FgOverlayService.EXTRA_RESULT_CODE, res.resultCode)
                putExtra(FgOverlayService.EXTRA_DATA, res.data)
                putExtra(FgOverlayService.EXTRA_SHARPNESS, if (upMode == 0) 0f else sharpness)
                putExtra(FgOverlayService.EXTRA_CAPTURE_SCALE, if (upMode == 0) 1.0f else captureScale)
                putExtra(FgOverlayService.EXTRA_OUT_CAP, outCapDim)
                putExtra(FgOverlayService.EXTRA_UPSCALE_MODE, upMode)
                putExtra(FgOverlayService.EXTRA_TARGET_MODE, targetMode)
                putExtra(FgOverlayService.EXTRA_SPLIT_FSR, if (upMode == 0) false else splitFsr)
                putExtra(FgOverlayService.EXTRA_USE_NPU, useNpuFlow)
            }
            startForegroundService(svc)
            overlayRunning = true
            val upName = when (upMode) { 1 -> "SGSR v1"; 2 -> "FSR 1"; else -> "FG Only" }
            val capName = if (outCapDim == 0) "Native" else "${outCapDim}p"
            appendLog("Started ${if (targetMode == 0) "2x FG" else "Upscale Only"} | $upName | $capName")
        } else {
            appendLog("Screen capture cancelled")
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
            0 -> { // Official Recommended
                targetMode = 0; useNpuFlow = true; upscaleEnabled = true; upscaleAlgo = 1
                outCapDim = 1920; captureScale = 0.75f; sharpness = 0.55f; splitFsr = false
                appendLog("Profile: Official (MDLA 5.0 RIFE v4.17L + SGSR v1)")
            }
            1 -> { // FG Only (zero upscaling overhead)
                targetMode = 0; useNpuFlow = true; upscaleEnabled = false
                outCapDim = 1920; captureScale = 1.0f; sharpness = 0f; splitFsr = false
                appendLog("Profile: FG Only (MDLA 5.0 RIFE v4.17L · 100% Native)")
            }
            2 -> { // Quality
                targetMode = 0; useNpuFlow = true; upscaleEnabled = true; upscaleAlgo = 2
                outCapDim = 0; captureScale = 0.80f; sharpness = 0.65f; splitFsr = false
                appendLog("Profile: Quality (MDLA 5.0 + FSR 1 · 80% -> Native)")
            }
        }
    }

    private fun appendLog(line: String) {
        runOnUiThread {
            logs.add(line)
            if (logs.size > 50) logs.removeAt(0)
        }
    }

    @Composable
    private fun SectionTitle(title: String) {
        Text(
            text = title,
            fontSize = 12.sp,
            fontWeight = FontWeight.Medium,
            color = Color(0xFF8E929B),
            modifier = Modifier.padding(start = 6.dp, top = 4.dp, bottom = 2.dp)
        )
    }

    @Composable
    private fun SegmentedPills(
        options: List<String>,
        selectedIndex: Int,
        onSelect: (Int) -> Unit,
        modifier: Modifier = Modifier
    ) {
        Row(
            modifier = modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(10.dp))
                .background(Color(0xFF14161C))
                .padding(3.dp),
            horizontalArrangement = Arrangement.spacedBy(3.dp)
        ) {
            options.forEachIndexed { idx, label ->
                val active = idx == selectedIndex
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(34.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (active) Color(0xFF2F7CF6) else Color.Transparent)
                        .clickable { onSelect(idx) },
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = label,
                        fontSize = 12.sp,
                        fontWeight = if (active) FontWeight.SemiBold else FontWeight.Medium,
                        color = if (active) Color.White else Color(0xFFB5BAC4),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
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
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            // Header
            Text(
                text = "FG-MTK",
                fontSize = 28.sp,
                fontWeight = FontWeight.SemiBold,
                color = Color(0xFFF3F4F6),
                modifier = Modifier.padding(start = 4.dp, top = 4.dp, bottom = 2.dp)
            )

            // Hero Status + Primary Action Card (OpenAirCursor style)
            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = PaddingValues(16.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Box(
                        modifier = Modifier
                            .size(9.dp)
                            .clip(CircleShape)
                            .background(if (overlayRunning) Color(0xFF22C55E) else Color(0xFF2F7CF6))
                    )
                    Spacer(modifier = Modifier.width(10.dp))
                    Column {
                        Text(
                            text = if (overlayRunning) "Frame Gen Active" else "Ready to Interpolate",
                            fontSize = 15.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = Color(0xFFF3F4F6)
                        )
                        Text(
                            text = if (overlayRunning) FgOverlayService.lastTelemetry else "Dimensity 8300 · MDLA 5.0 RIFE v4.17L",
                            fontSize = 12.sp,
                            color = Color(0xFF9CA3AF),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
                Spacer(modifier = Modifier.height(14.dp))
                TextButton(
                    text = if (overlayRunning) "Stop 120Hz Overlay" else "Start 120Hz Overlay",
                    onClick = {
                        if (overlayRunning) {
                            stopService(Intent(this@MainActivity, FgOverlayService::class.java))
                            overlayRunning = false
                            appendLog("Stopped. Last: ${FgOverlayService.lastTelemetry}")
                        } else {
                            startLiveOverlay()
                        }
                    },
                    modifier = Modifier.fillMaxWidth().height(44.dp),
                    colors = ButtonDefaults.textButtonColorsPrimary()
                )
            }

            // Profile
            SectionTitle("Profile")
            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = PaddingValues(14.dp)
            ) {
                SegmentedPills(
                    options = listOf("Official", "FG Only", "Quality", "Custom"),
                    selectedIndex = presetIdx,
                    onSelect = { idx -> if (idx < 3) applyPreset(idx) else presetIdx = 3 }
                )
            }

            // Frame Generation
            SectionTitle("Frame Generation")
            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = PaddingValues(14.dp)
            ) {
                Text("Target Mode", fontSize = 13.sp, fontWeight = FontWeight.Medium, color = Color(0xFFF3F4F6))
                Spacer(modifier = Modifier.height(6.dp))
                SegmentedPills(
                    options = listOf("2x Frame Gen", "Upscale Only"),
                    selectedIndex = targetMode,
                    onSelect = {
                        targetMode = it
                        if (it == 1) upscaleEnabled = true
                        presetIdx = 3
                    }
                )
                if (targetMode == 0) {
                    Spacer(modifier = Modifier.height(12.dp))
                    Text("Flow Backend", fontSize = 13.sp, fontWeight = FontWeight.Medium, color = Color(0xFFF3F4F6))
                    Spacer(modifier = Modifier.height(6.dp))
                    SegmentedPills(
                        options = listOf("MDLA 5.0 (NPU)", "GPU Flow"),
                        selectedIndex = if (useNpuFlow) 0 else 1,
                        onSelect = { useNpuFlow = (it == 0); presetIdx = 3 }
                    )
                }
                Spacer(modifier = Modifier.height(12.dp))
                Text("Output Resolution", fontSize = 13.sp, fontWeight = FontWeight.Medium, color = Color(0xFFF3F4F6))
                Spacer(modifier = Modifier.height(6.dp))
                val capIdx = when (outCapDim) { 0 -> 0; 1920 -> 1; else -> 2 }
                SegmentedPills(
                    options = listOf("Native", "1080p Cap", "900p Cap"),
                    selectedIndex = capIdx,
                    onSelect = { idx ->
                        outCapDim = when (idx) { 0 -> 0; 1 -> 1920; else -> 1600 }
                        presetIdx = 3
                    }
                )
            }

            // Upscaling (Optional)
            SectionTitle("Upscaling")
            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = PaddingValues(14.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Spatial Upscaling", fontSize = 14.sp, fontWeight = FontWeight.Medium, color = Color(0xFFF3F4F6))
                        Text(
                            text = if (upscaleEnabled) "Active on T0.5 & T1 frames" else "Disabled (pure FG-Only, 100% native)",
                            fontSize = 12.sp,
                            color = Color(0xFF9CA3AF)
                        )
                    }
                    Switch(
                        checked = upscaleEnabled,
                        onCheckedChange = {
                            if (targetMode == 0) {
                                upscaleEnabled = it
                                presetIdx = 3
                            }
                        }
                    )
                }

                if (upscaleEnabled) {
                    Spacer(modifier = Modifier.height(12.dp))
                    SegmentedPills(
                        options = listOf("SGSR v1", "FSR 1", "FSR 3*"),
                        selectedIndex = if (upscaleAlgo == 1) 0 else 1,
                        onSelect = { idx ->
                            if (idx == 2) {
                                appendLog("FSR 3 offline Vulkan layer hook is next in pipeline.")
                            } else {
                                upscaleAlgo = if (idx == 0) 1 else 2
                                presetIdx = 3
                            }
                        }
                    )

                    Spacer(modifier = Modifier.height(14.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text("Render Scale", fontSize = 13.sp, color = Color(0xFFF3F4F6))
                        Text("${(captureScale * 100).roundToInt()}%", fontSize = 13.sp, color = Color(0xFF38BDF8))
                    }
                    Spacer(modifier = Modifier.height(6.dp))
                    Slider(
                        progress = ((captureScale - 0.50f) / 0.50f).coerceIn(0f, 1f),
                        onProgressChange = { p ->
                            captureScale = (0.50f + p * 0.50f).coerceIn(0.50f, 1.0f)
                            presetIdx = 3
                        },
                        modifier = Modifier.fillMaxWidth()
                    )

                    Spacer(modifier = Modifier.height(12.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text("RCAS Sharpness", fontSize = 13.sp, color = Color(0xFFF3F4F6))
                        Text(
                            text = if (sharpness <= 0.005f) "OFF" else "${(sharpness * 100).roundToInt()}%",
                            fontSize = 13.sp,
                            color = Color(0xFF38BDF8)
                        )
                    }
                    Spacer(modifier = Modifier.height(6.dp))
                    Slider(
                        progress = sharpness,
                        onProgressChange = { p -> sharpness = p.coerceIn(0f, 1f); presetIdx = 3 },
                        modifier = Modifier.fillMaxWidth()
                    )

                    Spacer(modifier = Modifier.height(12.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text("Split A/B Wipe", fontSize = 13.sp, fontWeight = FontWeight.Medium, color = Color(0xFFF3F4F6))
                            Text("Left = Raw · Right = Upscaled", fontSize = 11.sp, color = Color(0xFF9CA3AF))
                        }
                        Switch(
                            checked = splitFsr,
                            onCheckedChange = { splitFsr = it; presetIdx = 3 }
                        )
                    }
                }
            }

            // Diagnostics & Telemetry
            SectionTitle("Diagnostics")
            Card(
                modifier = Modifier.fillMaxWidth(),
                insideMargin = PaddingValues(14.dp)
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable(enabled = !selfTesting) { runSelfTest() }
                        .padding(vertical = 4.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column {
                        Text("Zero-Copy Benchmark", fontSize = 14.sp, fontWeight = FontWeight.Medium, color = Color(0xFFF3F4F6))
                        Text("1440x810 -> 1080p MDLA / GPU test", fontSize = 12.sp, color = Color(0xFF9CA3AF))
                    }
                    Text(
                        text = if (selfTesting) "Running..." else "Run >",
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium,
                        color = Color(0xFF38BDF8)
                    )
                }
                Spacer(modifier = Modifier.height(10.dp))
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
        appendLog("--- 1440x810 -> 1080p Self-Test ---")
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

                val upMode = effectiveUpscaleMode
                val stepFlags = (if (useNpuFlow) FgOverlayService.FLAG_USE_NPU_FLOW else 0) or
                    FgOverlayService.packUpscaleBits(upMode)
                repeat(15) { FgNative.nativeStepBuffers(handle, b0, b1, bO, sharpness, stepFlags) }

                val rtt = DoubleArray(100)
                val eng = DoubleArray(100)
                for (i in 0 until 100) {
                    val t0 = System.nanoTime()
                    val res = FgNative.nativeStepBuffers(handle, b0, b1, bO, sharpness, stepFlags)
                    val t1 = System.nanoTime()
                    if (res[0] != 0f) break
                    eng[i] = res[1].toDouble()
                    rtt[i] = (t1 - t0) / 1_000_000.0
                }
                eng.sort(); rtt.sort()
                val upName = when (upMode) { 1 -> "SGSR1"; 2 -> "FSR1"; else -> "FG-Only" }
                val tag = "${if (useNpuFlow) "MDLA" else "GPU"}+$upName"
                appendLog("$tag: avg=${"%.2f".format(eng.average())}ms | min=${"%.2f".format(eng[0])}ms | RTT=${"%.2f".format(rtt.average())}ms")

                b0.close(); b1.close(); bO.close()
                FgNative.nativeStopAndClose(handle)
            } finally {
                runOnUiThread { selfTesting = false }
            }
        }
    }
}
