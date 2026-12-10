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
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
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

private data class DropdownOption(
    val title: String,
    val subtitle: String,
    val enabled: Boolean = true
)

class MainActivity : ComponentActivity() {

    // 0 = FG + Upscale, 1 = FG Only, 2 = Upscale Only
    private var runMode by mutableIntStateOf(0)
    // 0 = Official, 1 = FG Only, 2 = Quality, 3 = Custom
    private var presetIdx by mutableIntStateOf(0)
    private var useNpuFlow by mutableStateOf(true)
    private var upscaleAlgo by mutableIntStateOf(1) // 1 = SGSR v1, 2 = FSR 1
    private var outCapDim by mutableIntStateOf(-1)  // -1 = Auto Game Res, 0 = Native, 1920 = 1080p, 1600 = 900p
    private var captureScale by mutableFloatStateOf(0.75f)
    private var sharpness by mutableFloatStateOf(0.55f)
    private var splitFsr by mutableStateOf(false)

    private var selfTesting by mutableStateOf(false)
    private var overlayRunning by mutableStateOf(FgOverlayService.isRunning)

    private val logs = mutableStateListOf(
        "Official: FG + Upscale (MDLA 5.0 RIFE v4.17L + SGSR v1 · Auto Game Res)."
    )

    private val projectionLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { res ->
        if (res.resultCode == RESULT_OK && res.data != null) {
            val svcTargetMode = if (runMode == 2) 1 else 0
            val svcUpscaleMode = if (runMode == 1) 0 else upscaleAlgo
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
            appendLog("Started ${modeLabel(runMode)} · ${pipelineTag()}")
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
        else -> "FG + Upscale"
    }

    private fun capLabel(cap: Int): String = when (cap) {
        -1 -> "Auto (Game Res)"
        0 -> "Native"
        1920 -> "1080p Cap"
        else -> "900p Cap"
    }

    private fun pipelineTag(): String {
        val fg = if (useNpuFlow) "MDLA 5.0" else "GPU Flow"
        val up = if (upscaleAlgo == 1) "SGSR v1" else "FSR 1"
        return when (runMode) {
            1 -> "$fg · 100% Native"
            2 -> "$up · ${(captureScale * 100f).roundToInt()}% scale"
            else -> "$fg + $up · ${(captureScale * 100f).roundToInt()}%"
        }
    }

    private fun applyPreset(idx: Int) {
        presetIdx = idx
        when (idx) {
            0 -> {
                runMode = 0; useNpuFlow = true; upscaleAlgo = 1
                outCapDim = -1; captureScale = 0.75f; sharpness = 0.55f; splitFsr = false
                appendLog("Profile: Official (FG + SGSR v1 · MDLA 5.0)")
            }
            1 -> {
                runMode = 1; useNpuFlow = true; upscaleAlgo = 1
                outCapDim = -1; captureScale = 1.0f; sharpness = 0f; splitFsr = false
                appendLog("Profile: FG Only (MDLA 5.0 · 100% Native)")
            }
            2 -> {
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
        val hasFg = runMode != 2
        val hasUpscale = runMode != 1

        val modeOptions = remember {
            listOf(
                DropdownOption("FG + Upscale", "2x frame gen with spatial upscaling"),
                DropdownOption("FG Only", "Pure 2x frame gen · 100% native scale"),
                DropdownOption("Upscale Only", "Spatial upscaling · 0 ms FG latency")
            )
        }
        val presetOptions = remember {
            listOf(
                DropdownOption("Official", "MDLA 5.0 + SGSR v1 · Auto Game Res"),
                DropdownOption("FG Only", "MDLA 5.0 · 100% native, zero upscaler"),
                DropdownOption("Quality", "MDLA 5.0 + FSR 1 · 80% to Native"),
                DropdownOption("Custom", "Manual engine configuration")
            )
        }
        val flowOptions = remember {
            listOf(
                DropdownOption("MDLA 5.0 (NPU)", "RIFE v4.17L · clean motion, zero GPU load"),
                DropdownOption("GPU Flow", "Mali-G615 block flow · low latency")
            )
        }
        val capOptions = remember {
            listOf(
                DropdownOption("Auto (Game Res)", "Matches active game buffer resolution"),
                DropdownOption("Native", "Full display panel resolution"),
                DropdownOption("1080p Cap", "1920px long edge cap"),
                DropdownOption("900p Cap", "1600px long edge cap")
            )
        }
        val algoOptions = remember {
            listOf(
                DropdownOption("SGSR v1", "Fast 5-tap edge upscaler (~1.0-1.6 ms)"),
                DropdownOption("FSR 1", "12-tap EASU + RCAS (sharper, heavier)"),
                DropdownOption("FSR 3 (Soon)", "Offline VK_LAYER_FGMTK_fsr3 hook", enabled = false)
            )
        }

        val capIdx = when (outCapDim) {
            -1 -> 0
            0 -> 1
            1920 -> 2
            else -> 3
        }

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
                    HyperHeroBanner(
                        runMode = runMode,
                        overlayRunning = overlayRunning,
                        headlineValue = if (runMode == 2) "60" else "120",
                        headlineUnit = if (runMode == 2) "Hz  Upscale" else "Hz  2x FG",
                        subtitle = if (overlayRunning) FgOverlayService.lastTelemetry else "${modeLabel(runMode)} | ${pipelineTag()}",
                        onAction = {
                            if (overlayRunning) {
                                context.stopService(Intent(context, FgOverlayService::class.java))
                                overlayRunning = false
                                appendLog("Stopped. Last: ${FgOverlayService.lastTelemetry}")
                            } else {
                                startLiveOverlay(context)
                            }
                        }
                    )
                }

                item(key = "mode_card") {
                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp, vertical = 6.dp)
                    ) {
                        HyperDropdownRow(
                            title = "Current mode",
                            options = modeOptions,
                            selectedIndex = runMode,
                            isDark = isDark,
                            onSelect = { idx ->
                                runMode = idx
                                presetIdx = 3
                            }
                        )
                        HyperDropdownRow(
                            title = "Profile",
                            options = presetOptions,
                            selectedIndex = presetIdx,
                            isDark = isDark,
                            onSelect = { idx ->
                                if (idx < 3) applyPreset(idx) else presetIdx = 3
                            }
                        )
                        AnimatedVisibility(
                            visible = hasFg,
                            enter = expandVertically(tween(220)) + fadeIn(tween(180)),
                            exit = shrinkVertically(tween(200)) + fadeOut(tween(150))
                        ) {
                            HyperDropdownRow(
                                title = "Flow engine",
                                options = flowOptions,
                                selectedIndex = if (useNpuFlow) 0 else 1,
                                isDark = isDark,
                                onSelect = { idx ->
                                    useNpuFlow = (idx == 0)
                                    presetIdx = 3
                                }
                            )
                        }
                        HyperDropdownRow(
                            title = "Output resolution",
                            options = capOptions,
                            selectedIndex = capIdx,
                            isDark = isDark,
                            onSelect = { idx ->
                                outCapDim = when (idx) {
                                    0 -> -1
                                    1 -> 0
                                    2 -> 1920
                                    else -> 1600
                                }
                                presetIdx = 3
                            }
                        )
                    }
                }

                item(key = "upscaling_section") {
                    AnimatedVisibility(
                        visible = hasUpscale,
                        enter = expandVertically(tween(240)) + fadeIn(tween(200)),
                        exit = shrinkVertically(tween(200)) + fadeOut(tween(160))
                    ) {
                        Column {
                            SmallTitle(text = "Upscaling")
                            Card(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 12.dp)
                            ) {
                                HyperDropdownRow(
                                    title = "Upscaler",
                                    options = algoOptions,
                                    selectedIndex = if (upscaleAlgo == 1) 0 else 1,
                                    isDark = isDark,
                                    onSelect = { idx ->
                                        if (idx == 0 || idx == 1) {
                                            upscaleAlgo = idx + 1
                                            presetIdx = 3
                                        }
                                    }
                                )

                                HyperSliderRow(
                                    title = "Render scale",
                                    summary = "Input capture scale before spatial upscaling",
                                    valueText = "${(captureScale * 100f).roundToInt()}%",
                                    progress = ((captureScale - 0.50f) / 0.50f).coerceIn(0f, 1f),
                                    onProgressChange = { p ->
                                        captureScale = (0.50f + p * 0.50f).coerceIn(0.50f, 1.0f)
                                        presetIdx = 3
                                    }
                                )

                                HyperSliderRow(
                                    title = "RCAS sharpness",
                                    summary = "Contrast-adaptive edge sharpening pass",
                                    valueText = if (sharpness <= 0.005f) "Off" else "${(sharpness * 100f).roundToInt()}%",
                                    progress = sharpness,
                                    onProgressChange = { p ->
                                        sharpness = p.coerceIn(0f, 1f)
                                        presetIdx = 3
                                    }
                                )

                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clickable {
                                            splitFsr = !splitFsr
                                            presetIdx = 3
                                        }
                                ) {
                                    BasicComponent(
                                        title = "Split A/B wipe",
                                        summary = "Left = Raw capture · Right = Upscaled",
                                        rightActions = {
                                            Switch(
                                                checked = splitFsr,
                                                onCheckedChange = { checked ->
                                                    splitFsr = checked
                                                    presetIdx = 3
                                                }
                                            )
                                        }
                                    )
                                }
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
                                summary = "1440x810 -> 1080p MDLA / GPU loop",
                                rightActions = {
                                    Row(
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(4.dp)
                                    ) {
                                        Text(
                                            text = if (selfTesting) "Running" else "Run",
                                            fontSize = 13.5.sp,
                                            fontWeight = FontWeight.Medium,
                                            color = MiuixTheme.colorScheme.primary
                                        )
                                        Text(
                                            text = "›",
                                            fontSize = 20.sp,
                                            color = MiuixTheme.colorScheme.onSurfaceVariantSummary
                                        )
                                    }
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
            context.startActivity(
                Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:${context.packageName}"))
            )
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

                val stepMode = if (runMode == 1) 0 else upscaleAlgo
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

@Composable
private fun HyperHeroBanner(
    runMode: Int,
    overlayRunning: Boolean,
    headlineValue: String,
    headlineUnit: String,
    subtitle: String,
    onAction: () -> Unit
) {
    // HyperOS Battery card color-morphing: Green (Balanced/FG+Up), Blue (Performance/FG Only), Amber (Upscale Only)
    val targetFill = when (runMode) {
        1 -> Color(0xFF2574F5)
        2 -> Color(0xFFE59B1A)
        else -> Color(0xFF1DB954)
    }
    val targetTrack = when (runMode) {
        1 -> Color(0xFF0E2954)
        2 -> Color(0xFF472D06)
        else -> Color(0xFF0A3B1B)
    }
    val targetFraction = when {
        overlayRunning -> 1.0f
        runMode == 1 -> 0.72f
        runMode == 2 -> 0.56f
        else -> 0.82f
    }

    val fillColor by animateColorAsState(
        targetValue = targetFill,
        animationSpec = tween(durationMillis = 360, easing = FastOutSlowInEasing),
        label = "heroFill"
    )
    val trackColor by animateColorAsState(
        targetValue = targetTrack,
        animationSpec = tween(durationMillis = 360, easing = FastOutSlowInEasing),
        label = "heroTrack"
    )
    val fillFraction by animateFloatAsState(
        targetValue = targetFraction,
        animationSpec = tween(durationMillis = 420, easing = FastOutSlowInEasing),
        label = "heroFraction"
    )

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 12.dp, vertical = 6.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(108.dp)
                .clip(RoundedCornerShape(18.dp))
                .background(trackColor)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxHeight()
                    .fillMaxWidth(fillFraction)
                    .background(fillColor)
            )
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(horizontal = 20.dp, vertical = 16.dp),
                verticalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.Bottom,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = headlineValue,
                        fontSize = 36.sp,
                        fontWeight = FontWeight.Medium,
                        color = Color.White,
                        lineHeight = 38.sp
                    )
                    Text(
                        text = headlineUnit,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Normal,
                        color = Color.White.copy(alpha = 0.92f),
                        modifier = Modifier.padding(bottom = 5.dp)
                    )
                }
                Text(
                    text = subtitle,
                    fontSize = 12.5.sp,
                    color = Color.White.copy(alpha = 0.86f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }

        val btnBg by animateColorAsState(
            targetValue = if (overlayRunning) Color(0xFFFF453A) else fillColor,
            animationSpec = tween(300),
            label = "btnColor"
        )
        Box(
            contentAlignment = Alignment.Center,
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(btnBg)
                .clickable(onClick = onAction)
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

@Composable
private fun HyperDropdownRow(
    title: String,
    options: List<DropdownOption>,
    selectedIndex: Int,
    isDark: Boolean,
    onSelect: (Int) -> Unit
) {
    var expanded by remember { mutableStateOf(false) }
    val current = options.getOrNull(selectedIndex)?.title ?: ""

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .clickable { expanded = true }
    ) {
        BasicComponent(
            title = title,
            rightActions = {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = current,
                        fontSize = 13.5.sp,
                        color = MiuixTheme.colorScheme.onSurfaceVariantSummary
                    )
                    DoubleChevronIcon(color = MiuixTheme.colorScheme.onSurfaceVariantSummary)
                }
            }
        )
    }

    if (expanded) {
        Dialog(
            onDismissRequest = { expanded = false },
            properties = DialogProperties(usePlatformDefaultWidth = false)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black.copy(alpha = 0.42f))
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null
                    ) { expanded = false }
                    .padding(horizontal = 18.dp),
                contentAlignment = Alignment.CenterEnd
            ) {
                val menuBg = if (isDark) Color(0xFF222429) else Color(0xFFFFFFFF)
                val primary = MiuixTheme.colorScheme.primary
                Column(
                    modifier = Modifier
                        .widthIn(min = 228.dp, max = 280.dp)
                        .clip(RoundedCornerShape(18.dp))
                        .background(menuBg)
                        .clickable(
                            interactionSource = remember { MutableInteractionSource() },
                            indication = null
                        ) {}
                        .padding(vertical = 6.dp)
                ) {
                    options.forEachIndexed { idx, opt ->
                        val selected = idx == selectedIndex
                        val rowBg = if (selected) primary.copy(alpha = 0.14f) else Color.Transparent
                        val titleColor = when {
                            !opt.enabled -> MiuixTheme.colorScheme.onSurfaceVariantSummary.copy(alpha = 0.45f)
                            selected -> primary
                            else -> MiuixTheme.colorScheme.onSurface
                        }
                        val subColor = when {
                            !opt.enabled -> MiuixTheme.colorScheme.onSurfaceVariantSummary.copy(alpha = 0.38f)
                            selected -> primary.copy(alpha = 0.85f)
                            else -> MiuixTheme.colorScheme.onSurfaceVariantSummary
                        }

                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(rowBg)
                                .clickable(enabled = opt.enabled) {
                                    expanded = false
                                    onSelect(idx)
                                }
                                .padding(horizontal = 18.dp, vertical = 12.dp)
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = opt.title,
                                    fontSize = 15.sp,
                                    fontWeight = if (selected) FontWeight.Medium else FontWeight.Normal,
                                    color = titleColor
                                )
                                Spacer(modifier = Modifier.height(2.dp))
                                Text(
                                    text = opt.subtitle,
                                    fontSize = 12.sp,
                                    color = subColor
                                )
                            }
                            if (selected) {
                                Spacer(modifier = Modifier.width(10.dp))
                                CheckmarkIcon(color = primary)
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun HyperSliderRow(
    title: String,
    summary: String,
    valueText: String,
    progress: Float,
    onProgressChange: (Float) -> Unit
) {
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
                text = title,
                fontSize = 15.sp,
                fontWeight = FontWeight.Medium,
                color = MiuixTheme.colorScheme.onSurface,
                modifier = Modifier.weight(1f)
            )
            Text(
                text = valueText,
                fontSize = 13.5.sp,
                fontWeight = FontWeight.Medium,
                color = MiuixTheme.colorScheme.primary
            )
        }
        Spacer(modifier = Modifier.height(2.dp))
        Text(
            text = summary,
            fontSize = 12.5.sp,
            color = MiuixTheme.colorScheme.onSurfaceVariantSummary
        )
        Slider(
            progress = progress,
            onProgressChange = onProgressChange,
            modifier = Modifier.padding(top = 8.dp)
        )
    }
}

@Composable
private fun DoubleChevronIcon(color: Color) {
    Canvas(modifier = Modifier.size(12.dp)) {
        val w = size.width
        val h = size.height
        val stroke = Stroke(width = 1.6.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
        val up = Path().apply {
            moveTo(w * 0.22f, h * 0.40f)
            lineTo(w * 0.50f, h * 0.14f)
            lineTo(w * 0.78f, h * 0.40f)
        }
        val down = Path().apply {
            moveTo(w * 0.22f, h * 0.60f)
            lineTo(w * 0.50f, h * 0.86f)
            lineTo(w * 0.78f, h * 0.60f)
        }
        drawPath(up, color, style = stroke)
        drawPath(down, color, style = stroke)
    }
}

@Composable
private fun CheckmarkIcon(color: Color) {
    Canvas(modifier = Modifier.size(16.dp)) {
        val w = size.width
        val h = size.height
        val path = Path().apply {
            moveTo(w * 0.16f, h * 0.54f)
            lineTo(w * 0.40f, h * 0.78f)
            lineTo(w * 0.86f, h * 0.24f)
        }
        drawPath(
            path = path,
            color = color,
            style = Stroke(width = 2.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
        )
    }
}
