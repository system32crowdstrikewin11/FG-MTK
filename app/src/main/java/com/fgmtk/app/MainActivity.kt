package com.fgmtk.app
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.layout.heightIn

import android.content.Context
import android.content.Intent
import android.hardware.HardwareBuffer
import android.media.projection.MediaProjectionConfig
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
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

private data class DropdownOption(
    val title: String,
    val subtitle: String,
    val enabled: Boolean = true
)

private data class ActiveMenu(
    val options: List<DropdownOption>,
    val selectedIndex: Int,
    val onSelect: (Int) -> Unit
)

class MainActivity : ComponentActivity() {

    // 0 = FG + Upscale, 1 = FG Only, 2 = Upscale Only
    private var runMode by mutableIntStateOf(0)
    // 0 = Official, 1 = Super Res, 2 = FG Only, 3 = Quality, 4 = Custom
    private var presetIdx by mutableIntStateOf(0)
    private var useNpuFlow by mutableStateOf(true)
    private var upscaleAlgo by mutableIntStateOf(1) // 1 = SGSR v1, 2 = FSR 1
    private var superRes by mutableStateOf(false)   // true = Game Base Res -> Target Display Res
    private var outCapDim by mutableIntStateOf(-1)  // -1 = Auto Game Res, 0 = Native, 1920 = 1080p, 1600 = 900p
    private var captureScale by mutableFloatStateOf(0.75f)
    private var sharpness by mutableFloatStateOf(0.55f)
    private var splitFsr by mutableStateOf(false)

    private var selfTesting by mutableStateOf(false)
    private var overlayRunning by mutableStateOf(FgOverlayService.isRunning)
    private var zygiskHudRunning by mutableStateOf(ZygiskFpsOverlayService.isRunning)
    private var moduleStatus by mutableStateOf(ModuleStatus(false, false, false))
    private var scannedApps by mutableStateOf<List<ScannedAppInfo>>(emptyList())
    private var targetConfigs: Map<String, AppTargetConfig> by mutableStateOf(emptyMap())
    private var selectedTargetPkg by mutableStateOf("*")
    private var editorCfg by mutableStateOf(AppTargetConfig("*"))
    private var scanningApps by mutableStateOf(false)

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
            val svcSuperRes = if (runMode == 1) false else superRes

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
                putExtra(FgOverlayService.EXTRA_SUPER_RES, svcSuperRes)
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
        zygiskHudRunning = ZygiskFpsOverlayService.isRunning
        refreshZygiskManager(rescanApps = scannedApps.isEmpty())
    }

    private fun refreshZygiskManager(rescanApps: Boolean) {
        if (rescanApps) scanningApps = true
        thread {
            val st = ZygiskConfigManager.checkStatus()
            val cfgs = ZygiskConfigManager.readTargets()
            val apps = if (rescanApps) ZygiskConfigManager.scanInstalledApps(this) else scannedApps
            runOnUiThread {
                moduleStatus = st
                targetConfigs = cfgs
                if (rescanApps) {
                    scannedApps = apps
                    scanningApps = false
                }
                val activePkg = if (selectedTargetPkg == "*" && cfgs.keys.any { it != "*" }) {
                    cfgs.keys.first { it != "*" }
                } else {
                    selectedTargetPkg
                }
                selectedTargetPkg = activePkg
                editorCfg = cfgs[activePkg] ?: AppTargetConfig(packageName = activePkg, enabled = activePkg != "*")
            }
        }
    }

    private fun modeLabel(mode: Int): String = when (mode) {
        1 -> "FG Only"
        2 -> if (superRes) "Super Resolution" else "Upscale Only"
        else -> if (superRes) "FG + Super Res" else "FG + Upscale"
    }

    private fun capLabel(cap: Int): String = when (cap) {
        -1 -> if (superRes) "Native Panel" else "Auto (Game Res)"
        0 -> "Native Panel"
        1920 -> "1080p Cap"
        else -> "900p Cap"
    }

    private fun pipelineTag(): String {
        val fg = if (useNpuFlow) "MDLA 5.0" else "GPU Flow"
        val up = if (upscaleAlgo == 1) "SGSR v1" else "FSR 1"
        val scaleInfo = if (superRes) "Game -> ${capLabel(outCapDim)}" else "${(captureScale * 100f).roundToInt()}% scale"
        return when (runMode) {
            1 -> "$fg · 100% Native"
            2 -> "$up · $scaleInfo"
            else -> "$fg + $up · $scaleInfo"
        }
    }

    private fun applyPreset(idx: Int) {
        presetIdx = idx
        when (idx) {
            0 -> { // Official
                runMode = 0; useNpuFlow = true; upscaleAlgo = 1; superRes = false
                outCapDim = -1; captureScale = 0.75f; sharpness = 0.55f; splitFsr = false
                appendLog("Profile: Official (MDLA 5.0 + SGSR v1 · Auto Game Res)")
            }
            1 -> { // Super Res (Game Base -> Full Native Panel)
                runMode = 0; useNpuFlow = true; upscaleAlgo = 1; superRes = true
                outCapDim = 0; captureScale = 0.70f; sharpness = 0.60f; splitFsr = false
                appendLog("Profile: Super Res (Game Base Res -> Native Display · SGSR v1)")
            }
            2 -> { // FG Only
                runMode = 1; useNpuFlow = true; upscaleAlgo = 1; superRes = false
                outCapDim = -1; captureScale = 1.0f; sharpness = 0f; splitFsr = false
                appendLog("Profile: FG Only (MDLA 5.0 · 100% Native)")
            }
            3 -> { // Quality
                runMode = 0; useNpuFlow = true; upscaleAlgo = 2; superRes = true
                outCapDim = 0; captureScale = 0.75f; sharpness = 0.65f; splitFsr = false
                appendLog("Profile: Quality (MDLA 5.0 + FSR 1 Super Res -> Native)")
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

        var activeMenu by remember { mutableStateOf<ActiveMenu?>(null) }
        var renderMenu by remember { mutableStateOf<ActiveMenu?>(null) }

        fun openMenu(options: List<DropdownOption>, selected: Int, onSelect: (Int) -> Unit) {
            val m = ActiveMenu(options, selected, onSelect)
            renderMenu = m
            activeMenu = m
        }

        BackHandler(enabled = activeMenu != null) {
            activeMenu = null
        }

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
                DropdownOption("Super Res", "Upscale game base res -> Native display"),
                DropdownOption("FG Only", "MDLA 5.0 · 100% native, zero upscaler"),
                DropdownOption("Quality", "MDLA 5.0 + FSR 1 Super Res -> Native"),
                DropdownOption("Custom", "Manual engine configuration")
            )
        }
        val flowOptions = remember {
            listOf(
                DropdownOption("MDLA 5.0 (NPU)", "RIFE v4.17L · clean motion, zero GPU load"),
                DropdownOption("GPU Flow", "Mali-G615 block flow · low latency")
            )
        }
        val capOptions = remember(superRes) {
            listOf(
                DropdownOption(
                    if (superRes) "Auto (Native)" else "Auto (Game Res)",
                    if (superRes) "Target full display resolution" else "Matches active game buffer resolution"
                ),
                DropdownOption("Native Panel", "Full display resolution (e.g. 2712x1220)"),
                DropdownOption("1080p Cap", "1920px long edge target"),
                DropdownOption("900p Cap", "1600px long edge target")
            )
        }
        val scalingModeOptions = remember {
            listOf(
                DropdownOption("Dynamic Scale", "Capture at % below target to save GPU load"),
                DropdownOption("Super Resolution", "Capture game base res & upscale up to screen res")
            )
        }
        val algoOptions = remember {
            listOf(
                DropdownOption("SGSR v1", "Fast 5-tap edge upscaler (~1.0-1.6 ms)"),
                DropdownOption("FSR 1", "12-tap EASU + RCAS (sharper, heavier)")
            )
        }

        val capIdx = when (outCapDim) {
            -1 -> 0
            0 -> 1
            1920 -> 2
            else -> 3
        }

        val cardSpring = spring<androidx.compose.ui.unit.IntSize>(
            dampingRatio = 0.86f,
            stiffness = 420f
        )

        Box(modifier = Modifier.fillMaxSize()) {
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
                            superRes = superRes,
                            overlayRunning = overlayRunning,
                            headlineValue = if (runMode == 2) "60" else "120",
                            headlineUnit = when {
                                runMode == 2 && superRes -> "Hz  Super Res"
                                runMode == 2 -> "Hz  Upscale"
                                superRes -> "Hz  2x + SR"
                                else -> "Hz  2x FG"
                            },
                            subtitle = when {
                                overlayRunning -> FgOverlayService.lastTelemetry
                                targetConfigs.values.any { it.enabled } -> "ReZygisk Armed (${targetConfigs.values.count { it.enabled }} active)"
                                else -> "${modeLabel(runMode)} | ${pipelineTag()}"
                            },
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
                                .animateContentSize(animationSpec = cardSpring)
                        ) {
                            HyperDropdownRow(
                                title = "Current mode",
                                value = modeOptions[runMode].title,
                                onClick = {
                                    openMenu(modeOptions, runMode) { idx ->
                                        runMode = idx
                                        presetIdx = 4
                                    }
                                }
                            )
                            HyperDropdownRow(
                                title = "Profile",
                                value = presetOptions[presetIdx].title,
                                onClick = {
                                    openMenu(presetOptions, presetIdx) { idx ->
                                        if (idx < 4) applyPreset(idx) else presetIdx = 4
                                    }
                                }
                            )
                            AnimatedVisibility(
                                visible = hasFg,
                                enter = expandVertically(spring(dampingRatio = 0.85f, stiffness = 420f)) + fadeIn(tween(200)),
                                exit = shrinkVertically(spring(dampingRatio = 0.90f, stiffness = 450f)) + fadeOut(tween(150))
                            ) {
                                HyperDropdownRow(
                                    title = "Flow engine",
                                    value = flowOptions[if (useNpuFlow) 0 else 1].title,
                                    onClick = {
                                        openMenu(flowOptions, if (useNpuFlow) 0 else 1) { idx ->
                                            useNpuFlow = (idx == 0)
                                            presetIdx = 4
                                        }
                                    }
                                )
                            }
                            HyperDropdownRow(
                                title = if (superRes && hasUpscale) "Target resolution" else "Output resolution",
                                value = capOptions[capIdx].title,
                                onClick = {
                                    openMenu(capOptions, capIdx) { idx ->
                                        outCapDim = when (idx) {
                                            0 -> -1
                                            1 -> 0
                                            2 -> 1920
                                            else -> 1600
                                        }
                                        presetIdx = 4
                                    }
                                }
                            )
                        }
                    }

                    item(key = "upscaling_section") {
                        AnimatedVisibility(
                            visible = hasUpscale,
                            enter = expandVertically(spring(dampingRatio = 0.85f, stiffness = 380f)) + fadeIn(tween(220)),
                            exit = shrinkVertically(spring(dampingRatio = 0.90f, stiffness = 420f)) + fadeOut(tween(160))
                        ) {
                            Column {
                                SmallTitle(text = "Upscaling")
                                Card(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 12.dp)
                                        .animateContentSize(animationSpec = cardSpring)
                                ) {
                                    HyperDropdownRow(
                                        title = "Scaling mode",
                                        value = scalingModeOptions[if (superRes) 1 else 0].title,
                                        summary = if (superRes) "Game base res -> ${capLabel(outCapDim)}" else "Downscale to ${(captureScale * 100f).roundToInt()}% then reconstruct",
                                        onClick = {
                                            openMenu(scalingModeOptions, if (superRes) 1 else 0) { idx ->
                                                superRes = (idx == 1)
                                                if (superRes && outCapDim == -1) outCapDim = 0
                                                presetIdx = 4
                                            }
                                        }
                                    )
                                    HyperDropdownRow(
                                        title = "Upscaler",
                                        value = algoOptions[if (upscaleAlgo == 1) 0 else 1].title,
                                        onClick = {
                                            openMenu(algoOptions, if (upscaleAlgo == 1) 0 else 1) { idx ->
                                                if (idx == 0 || idx == 1) {
                                                    upscaleAlgo = idx + 1
                                                    presetIdx = 4
                                                }
                                            }
                                        }
                                    )

                                    AnimatedVisibility(
                                        visible = !superRes,
                                        enter = expandVertically(spring(dampingRatio = 0.85f, stiffness = 420f)) + fadeIn(tween(200)),
                                        exit = shrinkVertically(spring(dampingRatio = 0.90f, stiffness = 450f)) + fadeOut(tween(140))
                                    ) {
                                        HyperSliderRow(
                                            title = "Render scale",
                                            summary = "Input capture scale before spatial upscaling",
                                            valueText = "${(captureScale * 100f).roundToInt()}%",
                                            progress = ((captureScale - 0.50f) / 0.50f).coerceIn(0f, 1f),
                                            onProgressChange = { p ->
                                                captureScale = (0.50f + p * 0.50f).coerceIn(0.50f, 1.0f)
                                                presetIdx = 4
                                            }
                                        )
                                    }

                                    HyperSliderRow(
                                        title = "RCAS sharpness",
                                        summary = "Contrast-adaptive edge sharpening pass",
                                        valueText = if (sharpness <= 0.005f) "Off" else "${(sharpness * 100f).roundToInt()}%",
                                        progress = sharpness,
                                        onProgressChange = { p ->
                                            sharpness = p.coerceIn(0f, 1f)
                                            presetIdx = 4
                                        }
                                    )

                                    Box(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .clickable {
                                                splitFsr = !splitFsr
                                                presetIdx = 4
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
                                                        presetIdx = 4
                                                    }
                                                )
                                            }
                                        )
                                    }
                                }
                            }
                        }
                    }

                    
                    item(key = "zygisk_mgr") {
                        val globalCfg = targetConfigs["*"]
                        val globalOn = globalCfg?.enabled == true
                        val configuredCount = targetConfigs.values.count { it.packageName != "*" && it.enabled }
                        val selApp = scannedApps.firstOrNull { it.packageName == selectedTargetPkg }
                        val isSaved = targetConfigs.containsKey(selectedTargetPkg)

                        val statusText = when {
                            moduleStatus.layerMounted -> "Active"
                            moduleStatus.moduleInstalled -> "Reboot"
                            else -> "Not Flashed"
                        }
                        val statusColor = when {
                            moduleStatus.layerMounted -> Color(0xFF30D158)
                            moduleStatus.moduleInstalled -> Color(0xFFFF9F0A)
                            else -> Color(0xFFFF453A)
                        }

                        val appPickerOptions = remember(scannedApps, targetConfigs) {
                            val list = ArrayList<DropdownOption>()
                            list.add(
                                DropdownOption(
                                    title = "Global Default (*)",
                                    subtitle = if (targetConfigs["*"]?.enabled == true) "ON · Applies to all non-system apps" else "OFF · Fallback profile for Global Mode"
                                )
                            )
                            val sortedApps = scannedApps.sortedWith(
                                compareByDescending<ScannedAppInfo> { targetConfigs[it.packageName]?.enabled == true }
                                    .thenByDescending { targetConfigs.containsKey(it.packageName) }
                                    .thenByDescending { it.isGame }
                                    .thenBy { it.appLabel.lowercase() }
                            )
                            for (a in sortedApps) {
                                val cfg = targetConfigs[a.packageName]
                                val tag = when {
                                    cfg == null -> ""
                                    cfg.enabled -> "[ON] "
                                    else -> "[OFF] "
                                }
                                val libHint = a.detectedLibs.firstOrNull() ?: if (a.isGame) "Game" else "App"
                                list.add(DropdownOption("$tag${a.appLabel}", "${a.packageName} · $libHint"))
                            }
                            list
                        }
                        val appPickerPkgs = remember(scannedApps, targetConfigs) {
                            val pkgs = ArrayList<String>()
                            pkgs.add("*")
                            scannedApps.sortedWith(
                                compareByDescending<ScannedAppInfo> { targetConfigs[it.packageName]?.enabled == true }
                                    .thenByDescending { targetConfigs.containsKey(it.packageName) }
                                    .thenByDescending { it.isGame }
                                    .thenBy { it.appLabel.lowercase() }
                            ).forEach { pkgs.add(it.packageName) }
                            pkgs
                        }
                        val curAppIdx = appPickerPkgs.indexOf(selectedTargetPkg).coerceAtLeast(0)

                        val apiValues = remember(selApp) {
                            val vals = ArrayList<String>()
                            vals.add("auto")
                            vals.add("vulkan")
                            vals.add("opengl")
                            selApp?.detectedLibs?.take(4)?.forEach { lib -> vals.add(lib) }
                            vals
                        }
                        val apiOptions = remember(selApp) {
                            val opts = ArrayList<DropdownOption>()
                            opts.add(DropdownOption("Auto (Vulkan + OpenGL ES)", "Direct swapchain hook · zero API fallback"))
                            opts.add(DropdownOption("Vulkan Only", "Direct vkCreateSwapchainKHR / vkQueuePresentKHR hook"))
                            opts.add(DropdownOption("OpenGL ES Only", "Direct eglSwapBuffers hook"))
                            selApp?.detectedLibs?.take(4)?.forEach { lib ->
                                opts.add(DropdownOption("(Lib) $lib", "Detected native library in ${selApp.appLabel}"))
                            }
                            opts
                        }
                        val curApiIdx = apiValues.indexOf(editorCfg.api).coerceAtLeast(0)

                        val backendValues = listOf("npu", "gpu")
                        val backendOptions = remember {
                            listOf(
                                DropdownOption("MDLA 5.0 NPU (Recommended)", "Zero-copy AHardwareBuffer IPC to fgmtkd (IFNet)"),
                                DropdownOption("Mali-G615 GPU Flow", "2-level pyramid optical flow + AFBC warp")
                            )
                        }
                        val curBackendIdx = backendValues.indexOf(editorCfg.backend).coerceAtLeast(0)

                        val presetValues = listOf("60to120", "45to90", "40to120", "30to60", "auto")
                        val presetOptions = remember {
                            listOf(
                                DropdownOption("60fps -> 120fps", "Half-RR 16.67 ms input cap (Recommended)"),
                                DropdownOption("45fps -> 90fps", "22.22 ms input cap"),
                                DropdownOption("40fps -> 120fps", "25.00 ms input cap"),
                                DropdownOption("30fps -> 60fps", "33.33 ms input cap"),
                                DropdownOption("Auto Uncapped", "Dynamic pacing within FPS threshold")
                            )
                        }
                        val curPresetIdx = presetValues.indexOf(editorCfg.preset).coerceAtLeast(0)

                        val presentValues = listOf("fifo", "mailbox", "app")
                        val presentOptions = remember {
                            listOf(
                                DropdownOption("FIFO (Hard Vsync)", "Prevents frame skipping (Recommended)"),
                                DropdownOption("Mailbox", "Lowest latency, may drop synth frames"),
                                DropdownOption("Application Controlled", "Keep game default VkPresentModeKHR")
                            )
                        }
                        val curPresentIdx = presentValues.indexOf(editorCfg.present).coerceAtLeast(0)

                        val threshPairs = listOf(22 to 105, 30 to 110, 15 to 115, 10 to 240)
                        val threshOptions = remember {
                            listOf(
                                DropdownOption("22 - 105 FPS (Default)", "Bypass when FPS is too low or already ~120"),
                                DropdownOption("30 - 110 FPS (Strict)", "Avoids artifacts during heavy drops"),
                                DropdownOption("15 - 115 FPS (Wide)", "Keep frame gen active across wider FPS"),
                                DropdownOption("Disabled (Always On)", "10 - 240 FPS range")
                            )
                        }
                        val curThreshIdx = threshPairs.indexOfFirst { it.first == editorCfg.minFps && it.second == editorCfg.maxFps }.coerceAtLeast(0)

                        val sharpVals = listOf(0.0f, 0.25f, 0.50f, 0.75f, 1.0f)
                        val sharpOptions = remember {
                            listOf(
                                DropdownOption("Off (0%)", "Pure optical-flow interpolation"),
                                DropdownOption("Low (25%)", "Subtle RCAS edge crispness (Default)"),
                                DropdownOption("Medium (50%)", "Balanced sharpening"),
                                DropdownOption("High (75%)", "Strong edge enhancement"),
                                DropdownOption("Max (100%)", "Maximum RCAS sharpening")
                            )
                        }
                        val curSharpIdx = sharpVals.indices.minByOrNull { kotlin.math.abs(sharpVals[it] - editorCfg.sharpen) } ?: 1

                        val upscaleValues = listOf("off", "sgsr1")
                        val upscaleOptions = remember {
                            listOf(
                                DropdownOption("Off", "Direct swapchain copy + RCAS"),
                                DropdownOption("SGSR v1", "Qualcomm 12-tap edge-directed upscale")
                            )
                        }
                        val curUpscaleIdx = upscaleValues.indexOf(editorCfg.upscale).coerceAtLeast(0)

                        val outResValues = listOf("native", "game", "1080p", "900p")
                        val outResOptions = remember {
                            listOf(
                                DropdownOption("Native Panel", "Upscale sub-native games to full display"),
                                DropdownOption("Auto (Game Res)", "Keep game buffer size (1.0x RCAS)"),
                                DropdownOption("1080p Cap", "1920px long edge upscale target"),
                                DropdownOption("900p Cap", "1600px long edge upscale target")
                            )
                        }
                        val curOutResIdx = outResValues.indexOf(editorCfg.outRes).coerceAtLeast(0)

                        SmallTitle(text = "In-Process Frame Gen (ReZygisk)")
                        Card(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 12.dp)
                        ) {
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable { refreshZygiskManager(rescanApps = true) }
                            ) {
                                BasicComponent(
                                    title = "ReZygisk Module",
                                    summary = if (scanningApps) "Scanning installed apps & .so libs..." else "$configuredCount app(s) enabled · Global: ${if (globalOn) "ON" else "OFF"} · Tap to refresh",
                                    rightActions = {
                                        Text(
                                            text = statusText,
                                            fontSize = 13.5.sp,
                                            fontWeight = FontWeight.Medium,
                                            color = statusColor
                                        )
                                    }
                                )
                            }
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable {
                                        val next = (globalCfg ?: AppTargetConfig("*")).copy(enabled = !globalOn)
                                        thread {
                                            val ok = ZygiskConfigManager.upsertTarget(next)
                                            val updated = ZygiskConfigManager.readTargets()
                                            runOnUiThread {
                                                if (ok) {
                                                    targetConfigs = updated
                                                    if (selectedTargetPkg == "*") editorCfg = next
                                                    appendLog("Global Mode (*): ${if (next.enabled) "ENABLED" else "DISABLED"}")
                                                } else {
                                                    appendLog("Failed to write /data/adb/fgmtk/targets.conf (check root)")
                                                }
                                            }
                                        }
                                    }
                            ) {
                                BasicComponent(
                                    title = "Global Mode (All User Apps)",
                                    summary = "System UI, launchers, and GMS are safely denylisted",
                                    rightActions = {
                                        Text(
                                            text = if (globalOn) "ON" else "OFF",
                                            fontSize = 13.5.sp,
                                            fontWeight = FontWeight.SemiBold,
                                            color = if (globalOn) MiuixTheme.colorScheme.primary else MiuixTheme.colorScheme.onSurfaceVariantSummary
                                        )
                                    }
                                )
                            }
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable { toggleZygiskHud(context) }
                            ) {
                                BasicComponent(
                                    title = "Live FPS Monitor Overlay",
                                    summary = "Shows Base -> Out FPS, +Gen FPS, Target & Renderer API",
                                    rightActions = {
                                        Text(
                                            text = if (zygiskHudRunning) "ON" else "OFF",
                                            fontSize = 13.5.sp,
                                            fontWeight = FontWeight.SemiBold,
                                            color = if (zygiskHudRunning) MiuixTheme.colorScheme.primary else MiuixTheme.colorScheme.onSurfaceVariantSummary
                                        )
                                    }
                                )
                            }
                            HyperDropdownRow(
                                title = "Target App",
                                value = selApp?.appLabel ?: if (selectedTargetPkg == "*") "Global Default (*)" else selectedTargetPkg,
                                summary = if (selectedTargetPkg == "*") "Editing global '*' profile" else "$selectedTargetPkg${selApp?.detectedLibs?.firstOrNull()?.let { " · $it" } ?: ""}",
                                onClick = {
                                    openMenu(appPickerOptions, curAppIdx) { idx ->
                                        val pkg = appPickerPkgs[idx]
                                        selectedTargetPkg = pkg
                                        editorCfg = targetConfigs[pkg] ?: AppTargetConfig(packageName = pkg, enabled = true)
                                    }
                                }
                            )
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable { editorCfg = editorCfg.copy(enabled = !editorCfg.enabled) }
                            ) {
                                BasicComponent(
                                    title = "Enable Frame Gen",
                                    summary = if (selectedTargetPkg == "*") "Applies to '*' global entry" else "Per-app override for $selectedTargetPkg",
                                    rightActions = {
                                        Text(
                                            text = if (editorCfg.enabled) "ON" else "OFF",
                                            fontSize = 13.5.sp,
                                            fontWeight = FontWeight.SemiBold,
                                            color = if (editorCfg.enabled) MiuixTheme.colorScheme.primary else MiuixTheme.colorScheme.onSurfaceVariantSummary
                                        )
                                    }
                                )
                            }
                            HyperDropdownRow(
                                title = "Game Lib / API",
                                value = apiOptions[curApiIdx].title,
                                onClick = {
                                    openMenu(apiOptions, curApiIdx) { idx ->
                                        editorCfg = editorCfg.copy(api = apiValues[idx])
                                    }
                                }
                            )
                            HyperDropdownRow(
                                title = "Method",
                                value = backendOptions[curBackendIdx].title,
                                onClick = {
                                    openMenu(backendOptions, curBackendIdx) { idx ->
                                        editorCfg = editorCfg.copy(backend = backendValues[idx])
                                    }
                                }
                            )
                            HyperDropdownRow(
                                title = "Preset",
                                value = presetOptions[curPresetIdx].title,
                                onClick = {
                                    openMenu(presetOptions, curPresetIdx) { idx ->
                                        editorCfg = editorCfg.copy(preset = presetValues[idx])
                                    }
                                }
                            )
                            HyperDropdownRow(
                                title = "Upscaler",
                                value = upscaleOptions[curUpscaleIdx].title,
                                onClick = {
                                    openMenu(upscaleOptions, curUpscaleIdx) { idx ->
                                        editorCfg = editorCfg.copy(upscale = upscaleValues[idx])
                                    }
                                }
                            )
                            HyperDropdownRow(
                                title = "Present Mode",
                                value = presentOptions[curPresentIdx].title,
                                onClick = {
                                    openMenu(presentOptions, curPresentIdx) { idx ->
                                        editorCfg = editorCfg.copy(present = presentValues[idx])
                                    }
                                }
                            )
                            HyperDropdownRow(
                                title = "FPS Threshold",
                                value = threshOptions[curThreshIdx].title,
                                onClick = {
                                    openMenu(threshOptions, curThreshIdx) { idx ->
                                        val pair = threshPairs[idx]
                                        editorCfg = editorCfg.copy(minFps = pair.first, maxFps = pair.second)
                                    }
                                }
                            )
                            HyperDropdownRow(
                                title = "Sharpening (RCAS)",
                                value = sharpOptions[curSharpIdx].title,
                                onClick = {
                                    openMenu(sharpOptions, curSharpIdx) { idx ->
                                        editorCfg = editorCfg.copy(sharpen = sharpVals[idx])
                                    }
                                }
                            )
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable { editorCfg = editorCfg.copy(split = !editorCfg.split) }
                            ) {
                                BasicComponent(
                                    title = "Split-Screen Wipe (Debug)",
                                    summary = "Shows live before/after optical-flow split bar",
                                    rightActions = {
                                        Text(
                                            text = if (editorCfg.split) "ON" else "OFF",
                                            fontSize = 13.5.sp,
                                            fontWeight = FontWeight.SemiBold,
                                            color = if (editorCfg.split) MiuixTheme.colorScheme.primary else MiuixTheme.colorScheme.onSurfaceVariantSummary
                                        )
                                    }
                                )
                            }
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 14.dp, vertical = 12.dp),
                                horizontalArrangement = Arrangement.spacedBy(10.dp)
                            ) {
                                Box(
                                    modifier = Modifier
                                        .weight(1f)
                                        .clip(RoundedCornerShape(12.dp))
                                        .background(MiuixTheme.colorScheme.primary)
                                        .clickable {
                                            val cfgToSave = editorCfg
                                            thread {
                                                val ok = ZygiskConfigManager.upsertTarget(cfgToSave)
                                                if (ok && cfgToSave.packageName != "*") {
                                                    ZygiskConfigManager.forceStop(cfgToSave.packageName)
                                                }
                                                val updated = ZygiskConfigManager.readTargets()
                                                runOnUiThread {
                                                    if (ok) {
                                                        targetConfigs = updated
                                                        appendLog("Saved ${cfgToSave.packageName} (${cfgToSave.preset}/${cfgToSave.present}) & restarted target")
                                                    } else {
                                                        appendLog("Save failed: root access required for /data/adb/fgmtk/targets.conf")
                                                    }
                                                }
                                            }
                                        }
                                        .padding(vertical = 11.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text(
                                        text = "Save & Apply",
                                        fontSize = 14.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        color = Color.White
                                    )
                                    HyperDropdownRow(
                                        title = "Output Resolution",
                                        value = outResOptions[curOutResIdx].title,
                                        onClick = {
                                            openMenu(outResOptions, curOutResIdx) { idx ->
                                                editorCfg = editorCfg.copy(outRes = outResValues[idx])
                                            }
                                        }
                                    )
                                }
                                if (isSaved) {
                                    Box(
                                        modifier = Modifier
                                            .weight(0.75f)
                                            .clip(RoundedCornerShape(12.dp))
                                            .background(Color(0xFFFF453A).copy(alpha = 0.16f))
                                            .clickable {
                                                val pkgDel = selectedTargetPkg
                                                thread {
                                                    val ok = ZygiskConfigManager.deleteTarget(pkgDel)
                                                    if (ok && pkgDel != "*") ZygiskConfigManager.forceStop(pkgDel)
                                                    val updated = ZygiskConfigManager.readTargets()
                                                    runOnUiThread {
                                                        if (ok) {
                                                            targetConfigs = updated
                                                            editorCfg = AppTargetConfig(packageName = pkgDel, enabled = true)
                                                            appendLog("Deleted config for $pkgDel")
                                                        }
                                                    }
                                                }
                                            }
                                            .padding(vertical = 11.dp),
                                        contentAlignment = Alignment.Center
                                    ) {
                                        Text(
                                            text = "Delete",
                                            fontSize = 14.sp,
                                            fontWeight = FontWeight.Medium,
                                            color = Color(0xFFFF453A)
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

            // Smooth spring-animated HyperOS floating dropdown scrim & menu (enter + exit)
            AnimatedVisibility(
                visible = activeMenu != null,
                enter = fadeIn(tween(180)),
                exit = fadeOut(tween(150))
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(Color.Black.copy(alpha = 0.40f))
                        .clickable(
                            interactionSource = remember { MutableInteractionSource() },
                            indication = null
                        ) { activeMenu = null }
                )
            }

            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(horizontal = 18.dp),
                contentAlignment = Alignment.CenterEnd
            ) {
                AnimatedVisibility(
                    visible = activeMenu != null,
                    enter = scaleIn(
                        initialScale = 0.88f,
                        transformOrigin = TransformOrigin(0.95f, 0.35f),
                        animationSpec = spring(dampingRatio = 0.80f, stiffness = 480f)
                    ) + fadeIn(tween(170)),
                    exit = scaleOut(
                        targetScale = 0.90f,
                        transformOrigin = TransformOrigin(0.95f, 0.35f),
                        animationSpec = tween(140, easing = FastOutSlowInEasing)
                    ) + fadeOut(tween(130))
                ) {
                    val menu = renderMenu
                    if (menu != null) {
                        val menuBg = if (isDark) Color(0xFF222429) else Color(0xFFFFFFFF)
                        val primary = MiuixTheme.colorScheme.primary
                        Column(
                            modifier = Modifier
                                .widthIn(min = 236.dp, max = 310.dp)
                                .heightIn(max = 480.dp)
                                .clip(RoundedCornerShape(18.dp))
                                .background(menuBg)
                                .clickable(
                                    interactionSource = remember { MutableInteractionSource() },
                                    indication = null
                                ) {}
                                .verticalScroll(rememberScrollState())
                                .padding(vertical = 6.dp)
                        ) {
                            menu.options.forEachIndexed { idx, opt ->
                                val selected = idx == menu.selectedIndex
                                val rowBg by animateColorAsState(
                                    targetValue = if (selected) primary.copy(alpha = 0.14f) else Color.Transparent,
                                    animationSpec = tween(180),
                                    label = "menuRowBg"
                                )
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
                                            activeMenu = null
                                            menu.onSelect(idx)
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
    }

    private fun toggleZygiskHud(context: Context) {
        if (zygiskHudRunning) {
            context.stopService(Intent(context, ZygiskFpsOverlayService::class.java))
            zygiskHudRunning = false
            appendLog("Stopped ReZygisk FPS monitor overlay")
            return
        }
        if (!Settings.canDrawOverlays(context)) {
            appendLog("Grant 'Display over other apps' permission first.")
            context.startActivity(
                Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:${context.packageName}"))
            )
            return
        }
        startForegroundService(Intent(context, ZygiskFpsOverlayService::class.java))
        zygiskHudRunning = true
        appendLog("Started ReZygisk FPS monitor overlay")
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
    superRes: Boolean,
    overlayRunning: Boolean,
    headlineValue: String,
    headlineUnit: String,
    subtitle: String,
    onAction: () -> Unit
) {
    val targetFill = when {
        runMode == 1 -> Color(0xFF2574F5)
        runMode == 2 -> Color(0xFFE59B1A)
        superRes -> Color(0xFF0EA5E9)
        else -> Color(0xFF1DB954)
    }
    val targetTrack = when {
        runMode == 1 -> Color(0xFF0E2954)
        runMode == 2 -> Color(0xFF472D06)
        superRes -> Color(0xFF0A3248)
        else -> Color(0xFF0A3B1B)
    }
    val targetFraction = when {
        overlayRunning -> 1.0f
        runMode == 1 -> 0.72f
        runMode == 2 -> 0.58f
        superRes -> 0.90f
        else -> 0.80f
    }

    val fillColor by animateColorAsState(
        targetValue = targetFill,
        animationSpec = tween(durationMillis = 420, easing = FastOutSlowInEasing),
        label = "heroFill"
    )
    val trackColor by animateColorAsState(
        targetValue = targetTrack,
        animationSpec = tween(durationMillis = 420, easing = FastOutSlowInEasing),
        label = "heroTrack"
    )
    val fillFraction by animateFloatAsState(
        targetValue = targetFraction,
        animationSpec = spring(dampingRatio = 0.78f, stiffness = 240f),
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
                AnimatedContent(
                    targetState = headlineValue to headlineUnit,
                    transitionSpec = {
                        (slideInVertically(tween(240)) { it / 3 } + fadeIn(tween(220)))
                            .togetherWith(slideOutVertically(tween(180)) { -it / 3 } + fadeOut(tween(160)))
                    },
                    label = "heroHeadline"
                ) { (valTxt, unitTxt) ->
                    Row(
                        verticalAlignment = Alignment.Bottom,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text(
                            text = valTxt,
                            fontSize = 36.sp,
                            fontWeight = FontWeight.Medium,
                            color = Color.White,
                            lineHeight = 38.sp
                        )
                        Text(
                            text = unitTxt,
                            fontSize = 14.sp,
                            fontWeight = FontWeight.Normal,
                            color = Color.White.copy(alpha = 0.92f),
                            modifier = Modifier.padding(bottom = 5.dp)
                        )
                    }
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
            animationSpec = tween(320, easing = FastOutSlowInEasing),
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
    value: String,
    summary: String? = null,
    onClick: () -> Unit
) {
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
    ) {
        BasicComponent(
            title = title,
            summary = summary,
            rightActions = {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = value,
                        fontSize = 13.5.sp,
                        color = MiuixTheme.colorScheme.onSurfaceVariantSummary
                    )
                    DoubleChevronIcon(color = MiuixTheme.colorScheme.onSurfaceVariantSummary)
                }
            }
        )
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
