package com.fgmtk.app
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.layout.heightIn

import android.content.Context
import android.content.Intent
import android.hardware.HardwareBuffer
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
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

    private var selfTesting by mutableStateOf(false)
    private var zygiskHudRunning by mutableStateOf(ZygiskFpsOverlayService.isRunning)
    private var moduleStatus by mutableStateOf(ModuleStatus(false, false, false))
    private var scannedApps by mutableStateOf<List<ScannedAppInfo>>(emptyList())
    private var targetConfigs: Map<String, AppTargetConfig> by mutableStateOf(emptyMap())
    private var selectedTargetPkg by mutableStateOf("*")
    private var editorCfg by mutableStateOf(AppTargetConfig("*"))
    private var scanningApps by mutableStateOf(false)

    private val logs = mutableStateListOf(
        "FG-MTK ReZygisk ready · MDLA 5.0 NPU + SGSR v1."
    )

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

    private fun appendLog(line: String) {
        runOnUiThread {
            logs.add(line)
            if (logs.size > 40) logs.removeAt(0)
        }
    }

    @Composable
    private fun FgMtkScreen(isDark: Boolean) {
        val context = LocalContext.current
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
                        val globalOnHero = targetConfigs["*"]?.enabled == true
                        val armedCount = targetConfigs.values.count { it.packageName != "*" && it.enabled }
                        val hasRoot = moduleStatus.rootGranted
                        val heroValue = when {
                            !hasRoot -> "NO ROOT"
                            !moduleStatus.moduleInstalled -> "OFF"
                            !moduleStatus.layerMounted -> "REBOOT"
                            else -> "120"
                        }
                        val heroUnit = when {
                            !hasRoot -> "Superuser"
                            !moduleStatus.moduleInstalled -> "Not Flashed"
                            !moduleStatus.layerMounted -> "Pending"
                            else -> "Hz  2x FG"
                        }
                        val heroSub = when {
                            !hasRoot -> "Grant Superuser to FG-MTK in KernelSU / Magisk"
                            !moduleStatus.moduleInstalled -> "Flash fgmtk-zygisk-arm64.zip in KernelSU / Magisk"
                            !moduleStatus.layerMounted -> "Module installed · reboot device to activate"
                            globalOnHero -> "ReZygisk Active · Global Mode ON ($armedCount custom)"
                            armedCount > 0 -> "ReZygisk Active · $armedCount app(s) armed"
                            else -> "ReZygisk Active · Select a game below"
                        }
                        val heroBtn = when {
                            !hasRoot || !moduleStatus.layerMounted -> "Refresh Status"
                            zygiskHudRunning -> "Stop Live FPS Monitor"
                            else -> "Start Live FPS Monitor"
                        }
                        HyperHeroBanner(
                            hasRoot = hasRoot,
                            moduleInstalled = moduleStatus.moduleInstalled,
                            layerMounted = moduleStatus.layerMounted,
                            hudRunning = zygiskHudRunning,
                            headlineValue = heroValue,
                            headlineUnit = heroUnit,
                            subtitle = heroSub,
                            buttonLabel = heroBtn,
                            onAction = {
                                if (!hasRoot || !moduleStatus.layerMounted) {
                                    refreshZygiskManager(rescanApps = true)
                                } else {
                                    toggleZygiskHud(context)
                                }
                            }
                        )
                    }

                    item(key = "zygisk_mgr") {
                        val globalCfg = targetConfigs["*"]
                        val globalOn = globalCfg?.enabled == true
                        val configuredCount = targetConfigs.values.count { it.packageName != "*" && it.enabled }
                        val selApp = scannedApps.firstOrNull { it.packageName == selectedTargetPkg }
                        val isSaved = targetConfigs.containsKey(selectedTargetPkg)

                        val hasRoot = moduleStatus.rootGranted
                        val statusText = when {
                            !hasRoot -> "No Root"
                            moduleStatus.layerMounted -> "Active"
                            moduleStatus.moduleInstalled -> "Reboot"
                            else -> "Not Flashed"
                        }
                        val statusColor = when {
                            !hasRoot -> Color(0xFFFF453A)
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

                        val backendValues = listOf("gpu", "npu")
                        val backendOptions = remember {
                            listOf(
                                DropdownOption("GPU AMD OF v1.1.4 (Recommended)", "In-process 7-level optical flow + adaptive 2x/3x FG"),
                                DropdownOption("MDLA 5.0 NPU", "Zero-copy AHardwareBuffer IPC to fgmtkd (RIFE 2x)")
                            )
                        }
                        val curBackendIdx = backendValues.indexOf(editorCfg.backend).coerceAtLeast(0)

                        val presetValues = listOf("60to120", "45to90", "40to120", "30to60", "auto120", "auto", "4x", "5x", "6x", "7x", "8x", "custom")
                        val presetOptions = remember {
                            listOf(
                                DropdownOption("60fps -> 120fps", "Half-RR 16.67 ms input cap (Recommended)"),
                                DropdownOption("45fps -> 90fps", "22.22 ms input cap"),
                                DropdownOption("40fps -> 120fps", "25.00 ms input cap"),
                                DropdownOption("30fps -> 60fps", "33.33 ms input cap"),
                                DropdownOption("Auto (120 Cap)", "Strict <= 120 FPS; stops FG above 120"),
                                DropdownOption("Auto Uncapped", "Dynamic uncapped FG within FPS threshold"),
                                DropdownOption("4x Multi-FG", "Generate 3 synth frames per real frame"),
                                DropdownOption("5x Multi-FG", "Generate 4 synth frames per real frame"),
                                DropdownOption("6x Multi-FG", "Generate 5 synth frames per real frame"),
                                DropdownOption("7x Multi-FG", "Generate 6 synth frames per real frame"),
                                DropdownOption("8x Multi-FG", "Generate 7 synth frames per real frame"),
                                DropdownOption("Custom Nx FG", "Set any custom multiplier (2x to 16x)")
                            )
                        }
                        val isCustomPreset = editorCfg.preset !in presetValues.dropLast(1) && editorCfg.preset.endsWith("x", ignoreCase = true)
                        val customMultVal = editorCfg.preset.dropLast(1).toIntOrNull()?.coerceIn(2, 16) ?: 10
                        val curPresetIdx = if (isCustomPreset) presetValues.lastIndex else presetValues.indexOf(editorCfg.preset).coerceAtLeast(0)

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

                        val swapImgsValues = listOf("auto", "8", "6", "4", "app")
                        val swapImgsOptions = remember {
                            listOf(
                                DropdownOption("Off (Default 9)", "Standard 9-image pool for async FG"),
                                DropdownOption("Compat Cap 8", "Limit swapchain to 8 images (fixes fixed-array games)"),
                                DropdownOption("Compat Cap 6", "Limit swapchain to 6 images"),
                                DropdownOption("Compat Cap 4", "Limit swapchain to 4 images"),
                                DropdownOption("App Default", "Do not modify game minImageCount (safest compat)")
                            )
                        }
                        val curSwapImgsIdx = swapImgsValues.indexOf(editorCfg.swapImgs).coerceAtLeast(0)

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
                                    summary = when {
                                        !hasRoot -> "Grant Superuser in KernelSU / Magisk · Tap to refresh"
                                        scanningApps -> "Scanning installed apps & .so libs..."
                                        else -> "$configuredCount app(s) enabled · Global: ${if (globalOn) "ON" else "OFF"} · Tap to refresh"
                                    },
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
                                value = if (isCustomPreset) "Custom (${customMultVal}x)" else presetOptions[curPresetIdx].title,
                                onClick = {
                                    openMenu(presetOptions, curPresetIdx) { idx ->
                                        val chosen = presetValues[idx]
                                        editorCfg = editorCfg.copy(
                                            preset = if (chosen == "custom") "${customMultVal}x" else chosen
                                        )
                                    }
                                }
                            )
                            if (isCustomPreset) {
                                BasicComponent(
                                    title = "Custom Multiplier",
                                    summary = "Generates ${customMultVal - 1} synthetic frames per real frame (2x - 16x)",
                                    rightActions = {
                                        Row(
                                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                                            verticalAlignment = androidx.compose.ui.Alignment.CenterVertically
                                        ) {
                                            Text(
                                                text = "-",
                                                fontSize = 20.sp,
                                                fontWeight = FontWeight.Bold,
                                                modifier = Modifier
                                                    .clickable {
                                                        val next = (customMultVal - 1).coerceAtLeast(2)
                                                        editorCfg = editorCfg.copy(preset = "${next}x")
                                                    }
                                                    .padding(horizontal = 10.dp, vertical = 4.dp)
                                            )
                                            Text(
                                                text = "${customMultVal}x",
                                                fontSize = 15.sp,
                                                fontWeight = FontWeight.SemiBold
                                            )
                                            Text(
                                                text = "+",
                                                fontSize = 20.sp,
                                                fontWeight = FontWeight.Bold,
                                                modifier = Modifier
                                                    .clickable {
                                                        val next = (customMultVal + 1).coerceAtMost(16)
                                                        editorCfg = editorCfg.copy(preset = "${next}x")
                                                    }
                                                    .padding(horizontal = 10.dp, vertical = 4.dp)
                                            )
                                        }
                                    }
                                )
                            }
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
                                title = "Output Resolution",
                                value = outResOptions[curOutResIdx].title,
                                onClick = {
                                    openMenu(outResOptions, curOutResIdx) { idx ->
                                        editorCfg = editorCfg.copy(outRes = outResValues[idx])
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
                            HyperDropdownRow(
                                title = "Swapchain Compat",
                                value = swapImgsOptions[curSwapImgsIdx].title,
                                summary = "Fixes VK_INCOMPLETE crashes in fixed-array engines (GTA V)",
                                onClick = {
                                    openMenu(swapImgsOptions, curSwapImgsIdx) { idx ->
                                        editorCfg = editorCfg.copy(swapImgs = swapImgsValues[idx])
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

                val benchSharp = editorCfg.sharpen
                val stepFlags = if (editorCfg.backend != "gpu") 4 else 0
                repeat(15) { FgNative.nativeStepBuffers(handle, b0, b1, bO, benchSharp, stepFlags) }

                val eng = DoubleArray(100)
                val rtt = DoubleArray(100)
                for (i in 0 until 100) {
                    val t0 = System.nanoTime()
                    val res = FgNative.nativeStepBuffers(handle, b0, b1, bO, benchSharp, stepFlags)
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
    hasRoot: Boolean,
    moduleInstalled: Boolean,
    layerMounted: Boolean,
    hudRunning: Boolean,
    headlineValue: String,
    headlineUnit: String,
    subtitle: String,
    buttonLabel: String,
    onAction: () -> Unit
) {
    val targetFill = when {
        !hasRoot || !moduleInstalled -> Color(0xFFFF453A)
        !layerMounted -> Color(0xFFE59B1A)
        else -> Color(0xFF1DB954)
    }
    val targetTrack = when {
        !hasRoot || !moduleInstalled -> Color(0xFF471210)
        !layerMounted -> Color(0xFF472D06)
        else -> Color(0xFF0A3B1B)
    }
    val targetFraction = when {
        !hasRoot -> 0.28f
        !moduleInstalled -> 0.35f
        !layerMounted -> 0.62f
        hudRunning -> 1.0f
        else -> 0.82f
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
            targetValue = if (layerMounted && hudRunning) Color(0xFFFF453A) else fillColor,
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
                text = buttonLabel,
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
