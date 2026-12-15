package com.fgmtk.app

import android.content.Context
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.util.Base64
import java.io.File
import java.util.Locale
import java.util.zip.ZipFile

data class AppTargetConfig(
    val packageName: String,
    val enabled: Boolean = true,
    val api: String = "auto",      // vulkan | opengl | auto | custom .so
    val backend: String = "npu",     // gpu | npu
    val preset: String = "60to120",  // 60to120 | 45to90 | 40to120 | 30to60 | auto120 | auto | 4x..16x
    val present: String = "fifo",    // fifo | mailbox | app
    val sharpen: Float = 0.25f,
    val split: Boolean = false,
    val minFps: Int = 22,
    val maxFps: Int = 105,
    val upscale: String = "off",     // off | sgsr1
    val outRes: String = "native",   // native | game | 1080p | 900p
    val swapImgs: String = "auto"    // auto | 8 | 6 | 4 | app
) {
    fun toConfigLine(): String {
        val sh = String.format(Locale.US, "%.2f", sharpen.coerceIn(0f, 1f))
        return "$packageName enabled=${if (enabled) 1 else 0} api=$api preset=$preset " +
            "present=$present backend=$backend sharpen=$sh split=${if (split) 1 else 0} " +
            "minfps=$minFps maxfps=$maxFps upscale=$upscale outres=$outRes swapimgs=$swapImgs"
    }
}

data class ScannedAppInfo(
    val packageName: String,
    val appLabel: String,
    val detectedLibs: List<String>,
    val hasVulkanHint: Boolean,
    val isGame: Boolean
)

data class ModuleStatus(
    val moduleInstalled: Boolean,
    val layerMounted: Boolean,
    val rootGranted: Boolean
)

object ZygiskConfigManager {
    private const val CONF_PATH = "/data/adb/fgmtk/targets.conf"
    private const val MOD_DIR = "/data/adb/modules/fgmtk_zygisk"
    private const val LAYER_SO = "/data/adb/modules/fgmtk_zygisk/bin/fgmtkd"

    private val priorityLibPatterns = listOf(
        "yuanshen", "unity", "unreal", "ue4", "minecraft", "il2cpp",
        "vulkan", "zink", "angle", "gl4es", "vklayer", "main", "game"
    )

    private fun runSu(cmd: String): Pair<Int, String> {
        return try {
            val proc = ProcessBuilder("su", "-c", cmd)
                .redirectErrorStream(true)
                .start()
            val out = proc.inputStream.bufferedReader().readText().trim()
            val code = proc.waitFor()
            code to out
        } catch (e: Exception) {
            -1 to (e.message ?: "su failed")
        }
    }

    fun checkStatus(): ModuleStatus {
        val (code, out) = runSu(
            "echo ROOT_OK; [ -d '$MOD_DIR' ] && echo MOD_OK; [ -f '$LAYER_SO' ] && echo SO_OK"
        )
        return ModuleStatus(
            moduleInstalled = out.contains("MOD_OK"),
            layerMounted = out.contains("SO_OK"),
            rootGranted = code == 0 && out.contains("ROOT_OK")
        )
    }

    fun readTargets(): LinkedHashMap<String, AppTargetConfig> {
        val map = LinkedHashMap<String, AppTargetConfig>()
        val (code, out) = runSu("cat '$CONF_PATH' 2>/dev/null || true")
        if (code != 0 || out.isBlank()) return map

        for (raw in out.lines()) {
            val line = raw.trim()
            if (line.isEmpty() || line.startsWith("#")) continue
            val parts = line.split(Regex("\\s+"))
            if (parts.isEmpty()) continue
            val pkg = parts[0]
            var enabled = true
            var api = "auto"
            var backend = "npu"
            var preset = "60to120"
            var present = "fifo"
            var sharpen = 0.25f
            var split = false
            var minFps = 22
            var maxFps = 105
            var upscale = "off"
            var outRes = "native"
            var swapImgs = "auto"

            for (i in 1 until parts.size) {
                val kv = parts[i].split("=", limit = 2)
                if (kv.size != 2) continue
                val k = kv[0]
                val v = kv[1]
                when (k) {
                    "enabled" -> enabled = (v != "0")
                    "api" -> api = v
                    "backend" -> backend = v
                    "preset" -> preset = v
                    "present" -> present = v
                    "sharpen", "sharpness" -> sharpen = v.toFloatOrNull()?.coerceIn(0f, 1f) ?: 0.25f
                    "split" -> split = (v == "1")
                    "minfps" -> minFps = v.toIntOrNull()?.coerceIn(10, 60) ?: 22
                    "maxfps" -> maxFps = v.toIntOrNull()?.coerceIn(45, 240) ?: 105
                    "upscale" -> upscale = if (v == "sgsr1") "sgsr1" else "off"
                    "outres" -> outRes = if (v in listOf("native", "game", "1080p", "900p")) v else "native"
                    "swapimgs" -> swapImgs = if (v in listOf("auto", "8", "6", "4", "app")) v else "auto"
                }
            }
            map[pkg] = AppTargetConfig(
                packageName = pkg,
                enabled = enabled,
                api = api,
                backend = backend,
                preset = preset,
                present = present,
                sharpen = sharpen,
                split = split,
                minFps = minFps,
                maxFps = maxFps,
                upscale = upscale,
                outRes = outRes,
                swapImgs = swapImgs
            )
        }
        return map
    }

    fun writeTargets(targets: Map<String, AppTargetConfig>): Boolean {
        val sb = StringBuilder()
        sb.append("# Managed by FG-MTK Companion\n")
        sb.append("# Format: <pkg|*> enabled=1 api=vulkan preset=60to120 present=fifo backend=gpu sharpen=0.25 split=0\n")
        targets["*"]?.let { sb.append(it.toConfigLine()).append('\n') }
        targets.entries
            .filter { it.key != "*" }
            .sortedBy { it.key }
            .forEach { (_, cfg) -> sb.append(cfg.toConfigLine()).append('\n') }

        val b64 = Base64.encodeToString(sb.toString().toByteArray(Charsets.UTF_8), Base64.NO_WRAP)
        val (code, _) = runSu(
            "mkdir -p /data/adb/fgmtk && printf '%s' '$b64' | base64 -d > '$CONF_PATH' && chmod 0644 '$CONF_PATH'"
        )
        return code == 0
    }

    fun upsertTarget(cfg: AppTargetConfig): Boolean {
        val map = readTargets()
        map[cfg.packageName] = cfg
        return writeTargets(map)
    }

    fun deleteTarget(packageName: String): Boolean {
        val map = readTargets()
        map.remove(packageName)
        return writeTargets(map)
    }

    fun forceStop(packageName: String) {
        if (packageName != "*" && packageName.matches(Regex("[a-zA-Z0-9._-]+"))) {
            runSu("am force-stop '$packageName'")
        }
    }

    fun scanInstalledApps(context: Context): List<ScannedAppInfo> {
        val pm = context.packageManager
        val apps = pm.getInstalledApplications(PackageManager.GET_META_DATA)
        val out = ArrayList<ScannedAppInfo>()

        for (ai in apps) {
            if (ai.packageName == context.packageName) continue
            val isSys = (ai.flags and ApplicationInfo.FLAG_SYSTEM) != 0
            val isUpdatedSys = (ai.flags and ApplicationInfo.FLAG_UPDATED_SYSTEM_APP) != 0
            if (isSys && !isUpdatedSys) continue
            if (pm.getLaunchIntentForPackage(ai.packageName) == null) continue

            val label = pm.getApplicationLabel(ai)?.toString() ?: ai.packageName
            val isGame = ai.category == ApplicationInfo.CATEGORY_GAME
            val libs = scanNativeLibs(ai)
            val vkHint = libs.any {
                val low = it.lowercase(Locale.US)
                low.contains("vulkan") || low.contains("zink") || low.contains("vklayer") ||
                    low.contains("unreal") || low.contains("ue4") || low.contains("unity")
            }
            out.add(
                ScannedAppInfo(
                    packageName = ai.packageName,
                    appLabel = label,
                    detectedLibs = libs,
                    hasVulkanHint = vkHint,
                    isGame = isGame
                )
            )
        }
        return out.sortedWith(compareByDescending<ScannedAppInfo> { it.isGame }.thenBy { it.appLabel.lowercase(Locale.US) })
    }

    private fun scanNativeLibs(ai: ApplicationInfo): List<String> {
        val found = LinkedHashSet<String>()
        val natDir = ai.nativeLibraryDir?.let { File(it) }
        if (natDir != null && natDir.isDirectory) {
            natDir.listFiles()?.forEach { f ->
                if (f.name.endsWith(".so")) found.add(f.name)
            }
        }
        if (found.isEmpty()) {
            val apks = ArrayList<String>()
            ai.splitSourceDirs?.let { apks.addAll(it) }
            ai.sourceDir?.let { apks.add(it) }
            for (apk in apks) {
                if (found.size >= 8) break
                try {
                    ZipFile(apk).use { zf ->
                        val en = zf.entries()
                        while (en.hasMoreElements() && found.size < 8) {
                            val name = en.nextElement().name
                            if (name.startsWith("lib/arm64-v8a/") && name.endsWith(".so")) {
                                found.add(name.substringAfterLast('/'))
                            }
                        }
                    }
                } catch (_: Exception) {
                }
            }
        }
        return found.sortedByDescending { lib ->
            val low = lib.lowercase(Locale.US)
            if (priorityLibPatterns.any { low.contains(it) }) 1 else 0
        }.take(6)
    }
}
