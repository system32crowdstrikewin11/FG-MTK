package com.fgmtk.app

import android.content.Context
import java.io.File

object Fsr3HookManager {
    const val LAYER_NAME = "VK_LAYER_FGMTK_fsr3"
    private const val LIB_NAME = "libVkLayer_FGMTK_fsr3.so"
    private const val CFG_PATH = "/data/local/tmp/fgmtk_fsr3.cfg"

    private fun runRoot(cmd: String): Pair<Boolean, String> {
        return try {
            val proc = ProcessBuilder("su", "-c", cmd).redirectErrorStream(true).start()
            val out = proc.inputStream.bufferedReader().readText().trim()
            val code = proc.waitFor()
            (code == 0) to out
        } catch (e: Exception) {
            false to (e.message ?: "su failed")
        }
    }

    fun writeConfig(
        enabled: Boolean = true,
        backend: String = "gpu",
        sharpen: Boolean = true,
        sharpness: Float = 0.55f,
        splitWipe: Boolean = false
    ): Boolean {
        val body = buildString {
            append("enabled=${if (enabled) 1 else 0}\n")
            append("backend=$backend\n")
            append("sharpen=${if (sharpen) 1 else 0}\n")
            append("sharpness=${"%.2f".format(sharpness)}\n")
            append("split=${if (splitWipe) 1 else 0}\n")
            append("pacing=async\n")
        }
        val escaped = body.replace("\n", "\\n")
        val (ok, _) = runRoot("printf '$escaped' > $CFG_PATH && chmod 0666 $CFG_PATH")
        return ok
    }

    fun attachToPackage(
        context: Context,
        targetPkg: String,
        backend: String,
        sharpness: Float,
        splitWipe: Boolean
    ): Pair<Boolean, String> {
        val cleanPkg = targetPkg.trim()
        if (cleanPkg.isEmpty() || !cleanPkg.matches(Regex("[a-zA-Z0-9._]+"))) {
            return false to "Invalid package name"
        }
        writeConfig(enabled = true, backend = backend, sharpen = sharpness > 0.01f, sharpness = sharpness, splitWipe = splitWipe)

        val nativeLib = File(context.applicationInfo.nativeLibraryDir, LIB_NAME)
        val deployCmd = buildString {
            // 1) Mirror .so to /data/local/debug/vulkan for root/userdebug loaders
            if (nativeLib.exists()) {
                append("mkdir -p /data/local/debug/vulkan && ")
                append("cp '${nativeLib.absolutePath}' /data/local/debug/vulkan/$LIB_NAME && ")
                append("chmod 0755 /data/local/debug/vulkan && chmod 0644 /data/local/debug/vulkan/$LIB_NAME && ")
            }
            // 2) Per-app Android GPU debug layer settings pointing at FG-MTK's own APK
            append("settings put global enable_gpu_debug_layers 1 && ")
            append("settings put global gpu_debug_app '$cleanPkg' && ")
            append("settings put global gpu_debug_layers '$LAYER_NAME' && ")
            append("settings put global gpu_debug_layer_app '${context.packageName}' && ")
            // 3) Check build type so user knows if userdebug/debuggable is satisfied
            append("getprop ro.build.type")
        }
        val (ok, out) = runRoot(deployCmd)
        return if (ok) {
            true to "FSR3 ($backend) attached to $cleanPkg [build=$out]. Force-stop & launch $cleanPkg (offline only)."
        } else {
            false to "Attach failed: $out"
        }
    }

    fun detachAll(): Pair<Boolean, String> {
        val cmd = """
            settings delete global enable_gpu_debug_layers;
            settings delete global gpu_debug_app;
            settings delete global gpu_debug_layers;
            settings delete global gpu_debug_layer_app;
            setprop debug.vulkan.layers "";
            rm -f $CFG_PATH;
            echo OK
        """.trimIndent()
        val (ok, out) = runRoot(cmd)
        return ok to if (ok) "Detached VK_LAYER_FGMTK_fsr3 from all apps." else "Detach error: $out"
    }

    fun currentTarget(): String {
        val (ok, out) = runRoot("settings get global gpu_debug_app")
        return if (ok && out.isNotBlank() && out != "null") out else ""
    }
}
