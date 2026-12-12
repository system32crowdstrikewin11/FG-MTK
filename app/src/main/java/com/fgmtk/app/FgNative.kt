package com.fgmtk.app

import android.content.Context
import android.hardware.HardwareBuffer
import android.os.Process

object FgNative {
    init {
        System.loadLibrary("fgmtk_jni")
    }

    external fun nativeListen(sockName: String): Int
    external fun nativeAccept(serverFd: Int, timeoutMs: Int): Long
    external fun nativeInitSession(handle: Long, inW: Int, inH: Int, outW: Int, outH: Int): FloatArray
    external fun nativeStepBuffers(
        handle: Long,
        t0: HardwareBuffer,
        t1: HardwareBuffer,
        out: HardwareBuffer,
        sharpness: Float,
        flags: Int
    ): FloatArray
    external fun nativeStopAndClose(handle: Long)

    fun deployAndConnect(@Suppress("UNUSED_PARAMETER") context: Context): Pair<Long, String> {
        val modBin = "/data/adb/modules/fgmtk_zygisk/bin/fgmtkd"
        val modModel = "/data/adb/modules/fgmtk_zygisk/bin/ifnet_lite_480x270.fgbin"
        val check = Runtime.getRuntime().exec(arrayOf("su", "-c", "[ -x '$modBin' ] && [ -f '$modModel' ]")).waitFor()
        if (check != 0) {
            return 0L to "Root denied or ReZygisk module binaries missing (grant Superuser & flash module)"
        }

        val sockName = "fgmtk_app_${Process.myPid()}_${System.nanoTime() and 0xFFFF}"
        val serverFd = nativeListen(sockName)
        if (serverFd < 0) return 0L to "Failed to bind @$sockName"

        val tmpBin = "/data/local/tmp/fgmtkd"
        val launchCmd = """
            mkdir -p /data/local/tmp/fgmtk_cache
            rm -f "$tmpBin"
            cp "$modBin" "$tmpBin"
            chmod 755 "$tmpBin"
            "$tmpBin" --connect "$sockName" "$modModel" >/data/local/tmp/fgmtkd.log 2>&1 &
        """.trimIndent()
        Runtime.getRuntime().exec(arrayOf("su", "-c", launchCmd)).waitFor()

        val handle = nativeAccept(serverFd, 4000)
        if (handle == 0L) {
            return 0L to "Timeout waiting for root fgmtkd (check su grant & /data/local/tmp/fgmtkd.log)"
        }
        return handle to "Connected to module fgmtkd (@$sockName)"
    }
}
