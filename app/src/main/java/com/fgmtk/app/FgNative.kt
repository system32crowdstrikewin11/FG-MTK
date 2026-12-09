package com.fgmtk.app

import android.content.Context
import android.hardware.HardwareBuffer
import android.os.Process
import java.io.File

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
        sceneCut: Boolean
    ): FloatArray
    external fun nativeStopAndClose(handle: Long)

    fun deployAndConnect(context: Context): Pair<Long, String> {
        val cacheDir = context.cacheDir
        val localBin = File(cacheDir, "fgmtkd")
        val localModel = File(cacheDir, "ifnet_lite_480x270.fgbin")

        context.assets.open("fgmtkd").use { inp -> localBin.outputStream().use { inp.copyTo(it) } }
        context.assets.open("ifnet_lite_480x270.fgbin").use { inp -> localModel.outputStream().use { inp.copyTo(it) } }

        val sockName = "fgmtk_app_${Process.myPid()}_${System.nanoTime() and 0xFFFF}"
        val serverFd = nativeListen(sockName)
        if (serverFd < 0) return 0L to "Failed to bind @$sockName"

        val deployCmd = """
            mkdir -p /data/local/tmp/fgmtk_cache
            cp "${localBin.absolutePath}" /data/local/tmp/fgmtkd
            cp "${localModel.absolutePath}" /data/local/tmp/ifnet_lite_480x270.fgbin
            chmod 755 /data/local/tmp/fgmtkd
            /data/local/tmp/fgmtkd --connect "$sockName" /data/local/tmp/ifnet_lite_480x270.fgbin >/data/local/tmp/fgmtkd.log 2>&1 &
        """.trimIndent()

        val proc = Runtime.getRuntime().exec(arrayOf("su", "-c", deployCmd))
        proc.waitFor()

        val handle = nativeAccept(serverFd, 4000)
        if (handle == 0L) {
            return 0L to "Timeout waiting for root fgmtkd (check su grant & /data/local/tmp/fgmtkd.log)"
        }
        return handle to "Connected to fgmtkd (@$sockName)"
    }
}
