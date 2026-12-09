#include <cstddef>
#include <jni.h>
#include <android/hardware_buffer.h>
#include <android/hardware_buffer_jni.h>
#include <android/log.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <cstring>
#include <unordered_map>

#include "fgmtk_ipc.hpp"

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "FGMTK_JNI", __VA_ARGS__)

struct SessionState {
    int fd = -1;
    std::unordered_map<uint64_t, uint32_t> inMap;
    std::unordered_map<uint64_t, uint32_t> outMap;
    uint32_t nextInSlot = 0;
    uint32_t nextOutSlot = 0;
};

static bool ensureSlot(SessionState* st, JNIEnv* env, jobject hwBufObj,
                       uint32_t kind, uint32_t& outSlot) {
    AHardwareBuffer* ahwb = AHardwareBuffer_fromHardwareBuffer(env, hwBufObj);
    if (!ahwb) return false;

    uint64_t id = 0;
    if (AHardwareBuffer_getId(ahwb, &id) != 0) return false;

    auto& map = (kind == FG_SLOT_INPUT) ? st->inMap : st->outMap;
    auto it = map.find(id);
    if (it != map.end()) {
        outSlot = it->second;
        return true;
    }

    uint32_t& cursor = (kind == FG_SLOT_INPUT) ? st->nextInSlot : st->nextOutSlot;
    uint32_t slot = cursor % FGMTK_MAX_SLOTS;
    cursor++;

    // Remove any evicted ID sharing this slot
    for (auto mit = map.begin(); mit != map.end(); ) {
        if (mit->second == slot) mit = map.erase(mit);
        else ++mit;
    }

    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(ahwb, &desc);

    FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_REG_BUF, sizeof(FgRegBufReq)};
    FgRegBufReq req{kind, slot, desc.width, desc.height};
    if (!fgSendAll(st->fd, &hdr, sizeof(hdr)) || !fgSendAll(st->fd, &req, sizeof(req))) return false;
    if (AHardwareBuffer_sendHandleToUnixSocket(ahwb, st->fd) != 0) return false;

    int32_t status = -1;
    if (!fgRecvAll(st->fd, &status, sizeof(status)) || status != 0) return false;

    map[id] = slot;
    outSlot = slot;
    return true;
}

extern "C" {

JNIEXPORT jint JNICALL
Java_com_fgmtk_app_FgNative_nativeListen(JNIEnv* env, jobject, jstring jSockName) {
    const char* name = env->GetStringUTFChars(jSockName, nullptr);
    int sfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (sfd < 0) {
        env->ReleaseStringUTFChars(jSockName, name);
        return -1;
    }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path + 1, name, sizeof(addr.sun_path) - 2);
    socklen_t len = offsetof(sockaddr_un, sun_path) + 1 + std::strlen(name);
    env->ReleaseStringUTFChars(jSockName, name);

    if (bind(sfd, reinterpret_cast<sockaddr*>(&addr), len) < 0 || listen(sfd, 1) < 0) {
        close(sfd);
        return -1;
    }
    return sfd;
}

JNIEXPORT jlong JNICALL
Java_com_fgmtk_app_FgNative_nativeAccept(JNIEnv*, jobject, jint serverFd, jint timeoutMs) {
    pollfd pfd{serverFd, POLLIN, 0};
    int pr = poll(&pfd, 1, timeoutMs);
    if (pr <= 0 || !(pfd.revents & POLLIN)) {
        close(serverFd);
        return 0;
    }
    int cfd = accept(serverFd, nullptr, nullptr);
    close(serverFd);
    if (cfd < 0) return 0;

    auto* st = new SessionState();
    st->fd = cfd;
    return reinterpret_cast<jlong>(st);
}

JNIEXPORT jfloatArray JNICALL
Java_com_fgmtk_app_FgNative_nativeInitSession(JNIEnv* env, jobject, jlong handle,
                                              jint inW, jint inH, jint outW, jint outH) {
    jfloatArray arr = env->NewFloatArray(3);
    jfloat res[3] = {-1.0f, 0.0f, 0.0f};
    auto* st = reinterpret_cast<SessionState*>(handle);
    if (!st || st->fd < 0) {
        env->SetFloatArrayRegion(arr, 0, 3, res);
        return arr;
    }

    st->inMap.clear();
    st->outMap.clear();
    st->nextInSlot = 0;
    st->nextOutSlot = 0;

    FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_INIT, sizeof(FgInitReq)};
    FgInitReq req{uint32_t(inW), uint32_t(inH), uint32_t(outW), uint32_t(outH)};
    FgInitResp resp{-1, 0.0f, 0};

    if (fgSendAll(st->fd, &hdr, sizeof(hdr)) && fgSendAll(st->fd, &req, sizeof(req)) &&
        fgRecvAll(st->fd, &resp, sizeof(resp))) {
        res[0] = float(resp.status);
        res[1] = resp.compileMs;
        res[2] = float(resp.hwFences);
    }
    env->SetFloatArrayRegion(arr, 0, 3, res);
    return arr;
}

JNIEXPORT jfloatArray JNICALL
Java_com_fgmtk_app_FgNative_nativeStepBuffers(JNIEnv* env, jobject, jlong handle,
                                              jobject t0Buf, jobject t1Buf, jobject outBuf,
                                              jfloat sharpness, jboolean sceneCut) {
    jfloatArray arr = env->NewFloatArray(3);
    jfloat res[3] = {-1.0f, 0.0f, 0.0f};
    auto* st = reinterpret_cast<SessionState*>(handle);
    if (!st || st->fd < 0) {
        env->SetFloatArrayRegion(arr, 0, 3, res);
        return arr;
    }

    uint32_t s0 = 0, s1 = 0, sOut = 0;
    if (!ensureSlot(st, env, t0Buf, FG_SLOT_INPUT, s0) ||
        !ensureSlot(st, env, t1Buf, FG_SLOT_INPUT, s1) ||
        !ensureSlot(st, env, outBuf, FG_SLOT_OUTPUT, sOut)) {
        LOGE("ensureSlot failed");
        env->SetFloatArrayRegion(arr, 0, 3, res);
        return arr;
    }

    FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_STEP, sizeof(FgStepReq)};
    FgStepReq req{s0, s1, sOut, sharpness, sceneCut ? 1u : 0u};
    FgStepResp resp{-1, 0.0f, 0};

    if (fgSendAll(st->fd, &hdr, sizeof(hdr)) && fgSendAll(st->fd, &req, sizeof(req)) &&
        fgRecvAll(st->fd, &resp, sizeof(resp))) {
        res[0] = float(resp.status);
        res[1] = resp.frameMs;
        res[2] = float(resp.usedFences);
    }
    env->SetFloatArrayRegion(arr, 0, 3, res);
    return arr;
}

JNIEXPORT void JNICALL
Java_com_fgmtk_app_FgNative_nativeStopAndClose(JNIEnv*, jobject, jlong handle) {
    auto* st = reinterpret_cast<SessionState*>(handle);
    if (!st) return;
    if (st->fd >= 0) {
        FgIpcHdr stopHdr{FGMTK_IPC_MAGIC, FG_OP_STOP, 0};
        int32_t ack = 0;
        fgSendAll(st->fd, &stopHdr, sizeof(stopHdr));
        fgRecvAll(st->fd, &ack, sizeof(ack));
        close(st->fd);
    }
    delete st;
}

} // extern "C"
