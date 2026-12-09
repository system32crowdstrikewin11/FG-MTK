#include "fgmtk_ipc.hpp"
#include <android/hardware_buffer.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

static int connectDaemon() {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path + 1, FGMTK_SOCKET_NAME, sizeof(addr.sun_path) - 2);
    socklen_t len = offsetof(sockaddr_un, sun_path) + 1 + std::strlen(FGMTK_SOCKET_NAME);
    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), len) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static bool registerBuf(int fd, uint32_t kind, uint32_t slot, uint32_t w, uint32_t h, AHardwareBuffer* buf) {
    FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_REG_BUF, sizeof(FgRegBufReq)};
    FgRegBufReq req{kind, slot, w, h};
    if (!fgSendAll(fd, &hdr, sizeof(hdr)) || !fgSendAll(fd, &req, sizeof(req))) return false;
    if (AHardwareBuffer_sendHandleToUnixSocket(buf, fd) != 0) return false;
    int32_t status = -1;
    return fgRecvAll(fd, &status, sizeof(status)) && status == 0;
}

int main(int argc, char** argv) {
    uint32_t w = (argc > 1) ? std::atoi(argv[1]) : 1920;
    uint32_t h = (argc > 2) ? std::atoi(argv[2]) : 1080;
    int iters  = (argc > 3) ? std::atoi(argv[3]) : 100;

    int fd = connectDaemon();
    if (fd < 0) { std::fprintf(stderr, "[client] Failed to connect to @%s\n", FGMTK_SOCKET_NAME); return 1; }

    // 1. Initialize remote engine
    FgIpcHdr initHdr{FGMTK_IPC_MAGIC, FG_OP_INIT, sizeof(FgInitReq)};
    FgInitReq initReq{w, h, w, h};
    FgInitResp initResp{};
    if (!fgSendAll(fd, &initHdr, sizeof(initHdr)) || !fgSendAll(fd, &initReq, sizeof(initReq)) ||
        !fgRecvAll(fd, &initResp, sizeof(initResp)) || initResp.status != 0) {
        std::fprintf(stderr, "[client] FG_OP_INIT failed\n");
        return 1;
    }
    std::printf("[client] Connected to fgmtkd | MDLA load: %.2f ms | HW Fences: %s\n",
                initResp.compileMs, initResp.hwFences ? "ON" : "OFF");

    // 2. Allocate 3 AHardwareBuffers in THIS process and pass zero-copy handles to fgmtkd
    AHardwareBuffer *bT0 = nullptr, *bT1 = nullptr, *bOut = nullptr;
    AHardwareBuffer_Desc d{w, h, 1, AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM,
                           AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT, 0, 0, 0};
    if (AHardwareBuffer_allocate(&d, &bT0) != 0 || AHardwareBuffer_allocate(&d, &bT1) != 0 ||
        AHardwareBuffer_allocate(&d, &bOut) != 0) {
        std::fprintf(stderr, "[client] AHardwareBuffer_allocate failed\n");
        return 1;
    }

    if (!registerBuf(fd, FG_SLOT_INPUT, 0, w, h, bT0) ||
        !registerBuf(fd, FG_SLOT_INPUT, 1, w, h, bT1) ||
        !registerBuf(fd, FG_SLOT_OUTPUT, 0, w, h, bOut)) {
        std::fprintf(stderr, "[client] Zero-copy buffer registration failed\n");
        return 1;
    }
    std::printf("[client] Registered 3 cross-process AHardwareBuffers (zero-copy FD transfer OK)\n");

    // 3. Measure full round-trip IPC + Mali-G615 + MDLA 5.0 latency
    FgIpcHdr stepHdr{FGMTK_IPC_MAGIC, FG_OP_STEP, sizeof(FgStepReq)};
    FgStepReq stepReq{0, 1, 0, 0.0f, 0};
    FgStepResp stepResp{};

    for (int i = 0; i < 15; ++i) {
        fgSendAll(fd, &stepHdr, sizeof(stepHdr));
        fgSendAll(fd, &stepReq, sizeof(stepReq));
        fgRecvAll(fd, &stepResp, sizeof(stepResp));
    }

    std::vector<double> rttMs, engineMs;
    rttMs.reserve(iters); engineMs.reserve(iters);
    bool usedFences = false;

    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        if (!fgSendAll(fd, &stepHdr, sizeof(stepHdr)) || !fgSendAll(fd, &stepReq, sizeof(stepReq)) ||
            !fgRecvAll(fd, &stepResp, sizeof(stepResp)) || stepResp.status != 0) {
            std::fprintf(stderr, "[client] FG_OP_STEP failed at iter %d\n", i);
            break;
        }
        auto t1 = std::chrono::steady_clock::now();
        rttMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        engineMs.push_back(stepResp.frameMs);
        usedFences = (stepResp.usedFences != 0);
    }

    if (!rttMs.empty()) {
        std::sort(rttMs.begin(), rttMs.end());
        std::sort(engineMs.begin(), engineMs.end());
        double rttAvg = std::accumulate(rttMs.begin(), rttMs.end(), 0.0) / rttMs.size();
        double engAvg = std::accumulate(engineMs.begin(), engineMs.end(), 0.0) / engineMs.size();
        std::printf("[client] Cross-Process 1080p (%zu iters, fences=%s):\n", rttMs.size(), usedFences ? "ON" : "OFF");
        std::printf("  Daemon Engine Time  -> avg: %.3f ms | min: %.3f ms | p95: %.3f ms\n",
                    engAvg, engineMs.front(), engineMs[size_t(engineMs.size() * 0.95)]);
        std::printf("  Full Client RTT     -> avg: %.3f ms | min: %.3f ms | p95: %.3f ms (IPC overhead: %.3f ms)\n",
                    rttAvg, rttMs.front(), rttMs[size_t(rttMs.size() * 0.95)], rttAvg - engAvg);
    }

    // Tell daemon to exit cleanly
    FgIpcHdr stopHdr{FGMTK_IPC_MAGIC, FG_OP_STOP, 0};
    int32_t stopAck = 0;
    fgSendAll(fd, &stopHdr, sizeof(stopHdr));
    fgRecvAll(fd, &stopAck, sizeof(stopAck));

    AHardwareBuffer_release(bT0);
    AHardwareBuffer_release(bT1);
    AHardwareBuffer_release(bOut);
    close(fd);
    return 0;
}
