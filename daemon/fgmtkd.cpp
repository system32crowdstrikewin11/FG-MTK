#include "fgmtk_live_engine.hpp"
#include "mediandk_dl.h"

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

static std::atomic<bool> gRunning{true};
static void onSig(int) { gRunning = false; }

static int startControlSocket(const char* abstractName) {
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (fd < 0) return -1;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path + 1, abstractName, sizeof(addr.sun_path) - 2);
    socklen_t len = offsetof(sockaddr_un, sun_path) + 1 + std::strlen(abstractName);
    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), len) < 0 || listen(fd, 4) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

int main(int argc, char** argv) {
    std::signal(SIGINT, onSig);
    std::signal(SIGTERM, onSig);

    const char* modelPath = (argc > 1) ? argv[1] : "/data/local/tmp/ifnet_lite_480x270.fgbin";
    uint32_t inW  = (argc > 2) ? std::atoi(argv[2]) : 1920;
    uint32_t inH  = (argc > 3) ? std::atoi(argv[3]) : 1080;
    uint32_t outW = (argc > 4) ? std::atoi(argv[4]) : inW;
    uint32_t outH = (argc > 5) ? std::atoi(argv[5]) : inH;
    int benchIters = (argc > 6) ? std::atoi(argv[6]) : 100;

    MediaNdkAPI mapi{};
    if (!loadMediaNdk(mapi)) {
        std::fprintf(stderr, "[fgmtkd] Failed to load libmediandk.so\n");
        return 1;
    }

    FgModelSpec spec;
    if (!FgModelSpec::loadFromFile(modelPath, spec)) {
        std::fprintf(stderr, "[fgmtkd] Failed to load model: %s\n", modelPath);
        return 1;
    }

    FgMtkLiveEngine engine;
    if (!engine.init(inW, inH, outW, outH, spec)) {
        std::fprintf(stderr, "[fgmtkd] FgMtkLiveEngine init failed\n");
        return 1;
    }

    // Create zero-copy AImageReader producer/consumer buffers (mirrors SurfaceFlinger VirtualDisplay output)
    AImageReader* reader = nullptr;
    uint64_t usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT;
    if (mapi.AImageReader_newWithUsage(int32_t(inW), int32_t(inH), AIMAGE_FORMAT_RGBA_8888, usage, 4, &reader) != AMEDIA_OK || !reader) {
        std::fprintf(stderr, "[fgmtkd] AImageReader_newWithUsage failed\n");
        return 1;
    }

    // Allocate 3 external AHardwareBuffers (T0, T1, Out) imported directly as VkImages (zero staging)
    auto allocExternalImg = [&](uint32_t w, uint32_t h, VkImageUsageFlags vkUsage,
                                AHardwareBuffer*& ahwb, FgMtkLiveEngine::ImportedFrame& imp) -> bool {
        AHardwareBuffer_Desc d{w, h, 1, AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM,
                               AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT, 0, 0, 0};
        if (AHardwareBuffer_allocate(&d, &ahwb) != 0 || !ahwb) return false;
        return engine.importAHardwareBufferImage(ahwb, w, h, vkUsage, imp);
    };

    AHardwareBuffer *ahwbT0 = nullptr, *ahwbT1 = nullptr, *ahwbOut = nullptr;
    FgMtkLiveEngine::ImportedFrame imgT0{}, imgT1{}, imgOut{};
    if (!allocExternalImg(inW, inH, VK_IMAGE_USAGE_SAMPLED_BIT, ahwbT0, imgT0) ||
        !allocExternalImg(inW, inH, VK_IMAGE_USAGE_SAMPLED_BIT, ahwbT1, imgT1) ||
        !allocExternalImg(outW, outH, VK_IMAGE_USAGE_STORAGE_BIT, ahwbOut, imgOut)) {
        std::fprintf(stderr, "[fgmtkd] Failed to import external AHardwareBuffers into Vulkan\n");
        return 1;
    }

    int ctlFd = startControlSocket("fgmtk_ctl");
    std::printf("[fgmtkd] Live Zero-Copy Engine Ready | MDLA load: %.2f ms | HW Sync Fences: %s | Socket @fgmtk_ctl: %s\n",
                engine.compileTimeMs(),
                engine.hardwareFenceSupported() ? "ACTIVE" : "FALLBACK",
                (ctlFd >= 0) ? "LISTENING" : "SKIPPED");

    // Warmup + End-to-End Zero-Copy Latency Check
    for (int i = 0; i < 15; ++i) {
        engine.synthesizeZeroCopy(imgT0.view, imgT1.view, imgOut.view, 0.0f, false);
    }

    std::vector<double> times;
    times.reserve(benchIters);
    bool fencedUsed = false;
    for (int i = 0; i < benchIters && gRunning; ++i) {
        LiveStepStats st{};
        if (!engine.synthesizeZeroCopy(imgT0.view, imgT1.view, imgOut.view, 0.0f, false, &st)) {
            std::fprintf(stderr, "[fgmtkd] synthesizeZeroCopy failed at iter %d\n", i);
            break;
        }
        times.push_back(st.totalSubmitToPresentMs);
        fencedUsed = st.usedHardwareFences;
    }

    if (!times.empty()) {
        std::sort(times.begin(), times.end());
        double avg = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        double p95 = times[size_t(times.size() * 0.95)];
        std::printf("[fgmtkd] Zero-Copy 1080p (%zu iters, fences=%s) -> avg: %.3f ms | min: %.3f ms | p95: %.3f ms | max FPS: %.1f\n",
                    times.size(), fencedUsed ? "ON" : "OFF", avg, times.front(), p95, 1000.0 / avg);
    }

    if (ctlFd >= 0) close(ctlFd);
    engine.destroyImportedImage(imgT0);
    engine.destroyImportedImage(imgT1);
    engine.destroyImportedImage(imgOut);
    if (ahwbT0) AHardwareBuffer_release(ahwbT0);
    if (ahwbT1) AHardwareBuffer_release(ahwbT1);
    if (ahwbOut) AHardwareBuffer_release(ahwbOut);
    mapi.AImageReader_delete(reader);
    return 0;
}
