#include "fgmtk_ipc.hpp"
#include "fgmtk_live_engine.hpp"

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

static std::atomic<bool> gRunning{true};
static void onSig(int) { gRunning = false; }

struct SlotEntry {
    AHardwareBuffer* ahwb = nullptr;
    FgMtkLiveEngine::ImportedFrame frame{};
};

static int startControlSocket(const char* abstractName) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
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

static int connectAbstractSocket(const char* abstractName) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path + 1, abstractName, sizeof(addr.sun_path) - 2);
    socklen_t len = offsetof(sockaddr_un, sun_path) + 1 + std::strlen(abstractName);
    for (int attempt = 0; attempt < 40; ++attempt) {
        if (connect(fd, reinterpret_cast<sockaddr*>(&addr), len) == 0) return fd;
        usleep(25000);
    }
    close(fd);
    return -1;
}

static void handleClient(int cfd, const FgModelSpec& spec) {
    std::unique_ptr<FgMtkLiveEngine> engine;
    SlotEntry inSlots[FGMTK_MAX_SLOTS]{};
    SlotEntry outSlots[FGMTK_MAX_SLOTS]{};

    auto cleanupSlots = [&]() {
        for (uint32_t i = 0; i < FGMTK_MAX_SLOTS; ++i) {
            if (engine) {
                engine->destroyImportedImage(inSlots[i].frame);
                engine->destroyImportedImage(outSlots[i].frame);
            }
            if (inSlots[i].ahwb)  { AHardwareBuffer_release(inSlots[i].ahwb);  inSlots[i].ahwb = nullptr; }
            if (outSlots[i].ahwb) { AHardwareBuffer_release(outSlots[i].ahwb); outSlots[i].ahwb = nullptr; }
        }
    };

    while (gRunning) {
        FgIpcHdr hdr{};
        if (!fgRecvAll(cfd, &hdr, sizeof(hdr))) break;
        if (hdr.magic != FGMTK_IPC_MAGIC) break;

        if (hdr.op == FG_OP_INIT && hdr.payloadBytes == sizeof(FgInitReq)) {
            FgInitReq req{};
            if (!fgRecvAll(cfd, &req, sizeof(req))) break;
            cleanupSlots();
            engine.reset();
            engine = std::make_unique<FgMtkLiveEngine>();
            bool ok = engine->init(req.inW, req.inH, req.outW, req.outH, spec);
            FgInitResp resp{ok ? 0 : -1, ok ? float(engine->compileTimeMs()) : 0.0f,
                            (ok && engine->hardwareFenceSupported()) ? 1u : 0u};
            if (!fgSendAll(cfd, &resp, sizeof(resp))) break;
            if (!ok) { engine.reset(); break; }
            std::printf("[fgmtkd] Session init %ux%u -> %ux%u | MDLA load: %.2f ms | HW Fences: %s\n",
                        req.inW, req.inH, req.outW, req.outH, resp.compileMs, resp.hwFences ? "ON" : "OFF");
            std::fflush(stdout);
        } else if (hdr.op == FG_OP_REG_BUF && hdr.payloadBytes == sizeof(FgRegBufReq)) {
            FgRegBufReq req{};
            if (!fgRecvAll(cfd, &req, sizeof(req))) break;
            AHardwareBuffer* recvBuf = nullptr;
            int rc = AHardwareBuffer_recvHandleFromUnixSocket(cfd, &recvBuf);
            int32_t status = -1;
            if (rc == 0 && recvBuf && engine && req.slotIdx < FGMTK_MAX_SLOTS) {
                SlotEntry& dst = (req.kind == FG_SLOT_INPUT) ? inSlots[req.slotIdx] : outSlots[req.slotIdx];
                engine->destroyImportedImage(dst.frame);
                if (dst.ahwb) AHardwareBuffer_release(dst.ahwb);
                dst.ahwb = recvBuf;
                VkImageUsageFlags usage = (req.kind == FG_SLOT_INPUT)
                    ? VK_IMAGE_USAGE_SAMPLED_BIT : VK_IMAGE_USAGE_STORAGE_BIT;
                if (engine->importAHardwareBufferImage(recvBuf, req.width, req.height, usage, dst.frame)) {
                    status = 0;
                }
            } else if (recvBuf) {
                AHardwareBuffer_release(recvBuf);
            }
            if (!fgSendAll(cfd, &status, sizeof(status))) break;
        } else if (hdr.op == FG_OP_STEP && hdr.payloadBytes == sizeof(FgStepReq)) {
            FgStepReq req{};
            if (!fgRecvAll(cfd, &req, sizeof(req))) break;
            FgStepResp resp{-1, 0.0f, 0};
            if (engine && req.t0Slot < FGMTK_MAX_SLOTS && req.t1Slot < FGMTK_MAX_SLOTS && req.outSlot < FGMTK_MAX_SLOTS) {
                VkImageView v0 = inSlots[req.t0Slot].frame.view;
                VkImageView v1 = inSlots[req.t1Slot].frame.view;
                VkImageView vO = outSlots[req.outSlot].frame.view;
                if (v0 && v1 && vO) {
                    LiveStepStats st{};
                    if (engine->synthesizeZeroCopy(v0, v1, vO, req.sharpness, req.sceneCut != 0, &st)) {
                        resp.status = 0;
                        resp.frameMs = float(st.totalSubmitToPresentMs);
                        resp.usedFences = st.usedHardwareFences ? 1u : 0u;
                    }
                }
            }
            if (!fgSendAll(cfd, &resp, sizeof(resp))) break;
        } else if (hdr.op == FG_OP_STOP) {
            int32_t ok = 0;
            fgSendAll(cfd, &ok, sizeof(ok));
            gRunning = false;
            break;
        } else {
            break;
        }
    }

    cleanupSlots();
    close(cfd);
}

int main(int argc, char** argv) {
    std::signal(SIGINT, onSig);
    std::signal(SIGTERM, onSig);

    // Mode 1: Reverse-connect to Android app's abstract socket (SELinux-safe: su -> untrusted_app)
    if (argc > 2 && std::strcmp(argv[1], "--connect") == 0) {
        const char* sockName = argv[2];
        const char* modelPath = (argc > 3) ? argv[3] : "/data/local/tmp/ifnet_lite_480x270.fgbin";
        FgModelSpec spec;
        if (!FgModelSpec::loadFromFile(modelPath, spec)) {
            std::fprintf(stderr, "[fgmtkd] Failed to load model: %s\n", modelPath);
            return 1;
        }
        int cfd = connectAbstractSocket(sockName);
        if (cfd < 0) {
            std::fprintf(stderr, "[fgmtkd] Failed to connect to @%s\n", sockName);
            return 1;
        }
        handleClient(cfd, spec);
        return 0;
    }

    // Mode 2: Listen on @fgmtk_ctl (root-to-root IPC)
    bool serveMode = (argc > 1 && std::strcmp(argv[1], "--serve") == 0);
    const char* modelPath = serveMode
        ? ((argc > 2) ? argv[2] : "/data/local/tmp/ifnet_lite_480x270.fgbin")
        : ((argc > 1 && std::strcmp(argv[1], "--bench") != 0) ? argv[1] : "/data/local/tmp/ifnet_lite_480x270.fgbin");

    FgModelSpec spec;
    if (!FgModelSpec::loadFromFile(modelPath, spec)) {
        std::fprintf(stderr, "[fgmtkd] Failed to load model: %s\n", modelPath);
        return 1;
    }

    if (serveMode) {
        int sfd = startControlSocket(FGMTK_SOCKET_NAME);
        if (sfd < 0) {
            std::fprintf(stderr, "[fgmtkd] Failed to bind @%s\n", FGMTK_SOCKET_NAME);
            return 1;
        }
        std::printf("[fgmtkd] Serving zero-copy IPC on @%s (model: %s)\n", FGMTK_SOCKET_NAME, modelPath);
        std::fflush(stdout);
        while (gRunning) {
            pollfd pfd{sfd, POLLIN, 0};
            if (poll(&pfd, 1, 200) > 0 && (pfd.revents & POLLIN)) {
                int cfd = accept(sfd, nullptr, nullptr);
                if (cfd >= 0) handleClient(cfd, spec);
            }
        }
        close(sfd);
        return 0;
    }

    // Mode 3: Standalone benchmark
    FgMtkLiveEngine engine;
    if (!engine.init(1920, 1080, 1920, 1080, spec)) return 1;
    AHardwareBuffer *b0 = nullptr, *b1 = nullptr, *bO = nullptr;
    FgMtkLiveEngine::ImportedFrame f0{}, f1{}, fO{};
    auto mk = [&](VkImageUsageFlags u, AHardwareBuffer*& b, FgMtkLiveEngine::ImportedFrame& f) {
        AHardwareBuffer_Desc d{1920, 1080, 1, AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM,
                               AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT, 0, 0, 0};
        return AHardwareBuffer_allocate(&d, &b) == 0 && engine.importAHardwareBufferImage(b, 1920, 1080, u, f);
    };
    if (!mk(VK_IMAGE_USAGE_SAMPLED_BIT, b0, f0) || !mk(VK_IMAGE_USAGE_SAMPLED_BIT, b1, f1) || !mk(VK_IMAGE_USAGE_STORAGE_BIT, bO, fO)) return 1;
    for (int i = 0; i < 15; ++i) engine.synthesizeZeroCopy(f0.view, f1.view, fO.view, 0.0f, false);
    std::vector<double> t(100);
    bool fences = false;
    for (int i = 0; i < 100; ++i) {
        LiveStepStats st{};
        engine.synthesizeZeroCopy(f0.view, f1.view, fO.view, 0.0f, false, &st);
        t[i] = st.totalSubmitToPresentMs;
        fences = st.usedHardwareFences;
    }
    std::sort(t.begin(), t.end());
    double avg = std::accumulate(t.begin(), t.end(), 0.0) / t.size();
    std::printf("[fgmtkd] Bench 1080p (fences=%s) -> avg: %.3f ms | min: %.3f ms | p95: %.3f ms\n",
                fences ? "ON" : "OFF", avg, t.front(), t[95]);
    engine.destroyImportedImage(f0); engine.destroyImportedImage(f1); engine.destroyImportedImage(fO);
    AHardwareBuffer_release(b0); AHardwareBuffer_release(b1); AHardwareBuffer_release(bO);
    return 0;
}
