#include "fgmtk_ipc.hpp"
#include "fgmtk_live_engine.hpp"
#include "fgmtk_fsr4_engine.hpp"
#include "fsr412_lite_zc_s8_wpack.h"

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
#include <sched.h>
#include <sys/resource.h>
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
    for (int attempt = 0; attempt < 200; ++attempt) {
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
    AHardwareBuffer* npuLowAhwb[FGMTK_MAX_SLOTS]{};
    AHardwareBuffer* npuFlowAhwb[FGMTK_MAX_SLOTS]{};
    std::unique_ptr<fgmtk_fsr4::FgMtkFsr4Engine> fsr4Engine;
    AHardwareBuffer* fsr4Ahwb[fgmtk_fsr4::kMaxSlots]{};

    auto cleanupSlots = [&]() {
        for (uint32_t i = 0; i < FGMTK_MAX_SLOTS; ++i) {
            if (engine) {
                engine->destroyImportedImage(inSlots[i].frame);
                engine->destroyImportedImage(outSlots[i].frame);
                engine->destroyNpuSlot(i);
            }
            if (inSlots[i].ahwb)  { AHardwareBuffer_release(inSlots[i].ahwb);  inSlots[i].ahwb = nullptr; }
            if (outSlots[i].ahwb) { AHardwareBuffer_release(outSlots[i].ahwb); outSlots[i].ahwb = nullptr; }
            if (npuLowAhwb[i])    { AHardwareBuffer_release(npuLowAhwb[i]);    npuLowAhwb[i] = nullptr; }
            if (npuFlowAhwb[i])   { AHardwareBuffer_release(npuFlowAhwb[i]);   npuFlowAhwb[i] = nullptr; }
        }
        for (uint32_t i = 0; i < fgmtk_fsr4::kMaxSlots; ++i) {
            if (fsr4Engine) fsr4Engine->destroySlot(i);
            if (fsr4Ahwb[i]) { AHardwareBuffer_release(fsr4Ahwb[i]); fsr4Ahwb[i] = nullptr; }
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
                    ? VK_IMAGE_USAGE_SAMPLED_BIT
                    : (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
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
                const auto& f0 = inSlots[req.t0Slot].frame;
                const auto& f1 = inSlots[req.t1Slot].frame;
                const auto& fO = outSlots[req.outSlot].frame;
                if (f0.view && f1.view && fO.fb) {
                    LiveStepStats st{};
                    if (engine->synthesizeZeroCopy(f0, f1, fO, req.sharpness, req.sceneCut, &st)) {
                        resp.status = 0;
                        resp.frameMs = float(st.totalSubmitToPresentMs);
                        resp.usedFences = st.usedHardwareFences ? 1u : 0u;
                    }
                }
            }
            if (!fgSendAll(cfd, &resp, sizeof(resp))) break;
        } else if (hdr.op == FG_OP_INIT_NPU && hdr.payloadBytes == 0) {
            cleanupSlots();
            engine.reset();
            engine = std::make_unique<FgMtkLiveEngine>();
            bool ok = engine->initNpuOnly(spec);
            FgInitNpuResp resp{};
            resp.status = ok ? 0 : -1;
            if (ok) {
                resp.compileMs = float(engine->compileTimeMs());
                resp.lowW = engine->lowWidth();
                resp.lowH = engine->lowHeight();
                resp.flowW = engine->flowWidth();
                resp.flowH = engine->flowHeight();
                resp.lowAllocBytes = uint32_t(engine->lowAllocBytes());
                resp.flowAllocBytes = uint32_t(engine->flowAllocBytes());
            }
            if (!fgSendAll(cfd, &resp, sizeof(resp))) break;
            if (!ok) { engine.reset(); break; }
            std::printf("[fgmtkd] Pure-NPU session init (0%% GPU) | low=%ux%u flow=%ux%u | MDLA load: %.2f ms\n",
                        resp.lowW, resp.lowH, resp.flowW, resp.flowH, resp.compileMs);
            std::fflush(stdout);
        } else if (hdr.op == FG_OP_REG_NPU_SLOT && hdr.payloadBytes == sizeof(FgRegNpuSlotReq)) {
            FgRegNpuSlotReq req{};
            if (!fgRecvAll(cfd, &req, sizeof(req))) break;
            AHardwareBuffer* lowBuf = nullptr;
            AHardwareBuffer* flowBuf = nullptr;
            int rcL = AHardwareBuffer_recvHandleFromUnixSocket(cfd, &lowBuf);
            int rcF = AHardwareBuffer_recvHandleFromUnixSocket(cfd, &flowBuf);
            int32_t status = -1;
            if (rcL == 0 && rcF == 0 && lowBuf && flowBuf && engine && req.slotIdx < FGMTK_MAX_SLOTS) {
                engine->destroyNpuSlot(req.slotIdx);
                if (npuLowAhwb[req.slotIdx])  AHardwareBuffer_release(npuLowAhwb[req.slotIdx]);
                if (npuFlowAhwb[req.slotIdx]) AHardwareBuffer_release(npuFlowAhwb[req.slotIdx]);
                npuLowAhwb[req.slotIdx]  = lowBuf;
                npuFlowAhwb[req.slotIdx] = flowBuf;
                if (engine->registerNpuSlot(req.slotIdx, lowBuf, flowBuf)) status = 0;
            } else {
                if (lowBuf)  AHardwareBuffer_release(lowBuf);
                if (flowBuf) AHardwareBuffer_release(flowBuf);
            }
            if (!fgSendAll(cfd, &status, sizeof(status))) break;
        } else if (hdr.op == FG_OP_RUN_NPU && hdr.payloadBytes == sizeof(FgRunNpuReq)) {
            FgRunNpuReq req{};
            if (!fgRecvAll(cfd, &req, sizeof(req))) break;
            FgRunNpuResp resp{-1, 0.0f};
            if (engine && req.slotIdx < FGMTK_MAX_SLOTS) {
                double ms = 0.0;
                if (engine->runNpuSlot(req.slotIdx, &ms)) {
                    resp.status = 0;
                    resp.npuMs = float(ms);
                }
            }
            if (!fgSendAll(cfd, &resp, sizeof(resp))) break;
        } else if (hdr.op == FG_OP_INIT_FSR4 && hdr.payloadBytes == 0) {
            for (uint32_t i = 0; i < fgmtk_fsr4::kMaxSlots; ++i) {
                if (fsr4Engine) fsr4Engine->destroySlot(i);
                if (fsr4Ahwb[i]) { AHardwareBuffer_release(fsr4Ahwb[i]); fsr4Ahwb[i] = nullptr; }
            }
            fsr4Engine = std::make_unique<fgmtk_fsr4::FgMtkFsr4Engine>();
            bool ok = fsr4Engine->init(kFsr412LiteS8Wpack, sizeof(kFsr412LiteS8Wpack));
            FgInitFsr4Resp resp{};
            resp.status = ok ? 0 : -1;
            if (ok) {
                resp.compileMs     = float(fsr4Engine->compileTimeMs());
                resp.inW           = fsr4Engine->inWidth();
                resp.inH           = fsr4Engine->inHeight();
                resp.inAllocBytes  = uint32_t(fsr4Engine->inAllocBytes());
                resp.outAllocBytes = uint32_t(fsr4Engine->outAllocBytes());
                resp.outOffset     = fgmtk_fsr4::kScratchOutOffset;
                resp.slotBytes     = fgmtk_fsr4::kScratchSlotBytes;
            } else {
                fsr4Engine.reset();
            }
            if (!fgSendAll(cfd, &resp, sizeof(resp))) break;
            if (ok) {
                std::printf("[fgmtkd] FSR 4.1.2 Lite S8 MDLA init OK | %ux%ux16 | compile=%.2fms\n",
                            resp.inW, resp.inH, resp.compileMs);
                std::fflush(stdout);
            }
        } else if (hdr.op == FG_OP_REG_FSR4_SLOT && hdr.payloadBytes == sizeof(FgRegFsr4SlotReq)) {
            FgRegFsr4SlotReq req{};
            if (!fgRecvAll(cfd, &req, sizeof(req))) break;
            AHardwareBuffer* buf = nullptr;
            int rcB = AHardwareBuffer_recvHandleFromUnixSocket(cfd, &buf);
            int32_t status = -1;
            if (rcB == 0 && buf && fsr4Engine && req.slotIdx < fgmtk_fsr4::kMaxSlots) {
                fsr4Engine->destroySlot(req.slotIdx);
                if (fsr4Ahwb[req.slotIdx]) AHardwareBuffer_release(fsr4Ahwb[req.slotIdx]);
                fsr4Ahwb[req.slotIdx] = buf;
                if (fsr4Engine->registerSlot(req.slotIdx, buf, req.inOffset, req.outOffset)) status = 0;
            } else if (buf) {
                AHardwareBuffer_release(buf);
            }
            if (!fgSendAll(cfd, &status, sizeof(status))) break;
        } else if (hdr.op == FG_OP_RUN_FSR4 && hdr.payloadBytes == sizeof(FgRunNpuReq)) {
            FgRunNpuReq req{};
            if (!fgRecvAll(cfd, &req, sizeof(req))) break;
            FgRunNpuResp resp{-1, 0.0f};
            if (fsr4Engine && req.slotIdx < fgmtk_fsr4::kMaxSlots) {
                double ms = 0.0;
                if (fsr4Engine->runSlot(req.slotIdx, &ms)) {
                    resp.status = 0;
                    resp.npuMs = float(ms);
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

static void boostDaemonScheduling() {
    // Pin fgmtkd to performance/prime CPU cores (all cores faster than the efficiency cluster)
    long freqs[16];
    long minF = 0, maxF = 0;
    int cpuCount = 0;
    for (int i = 0; i < 16; ++i) {
        freqs[i] = -1;
        char path[96];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        FILE* fp = std::fopen(path, "r");
        if (!fp) continue;
        long f = 0;
        if (std::fscanf(fp, "%ld", &f) == 1 && f > 0) {
            freqs[i] = f;
            if (minF == 0 || f < minF) minF = f;
            if (f > maxF) maxF = f;
            ++cpuCount;
        }
        std::fclose(fp);
    }
    if (cpuCount > 0 && maxF > minF) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        int pinned = 0;
        for (int i = 0; i < 16; ++i) {
            if (freqs[i] > minF) {
                CPU_SET(i, &mask);
                ++pinned;
            }
        }
        if (pinned > 0) sched_setaffinity(0, sizeof(mask), &mask);
    }

    // Elevate to low-priority SCHED_FIFO for deterministic IPC/fence wakeups; fallback to nice -19
    struct sched_param sp{};
    sp.sched_priority = 2;
    if (sched_setscheduler(0, SCHED_FIFO, &sp) != 0) {
        setpriority(PRIO_PROCESS, 0, -19);
    }
}

int main(int argc, char** argv) {
    std::signal(SIGINT, onSig);
    std::signal(SIGTERM, onSig);
    boostDaemonScheduling();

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

    // Benchmark 75% (1440x810) -> 1080p (1920x1080) true FSR1 EASU+RCAS across all 3 paths
    const uint32_t inW = 1440, inH = 810, outW = 1920, outH = 1080;
    FgMtkLiveEngine engine;
    if (!engine.init(inW, inH, outW, outH, spec)) return 1;
    AHardwareBuffer *b0 = nullptr, *b1 = nullptr, *bO = nullptr;
    FgMtkLiveEngine::ImportedFrame f0{}, f1{}, fO{};
    auto mk = [&](uint32_t w, uint32_t h, VkImageUsageFlags u, AHardwareBuffer*& b, FgMtkLiveEngine::ImportedFrame& f) {
        AHardwareBuffer_Desc d{w, h, 1, AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM,
                               AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT, 0, 0, 0};
        return AHardwareBuffer_allocate(&d, &b) == 0 && engine.importAHardwareBufferImage(b, w, h, u, f);
    };
    if (!mk(inW, inH, VK_IMAGE_USAGE_SAMPLED_BIT, b0, f0) ||
        !mk(inW, inH, VK_IMAGE_USAGE_SAMPLED_BIT, b1, f1) ||
        !mk(outW, outH, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, bO, fO)) return 1;

    auto runBench = [&](const char* label, uint32_t flags, float sharp) {
        for (int i = 0; i < 15; ++i) engine.synthesizeZeroCopy(f0, f1, fO, sharp, flags);
        std::vector<double> t(100); bool fOn = false;
        for (int i = 0; i < 100; ++i) {
            LiveStepStats st{};
            engine.synthesizeZeroCopy(f0, f1, fO, sharp, flags, &st);
            t[i] = st.totalSubmitToPresentMs; fOn = st.usedHardwareFences;
        }
        std::sort(t.begin(), t.end());
        double avg = std::accumulate(t.begin(), t.end(), 0.0) / t.size();
        std::printf("[fgmtkd] %-26s (F:%s) -> avg: %.3f ms | min: %.3f ms | p95: %.3f ms\n",
                    label, fOn ? "ON " : "OFF", avg, t.front(), t[95]);
    };

    runBench("GPU Smooth Flow + SGSR1", (1u << 3u), 0.55f);
    runBench("GPU Smooth Flow + FSR1",  (2u << 3u), 0.65f);
    runBench("T1 Passthrough SGSR1",    FG_FLAG_PASSTHROUGH_T1 | (1u << 3u), 0.55f);
    runBench("T1 Passthrough FSR1",     FG_FLAG_PASSTHROUGH_T1 | (2u << 3u), 0.65f);
    runBench("MDLA 5.0 RIFE v4.17L+SGSR1", FG_FLAG_USE_NPU_FLOW | (1u << 3u), 0.55f);
    runBench("MDLA 5.0 SYNC (no fence)", FG_FLAG_USE_NPU_FLOW | FG_FLAG_NO_FENCE | (1u << 3u), 0.55f);
    { LiveStepStats st{}; engine.synthesizeZeroCopy(f0, f1, fO, 0.55f, FG_FLAG_USE_NPU_FLOW | FG_FLAG_NO_FENCE | (1u << 3u), &st);
      std::printf("[fgmtkd] Sync breakdown -> downscale: %.3f ms | MDLA: %.3f ms | warp+SGSR1: %.3f ms\n", st.dsMs, st.npuMs, st.wpMs); }

    // Sanity-verify RIFE v4.6 motion direction on a synthetic +16px horizontal shift (expected mv0x < 0, mv1x < 0 after sign-bake)
    AHardwareBuffer *s0 = nullptr, *s1 = nullptr;
    FgMtkLiveEngine::ImportedFrame sf0{}, sf1{};
    auto mkCpu = [&](int shiftX, AHardwareBuffer*& b, FgMtkLiveEngine::ImportedFrame& f) {
        AHardwareBuffer_Desc desc{inW, inH, 1, AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM,
                                  AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, 0, 0, 0};
        if (AHardwareBuffer_allocate(&desc, &b) != 0) return false;
        void* ptr = nullptr;
        AHardwareBuffer_Desc realDesc{};
        void* alib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        auto pDesc = alib ? (void(*)(const AHardwareBuffer*, AHardwareBuffer_Desc*))dlsym(alib, "AHardwareBuffer_describe") : nullptr;
        auto pLock = alib ? (int(*)(AHardwareBuffer*, uint64_t, int32_t, const ARect*, void**))dlsym(alib, "AHardwareBuffer_lock") : nullptr;
        auto pUnlock = alib ? (int(*)(AHardwareBuffer*, int32_t*))dlsym(alib, "AHardwareBuffer_unlock") : nullptr;
        if (pDesc) pDesc(b, &realDesc);
        if (pLock && pUnlock && pLock(b, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, nullptr, &ptr) == 0 && ptr) {
            uint8_t* px = static_cast<uint8_t*>(ptr);
            for (uint32_t y = 0; y < inH; ++y) {
                for (uint32_t x = 0; x < inW; ++x) {
                    int sx = int(x) - shiftX;
                    uint8_t v = (((sx + 1024) % 192) < 96) ? 225 : 30;
                    size_t o = (size_t(y) * realDesc.stride + x) * 4;
                    px[o + 0] = v; px[o + 1] = uint8_t(v * 0.8f); px[o + 2] = uint8_t(255 - v); px[o + 3] = 255;
                }
            }
            pUnlock(b, nullptr);
        }
        return engine.importAHardwareBufferImage(b, inW, inH, VK_IMAGE_USAGE_SAMPLED_BIT, f);
    };
    if (mkCpu(0, s0, sf0) && mkCpu(24, s1, sf1)) {
        engine.synthesizeZeroCopy(sf0, sf1, fO, 0.0f, FG_FLAG_USE_NPU_FLOW);
        float fl[5]{};
        engine.debugReadCenterFlow(fl);
        std::printf("[fgmtkd] Shifted-frame RIFE flow check (+24px X): mv0=(%.2f, %.2f) mv1=(%.2f, %.2f) maskLogit=%.2f\n",
                    fl[0], fl[1], fl[2], fl[3], fl[4]);
        engine.destroyImportedImage(sf0); engine.destroyImportedImage(sf1);
        AHardwareBuffer_release(s0); AHardwareBuffer_release(s1);
    }

    engine.destroyImportedImage(f0); engine.destroyImportedImage(f1); engine.destroyImportedImage(fO);
    AHardwareBuffer_release(b0); AHardwareBuffer_release(b1); AHardwareBuffer_release(bO);
    return 0;
}
