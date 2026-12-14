#define VK_USE_PLATFORM_ANDROID_KHR 1

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <android/hardware_buffer.h>
#include <android/log.h>
#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_android.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "downscale_tex.spv.h"
#include "flow_unpack.spv.h"
#include "fullscreen_vert.spv.h"
#include "warp_frag.spv.h"
#include "fsr3_gpu_pipeline.hpp"

#include "fgmtk_flags.h"
#include "sgsr1.spv.h"
#include "fgmtk_fsr4_vk.hpp"
#include "fgmtk_ipc.hpp"
#include "zygisk.hpp"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  "FGMTK_ZYGISK", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN,  "FGMTK_ZYGISK", __VA_ARGS__)

#ifndef EGL_NATIVE_BUFFER_ANDROID
#define EGL_NATIVE_BUFFER_ANDROID 0x3140
#endif
#ifndef EGL_IMAGE_PRESERVED_KHR
#define EGL_IMAGE_PRESERVED_KHR 0x30D2
#endif

namespace {

constexpr const char* kConfigPath = "/data/adb/fgmtk/targets.conf";
constexpr const char* kDaemonBin  = "/data/adb/modules/fgmtk_zygisk/bin/fgmtkd";
constexpr const char* kModelPath  = "/data/adb/modules/fgmtk_zygisk/bin/ifnet_lite_480x270.fgbin";

static int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static int64_t monoNowNs() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL + static_cast<int64_t>(ts.tv_nsec);
}

// ---------- Runtime Config ----------
struct FgConfig {
    bool enabled = true;
    std::string api = "auto";
    std::string backend = "npu";
    std::string preset = "60to120";
    int64_t targetInputNs = 16'666'667LL;
    bool forcePresentMode = true;
    VkPresentModeKHR forcedPresentMode = VK_PRESENT_MODE_FIFO_KHR;
    float sharpness = 0.25f;
    bool splitWipe = false;
    std::string upscale = "off"; // off | sgsr1
    std::string outRes = "native"; // native | game | 1080p | 900p
    std::string swapImgs = "auto"; // auto (9) | 8 | 6 | 4 | app
    float minFps = 22.0f;
    float maxFps = 105.0f;
};

static FgConfig g_cfg;
static std::string g_pkg;
static int g_listenFd = -1;
static const char* g_lastFailReason = "init";

static void parseConfigString(const std::string& raw, FgConfig& c) {
    std::istringstream iss(raw);
    std::string tok;
    while (iss >> tok) {
        auto eq = tok.find('=');
        if (eq == std::string::npos) continue;
        std::string k = tok.substr(0, eq);
        std::string v = tok.substr(eq + 1);
        if (k == "enabled") c.enabled = (v != "0");
        else if (k == "api") c.api = v;
        else if (k == "backend") c.backend = v;
        else if (k == "preset") {
            c.preset = v;
            if (v == "60to120")      c.targetInputNs = 16'666'667LL;
            else if (v == "45to90")  c.targetInputNs = 22'222'222LL;
            else if (v == "40to120") c.targetInputNs = 25'000'000LL;
            else if (v == "30to60")  c.targetInputNs = 33'333'333LL;
            else                     c.targetInputNs = 0;
        } else if (k == "present") {
            if (v == "fifo") {
                c.forcePresentMode = true;
                c.forcedPresentMode = VK_PRESENT_MODE_FIFO_KHR;
            } else if (v == "mailbox") {
                c.forcePresentMode = true;
                c.forcedPresentMode = VK_PRESENT_MODE_MAILBOX_KHR;
            } else {
                c.forcePresentMode = false;
            }
        } else if (k == "sharpen" || k == "sharpness") {
            c.sharpness = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
        } else if (k == "split") {
            c.splitWipe = (v == "1");
        } else if (k == "upscale") {
            c.upscale = v;
        } else if (k == "outres") {
            c.outRes = v;
        } else if (k == "swapimgs") {
            c.swapImgs = v;
        } else if (k == "minfps") {
            c.minFps = std::clamp(std::strtof(v.c_str(), nullptr), 10.0f, 60.0f);
        } else if (k == "maxfps") {
            c.maxFps = std::clamp(std::strtof(v.c_str(), nullptr), 45.0f, 240.0f);
        }
    }
}

static bool allowVulkan() { return g_cfg.api != "opengl"; }
static bool allowOpenGL() { return g_cfg.api != "vulkan"; }

// ---------- Dynamic libandroid AHardwareBuffer loader ----------
struct AhbApi {
    int  (*allocate)(const AHardwareBuffer_Desc*, AHardwareBuffer**) = nullptr;
    void (*release)(AHardwareBuffer*) = nullptr;
    int  (*sendHandle)(const AHardwareBuffer*, int) = nullptr;
    bool loaded = false;

    bool init() {
        if (loaded) return allocate && release && sendHandle;
        loaded = true;
        void* h = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        if (!h) return false;
        allocate   = reinterpret_cast<decltype(allocate)>(dlsym(h, "AHardwareBuffer_allocate"));
        release    = reinterpret_cast<decltype(release)>(dlsym(h, "AHardwareBuffer_release"));
        sendHandle = reinterpret_cast<decltype(sendHandle)>(dlsym(h, "AHardwareBuffer_sendHandleToUnixSocket"));
        return allocate && release && sendHandle;
    }
};
static AhbApi g_ahb;

// ---------- Telemetry Emitter (500ms -> FGMTK_STAT) ----------
static void recordTelemetryMulti(const char* apiName, uint32_t genCount, float stepMs, uint32_t w, uint32_t h,
                                 const char* why = "ok", uint32_t inW = 0, uint32_t inH = 0,
                                 const char* upTag = "off", const char* engOverride = nullptr) {
    static std::mutex s_mtx;
    static int64_t s_lastEmitNs = 0;
    static uint32_t s_base = 0;
    static uint32_t s_gen = 0;
    static double s_msSum = 0.0;
    static uint32_t s_msCnt = 0;
    static const char* s_lastWhy = "ok";

    std::lock_guard<std::mutex> lk(s_mtx);
    int64_t now = nowNs();
    if (s_lastEmitNs == 0) s_lastEmitNs = now;
    s_base++;
    if (genCount > 0u) {
        s_gen += genCount;
        if (stepMs > 0.0f) { s_msSum += stepMs; s_msCnt++; }
        s_lastWhy = "ok";
    } else if (why && *why) {
        s_lastWhy = why;
    }
    int64_t elapsed = now - s_lastEmitNs;
    if (elapsed >= 500'000'000LL) {
        double sec = static_cast<double>(elapsed) / 1e9;
        double baseFps = static_cast<double>(s_base) / sec;
        double genFps  = static_cast<double>(s_gen) / sec;
        double outFps  = baseFps + genFps;
        double mult = (g_cfg.preset == "40to120") ? 3.0 : 2.0;
        double targetFps = (g_cfg.targetInputNs > 0)
            ? ((mult * 1e9) / static_cast<double>(g_cfg.targetInputNs))
            : 120.0;
        double avgMs = (s_msCnt > 0) ? (s_msSum / s_msCnt) : 0.0;
        const char* eng = (engOverride && *engOverride) ? engOverride : ((g_cfg.backend == "gpu") ? "AMD-OF" : "NPU");
        uint32_t effInW = (inW > 0) ? inW : w;
        uint32_t effInH = (inH > 0) ? inH : h;
        const char* effUp = (upTag && *upTag) ? upTag : "off";
        __android_log_print(
            ANDROID_LOG_INFO, "FGMTK_STAT",
            "api=%s eng=%s ms=%.2f base=%.1f gen=%.1f out=%.1f target=%.0f res=%ux%u inres=%ux%u up=%s active=%d why=%s pkg=%s",
            apiName, eng, avgMs, baseFps, genFps, outFps, targetFps, w, h, effInW, effInH, effUp,
            s_gen > 0 ? 1 : 0, s_gen > 0 ? "ok" : s_lastWhy, g_pkg.c_str()
        );
        s_base = 0;
        s_gen = 0;
        s_msSum = 0.0;
        s_msCnt = 0;
        s_lastEmitNs = now;
    }
}

static void recordTelemetry(const char* apiName, bool didSynth, float stepMs, uint32_t w, uint32_t h,
                            const char* why = "ok", uint32_t inW = 0, uint32_t inH = 0, const char* upTag = "off") {
    recordTelemetryMulti(apiName, didSynth ? 1u : 0u, stepMs, w, h, why, inW, inH, upTag, nullptr);
}

// ---------- Zero-Copy AHardwareBuffer IPC Client to root fgmtkd (MDLA 5.0 NPU) ----------
class FgmtkNpuClient {
public:
    bool ensureConnected() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (cfd_ >= 0) return true;
        if (g_listenFd < 0 || failedConnect_) return false;

        pollfd pfd{g_listenFd, POLLIN, 0};
        int pr = poll(&pfd, 1, 3500);
        if (pr <= 0) {
            LOGW("Timed out waiting for fgmtkd daemon connection (pr=%d listenFd=%d)", pr, g_listenFd);
            g_lastFailReason = "no_daemon";
            failedConnect_ = true;
            return false;
        }
        cfd_ = accept(g_listenFd, nullptr, nullptr);
        if (cfd_ < 0) {
            LOGW("accept() from fgmtkd failed");
            g_lastFailReason = "no_daemon";
            failedConnect_ = true;
            return false;
        }
        LOGI("Connected to root fgmtkd MDLA 5.0 NPU daemon (cfd=%d)", cfd_);
        return true;
    }

    bool initSession(uint32_t w, uint32_t h, AHardwareBuffer* in0, AHardwareBuffer* in1, AHardwareBuffer* out0,
                     AHardwareBuffer* in2 = nullptr, AHardwareBuffer* out1 = nullptr) {
        if (!ensureConnected() || !g_ahb.init()) return false;
        std::lock_guard<std::mutex> lk(mtx_);
        if (cfd_ < 0) return false;

        FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_INIT, sizeof(FgInitReq)};
        FgInitReq req{w, h, w, h};
        FgInitResp resp{};
        if (!fgSendAll(cfd_, &hdr, sizeof(hdr)) || !fgSendAll(cfd_, &req, sizeof(req)) ||
            !fgRecvAll(cfd_, &resp, sizeof(resp)) || resp.status != 0) {
            LOGW("fgmtkd FG_OP_INIT failed (status=%d)", resp.status);
            g_lastFailReason = "ipc_init";
            closeConnLocked();
            return false;
        }
        LOGI("fgmtkd MDLA 5.0 NPU session ready %ux%u | compile=%.2f ms | hwFences=%u",
             w, h, resp.compileMs, resp.hwFences);

        if (!regBufLocked(FG_SLOT_INPUT,  0, w, h, in0) ||
            !regBufLocked(FG_SLOT_INPUT,  1, w, h, in1) ||
            (in2  && !regBufLocked(FG_SLOT_INPUT,  2, w, h, in2)) ||
            !regBufLocked(FG_SLOT_OUTPUT, 0, w, h, out0) ||
            (out1 && !regBufLocked(FG_SLOT_OUTPUT, 1, w, h, out1))) {
            LOGW("fgmtkd FG_OP_REG_BUF failed");
            g_lastFailReason = "ipc_reg";
            closeConnLocked();
            return false;
        }
        ready_ = true;
        return true;
    }

    bool step(uint32_t t0Slot, uint32_t t1Slot, float* outMs, uint32_t outSlot = 0u) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (cfd_ < 0 || !ready_) return false;
        uint32_t flags = 0u;
        if (g_cfg.backend != "gpu") flags |= FG_FLAG_USE_NPU_FLOW;
        bool inProcSgsr = (g_cfg.upscale == "sgsr1");
        if (g_cfg.splitWipe && !inProcSgsr) flags |= FG_FLAG_SPLIT_WIPE;

        FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_STEP, sizeof(FgStepReq)};
        FgStepReq req{t0Slot, t1Slot, outSlot, inProcSgsr ? 0.0f : g_cfg.sharpness, flags};
        FgStepResp resp{};
        if (!fgSendAll(cfd_, &hdr, sizeof(hdr)) || !fgSendAll(cfd_, &req, sizeof(req)) ||
            !fgRecvAll(cfd_, &resp, sizeof(resp))) {
            LOGW("fgmtkd FG_OP_STEP IPC error");
            g_lastFailReason = "ipc_step";
            closeConnLocked();
            return false;
        }
        if (outMs) *outMs = resp.frameMs;
        return resp.status == 0;
    }

    bool initNpuOnly(FgInitNpuResp& outInfo) {
        if (!ensureConnected() || !g_ahb.init()) return false;
        std::lock_guard<std::mutex> lk(mtx_);
        if (cfd_ < 0) return false;
        pureNpuReady_ = false;
        FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_INIT_NPU, 0u};
        FgInitNpuResp resp{};
        if (!fgSendAll(cfd_, &hdr, sizeof(hdr)) || !fgRecvAll(cfd_, &resp, sizeof(resp)) || resp.status != 0) {
            LOGW("fgmtkd FG_OP_INIT_NPU failed (status=%d)", resp.status);
            closeConnLocked();
            return false;
        }
        outInfo = resp;
        LOGI("fgmtkd Pure-NPU session ready (0%% GPU) low=%ux%u flow=%ux%u compile=%.2f ms",
             resp.lowW, resp.lowH, resp.flowW, resp.flowH, resp.compileMs);
        return true;
    }

    bool registerNpuSlot(uint32_t slotIdx, AHardwareBuffer* lowAhb, AHardwareBuffer* flowAhb) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (cfd_ < 0 || !lowAhb || !flowAhb) return false;
        FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_REG_NPU_SLOT, sizeof(FgRegNpuSlotReq)};
        FgRegNpuSlotReq req{slotIdx};
        int32_t status = -1;
        if (!fgSendAll(cfd_, &hdr, sizeof(hdr)) || !fgSendAll(cfd_, &req, sizeof(req)) ||
            g_ahb.sendHandle(lowAhb, cfd_) != 0 || g_ahb.sendHandle(flowAhb, cfd_) != 0 ||
            !fgRecvAll(cfd_, &status, sizeof(status)) || status != 0) {
            LOGW("fgmtkd FG_OP_REG_NPU_SLOT(%u) failed (status=%d)", slotIdx, status);
            closeConnLocked();
            return false;
        }
        return true;
    }

    void setPureNpuReady(bool v) {
        std::lock_guard<std::mutex> lk(mtx_);
        pureNpuReady_ = v;
    }

    bool runNpu(uint32_t slotIdx, float* outMs) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (cfd_ < 0 || !pureNpuReady_) return false;
        if (timedFd_ != cfd_) {
            timeval tv{0, 500000};
            setsockopt(cfd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            setsockopt(cfd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            timedFd_ = cfd_;
        }
        FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_RUN_NPU, sizeof(FgRunNpuReq)};
        FgRunNpuReq req{slotIdx};
        FgRunNpuResp resp{-1, 0.0f};
        if (!fgSendAll(cfd_, &hdr, sizeof(hdr)) || !fgSendAll(cfd_, &req, sizeof(req)) ||
            !fgRecvAll(cfd_, &resp, sizeof(resp))) {
            LOGW("fgmtkd FG_OP_RUN_NPU IPC error");
            g_lastFailReason = "ipc_npu";
            closeConnLocked();
            return false;
        }
        if (outMs) *outMs = resp.npuMs;
        return resp.status == 0;
    }

    bool initFsr4(FgInitFsr4Resp& outInfo) {
        if (!ensureConnected() || !g_ahb.init()) return false;
        std::lock_guard<std::mutex> lk(mtx_);
        if (cfd_ < 0) return false;
        fsr4Ready_ = false;
        FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_INIT_FSR4, 0u};
        FgInitFsr4Resp resp{};
        if (!fgSendAll(cfd_, &hdr, sizeof(hdr)) || !fgRecvAll(cfd_, &resp, sizeof(resp)) || resp.status != 0) {
            LOGW("fgmtkd FG_OP_INIT_FSR4 failed (status=%d)", resp.status);
            return false;
        }
        outInfo = resp;
        LOGI("fgmtkd FSR 4.1.2 Lite S8 MDLA ready | %ux%ux16 | compile=%.2f ms",
             resp.inW, resp.inH, resp.compileMs);
        return true;
    }

    bool registerFsr4Slot(uint32_t slotIdx, AHardwareBuffer* scratchAhb, uint32_t inOff, uint32_t outOff) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (cfd_ < 0 || !scratchAhb) return false;
        FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_REG_FSR4_SLOT, sizeof(FgRegFsr4SlotReq)};
        FgRegFsr4SlotReq req{slotIdx, inOff, outOff};
        int32_t status = -1;
        if (!fgSendAll(cfd_, &hdr, sizeof(hdr)) || !fgSendAll(cfd_, &req, sizeof(req)) ||
            g_ahb.sendHandle(scratchAhb, cfd_) != 0 ||
            !fgRecvAll(cfd_, &status, sizeof(status)) || status != 0) {
            LOGW("fgmtkd FG_OP_REG_FSR4_SLOT(%u) failed (status=%d)", slotIdx, status);
            return false;
        }
        return true;
    }

    void setFsr4Ready(bool v) {
        std::lock_guard<std::mutex> lk(mtx_);
        fsr4Ready_ = v;
    }

    bool runFsr4(uint32_t slotIdx, float* outMs) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (cfd_ < 0 || !fsr4Ready_) return false;
        if (timedFd_ != cfd_) {
            timeval tv{0, 500000};
            setsockopt(cfd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            setsockopt(cfd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            timedFd_ = cfd_;
        }
        FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_RUN_FSR4, sizeof(FgRunNpuReq)};
        FgRunNpuReq req{slotIdx};
        FgRunNpuResp resp{-1, 0.0f};
        if (!fgSendAll(cfd_, &hdr, sizeof(hdr)) || !fgSendAll(cfd_, &req, sizeof(req)) ||
            !fgRecvAll(cfd_, &resp, sizeof(resp))) {
            LOGW("fgmtkd FG_OP_RUN_FSR4 IPC error");
            fsr4Ready_ = false;
            return false;
        }
        if (outMs) *outMs = resp.npuMs;
        return resp.status == 0;
    }

    bool isReady() const { return ready_; }
    bool isPureNpuReady() const { return pureNpuReady_; }
    bool isFsr4Ready() const { return fsr4Ready_; }

private:
    bool regBufLocked(uint32_t kind, uint32_t slot, uint32_t w, uint32_t h, AHardwareBuffer* ahb) {
        FgIpcHdr hdr{FGMTK_IPC_MAGIC, FG_OP_REG_BUF, sizeof(FgRegBufReq)};
        FgRegBufReq req{kind, slot, w, h};
        int32_t status = -1;
        if (!fgSendAll(cfd_, &hdr, sizeof(hdr)) || !fgSendAll(cfd_, &req, sizeof(req))) return false;
        if (g_ahb.sendHandle(ahb, cfd_) != 0) return false;
        if (!fgRecvAll(cfd_, &status, sizeof(status))) return false;
        return status == 0;
    }

    void closeConnLocked() {
        if (cfd_ >= 0) { close(cfd_); cfd_ = -1; }
        timedFd_ = -1;
        ready_ = false;
        pureNpuReady_ = false;
        fsr4Ready_ = false;
    }

    std::mutex mtx_;
    int cfd_ = -1;
    int timedFd_ = -1;
    bool ready_ = false;
    bool pureNpuReady_ = false;
    bool fsr4Ready_ = false;
    bool failedConnect_ = false;
};

static FgmtkNpuClient g_npu;

// =========================================================================
// DIRECT VULKAN SWAPCHAIN HOOK (Async Worker Thread -> Zero Render Stall)
// =========================================================================
static std::mutex g_vkMtx;
static VkInstance g_vkInstance = VK_NULL_HANDLE;

static PFN_vkGetInstanceProcAddr g_real_gipa = nullptr;
static PFN_vkGetDeviceProcAddr   g_real_gdpa = nullptr;
static PFN_vkCreateInstance      g_real_createInstance = nullptr;
static PFN_vkCreateDevice        g_real_createDevice = nullptr;
static PFN_vkDestroyDevice       g_real_destroyDevice = nullptr;
static PFN_vkGetDeviceQueue      g_real_getDeviceQueue = nullptr;
static PFN_vkGetDeviceQueue2     g_real_getDeviceQueue2 = nullptr;
static PFN_vkQueueSubmit         g_real_queueSubmit = nullptr;
#ifdef VK_VERSION_1_3
static PFN_vkQueueSubmit2        g_real_queueSubmit2 = nullptr;
#endif
static PFN_vkQueueWaitIdle       g_real_queueWaitIdle = nullptr;
static PFN_vkCreateSwapchainKHR  g_real_createSwapchain = nullptr;
static PFN_vkDestroySwapchainKHR g_real_destroySwapchain = nullptr;
static PFN_vkQueuePresentKHR     g_real_queuePresent = nullptr;

struct VkAhbImage {
    AHardwareBuffer* ahb = nullptr;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct VkDevState {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physDev = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memProps{};
    uint32_t defaultQueueFamily = 0;
    bool canImportAhb = false;
    bool hasForeignQueue = false;
    bool hasDisplayTiming = false;

    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    PFN_vkDestroyDevice destroyDevice = nullptr;
    PFN_vkGetDeviceQueue getDeviceQueue = nullptr;
    PFN_vkGetDeviceQueue2 getDeviceQueue2 = nullptr;
    PFN_vkCreateSwapchainKHR createSwapchain = nullptr;
    PFN_vkDestroySwapchainKHR destroySwapchain = nullptr;
    PFN_vkGetSwapchainImagesKHR getSwapchainImages = nullptr;
    PFN_vkAcquireNextImageKHR acquireNextImage = nullptr;
    PFN_vkQueuePresentKHR queuePresent = nullptr;
    PFN_vkQueueSubmit queueSubmit = nullptr;
#ifdef VK_VERSION_1_3
    PFN_vkQueueSubmit2 queueSubmit2 = nullptr;
#endif
    PFN_vkQueueWaitIdle queueWaitIdle = nullptr;
    PFN_vkDeviceWaitIdle deviceWaitIdle = nullptr;
    PFN_vkCreateCommandPool createCommandPool = nullptr;
    PFN_vkDestroyCommandPool destroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers allocateCommandBuffers = nullptr;
    PFN_vkResetCommandBuffer resetCommandBuffer = nullptr;
    PFN_vkBeginCommandBuffer beginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer endCommandBuffer = nullptr;
    PFN_vkCmdPipelineBarrier cmdPipelineBarrier = nullptr;
    PFN_vkCmdCopyImage cmdCopyImage = nullptr;
    PFN_vkCmdBlitImage cmdBlitImage = nullptr;
    PFN_vkCreateFence createFence = nullptr;
    PFN_vkDestroyFence destroyFence = nullptr;
    PFN_vkWaitForFences waitForFences = nullptr;
    PFN_vkResetFences resetFences = nullptr;
    PFN_vkCreateSemaphore createSemaphore = nullptr;
    PFN_vkDestroySemaphore destroySemaphore = nullptr;
    PFN_vkCreateImage createImage = nullptr;
    PFN_vkDestroyImage destroyImage = nullptr;
    PFN_vkAllocateMemory allocateMemory = nullptr;
    PFN_vkFreeMemory freeMemory = nullptr;
    PFN_vkBindImageMemory bindImageMemory = nullptr;
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID getAhbProps = nullptr;
    PFN_vkGetRefreshCycleDurationGOOGLE getRefreshCycleDuration = nullptr;
    PFN_vkGetImageMemoryRequirements getImageMemoryRequirements = nullptr;
    PFN_vkCreateImageView createImageView = nullptr;
    PFN_vkDestroyImageView destroyImageView = nullptr;
    PFN_vkCreateSampler createSampler = nullptr;
    PFN_vkDestroySampler destroySampler = nullptr;
    PFN_vkCreateShaderModule createShaderModule = nullptr;
    PFN_vkDestroyShaderModule destroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout createDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout createPipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout destroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines createComputePipelines = nullptr;
    PFN_vkDestroyPipeline destroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool createDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool destroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets allocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets updateDescriptorSets = nullptr;
    PFN_vkCmdBindPipeline cmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets cmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants cmdPushConstants = nullptr;
    PFN_vkCmdDispatch cmdDispatch = nullptr;
    PFN_vkCreateBuffer createBuffer = nullptr;
    PFN_vkDestroyBuffer destroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements getBufferMemoryRequirements = nullptr;
    PFN_vkBindBufferMemory bindBufferMemory = nullptr;
    PFN_vkCreateRenderPass createRenderPass = nullptr;
    PFN_vkDestroyRenderPass destroyRenderPass = nullptr;
    PFN_vkCreateFramebuffer createFramebuffer = nullptr;
    PFN_vkDestroyFramebuffer destroyFramebuffer = nullptr;
    PFN_vkCreateGraphicsPipelines createGraphicsPipelines = nullptr;
    PFN_vkCmdBeginRenderPass cmdBeginRenderPass = nullptr;
    PFN_vkCmdEndRenderPass cmdEndRenderPass = nullptr;
    PFN_vkCmdSetViewport cmdSetViewport = nullptr;
    PFN_vkCmdSetScissor cmdSetScissor = nullptr;
    PFN_vkCmdDraw cmdDraw = nullptr;
    PFN_vkMapMemory mapMemory = nullptr;
    PFN_vkUnmapMemory unmapMemory = nullptr;
    PFN_vkCmdClearColorImage cmdClearColorImage = nullptr;

    std::unordered_map<VkQueue, uint32_t> queueFamilies;
    std::unordered_map<VkQueue, std::unique_ptr<std::mutex>> queueMtxs;

    std::mutex* getQueueMtxLocked(VkQueue q) {
        auto& ptr = queueMtxs[q];
        if (!ptr) ptr = std::make_unique<std::mutex>();
        return ptr.get();
    }

    uint32_t findMemType(uint32_t typeBits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((typeBits & (1u << i)) && ((memProps.memoryTypes[i].propertyFlags & req) == req)) {
                return i;
            }
        }
        return UINT32_MAX;
    }
};

using PfnAnwAcquire = void (*)(ANativeWindow*);
using PfnAnwRelease = void (*)(ANativeWindow*);
using PfnAnwSetFrameRate = int32_t (*)(ANativeWindow*, float, int8_t);
using PfnAnwSetFrameRateStrat = int32_t (*)(ANativeWindow*, float, int8_t, int8_t);

static PFN_vkCreateAndroidSurfaceKHR g_real_createAndroidSurface = nullptr;
static PFN_vkDestroySurfaceKHR g_real_destroySurface = nullptr;
static PfnAnwSetFrameRate g_real_anwSetFrameRate = nullptr;
static PfnAnwSetFrameRateStrat g_real_anwSetFrameRateStrat = nullptr;

static PfnAnwAcquire g_sys_anwAcquire = nullptr;
static PfnAnwRelease g_sys_anwRelease = nullptr;
static PfnAnwSetFrameRate g_sys_anwSetFrameRate = nullptr;
static PfnAnwSetFrameRateStrat g_sys_anwSetFrameRateStrat = nullptr;

static std::mutex g_surfWinMtx;
static std::vector<std::pair<VkSurfaceKHR, ANativeWindow*>> g_surfaceWins;

static void resolveAnwFns() {
    static std::once_flag once;
    std::call_once(once, []() {
        void* lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return;
        g_sys_anwAcquire = reinterpret_cast<PfnAnwAcquire>(dlsym(lib, "ANativeWindow_acquire"));
        g_sys_anwRelease = reinterpret_cast<PfnAnwRelease>(dlsym(lib, "ANativeWindow_release"));
        g_sys_anwSetFrameRate = reinterpret_cast<PfnAnwSetFrameRate>(dlsym(lib, "ANativeWindow_setFrameRate"));
        g_sys_anwSetFrameRateStrat = reinterpret_cast<PfnAnwSetFrameRateStrat>(
            dlsym(lib, "ANativeWindow_setFrameRateWithChangeStrategy"));
    });
}

static void registerSurfaceWindow(VkSurfaceKHR surface, ANativeWindow* win) {
    if (surface == VK_NULL_HANDLE || !win) return;
    resolveAnwFns();
    std::lock_guard<std::mutex> lk(g_surfWinMtx);
    for (auto& kv : g_surfaceWins) {
        if (kv.first == surface) {
            if (kv.second != win) {
                if (g_sys_anwAcquire) g_sys_anwAcquire(win);
                if (kv.second && g_sys_anwRelease) g_sys_anwRelease(kv.second);
                kv.second = win;
            }
            return;
        }
    }
    if (g_sys_anwAcquire) g_sys_anwAcquire(win);
    g_surfaceWins.emplace_back(surface, win);
}

static void unregisterSurfaceWindow(VkSurfaceKHR surface) {
    if (surface == VK_NULL_HANDLE) return;
    resolveAnwFns();
    ANativeWindow* oldWin = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_surfWinMtx);
        for (auto it = g_surfaceWins.begin(); it != g_surfaceWins.end(); ++it) {
            if (it->first == surface) {
                oldWin = it->second;
                g_surfaceWins.erase(it);
                break;
            }
        }
    }
    if (oldWin && g_sys_anwRelease) g_sys_anwRelease(oldWin);
}

static void boostSurfaceFrameRate(VkSurfaceKHR surface, int64_t refreshNs) {
    if (surface == VK_NULL_HANDLE) return;
    resolveAnwFns();
    if (!g_sys_anwSetFrameRate && !g_sys_anwSetFrameRateStrat) return;
    ANativeWindow* win = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_surfWinMtx);
        for (const auto& kv : g_surfaceWins) {
            if (kv.first == surface) {
                win = kv.second;
                if (win && g_sys_anwAcquire) g_sys_anwAcquire(win);
                break;
            }
        }
    }
    if (!win) return;
    int64_t ref = (refreshNs >= 4'000'000LL && refreshNs <= 35'000'000LL) ? refreshNs : 8'333'333LL;
    float targetHz = static_cast<float>((1'000'000'000LL + ref / 2LL) / ref);
    if (targetHz < 60.0f) targetHz = 60.0f;
    if (targetHz > 144.0f) targetHz = 144.0f;
    if (g_sys_anwSetFrameRateStrat) {
        g_sys_anwSetFrameRateStrat(win, targetHz, 0 /*DEFAULT*/, 0 /*ONLY_IF_SEAMLESS*/);
    } else {
        g_sys_anwSetFrameRate(win, targetHz, 0 /*DEFAULT*/);
    }
    if (g_sys_anwRelease) g_sys_anwRelease(win);
}

static int32_t hook_ANativeWindow_setFrameRate(ANativeWindow* window, float frameRate, int8_t compatibility) {
    resolveAnwFns();
    if (frameRate > 0.0f && frameRate <= 65.0f) {
        frameRate = std::min(frameRate * 2.0f, 120.0f);
        compatibility = 0;
    }
    auto fn = g_real_anwSetFrameRate ? g_real_anwSetFrameRate : g_sys_anwSetFrameRate;
    return fn ? fn(window, frameRate, compatibility) : 0;
}

static int32_t hook_ANativeWindow_setFrameRateWithChangeStrategy(
    ANativeWindow* window, float frameRate, int8_t compatibility, int8_t strategy) {
    resolveAnwFns();
    if (frameRate > 0.0f && frameRate <= 65.0f) {
        frameRate = std::min(frameRate * 2.0f, 120.0f);
        compatibility = 0;
    }
    auto fn = g_real_anwSetFrameRateStrat ? g_real_anwSetFrameRateStrat : g_sys_anwSetFrameRateStrat;
    return fn ? fn(window, frameRate, compatibility, strategy) : 0;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateAndroidSurfaceKHR(
    VkInstance instance, const VkAndroidSurfaceCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSurfaceKHR* pSurface) {
    if (!g_real_createAndroidSurface && g_real_gipa) {
        g_real_createAndroidSurface = reinterpret_cast<PFN_vkCreateAndroidSurfaceKHR>(
            g_real_gipa(instance, "vkCreateAndroidSurfaceKHR"));
    }
    if (!g_real_createAndroidSurface) return VK_ERROR_EXTENSION_NOT_PRESENT;
    VkResult res = g_real_createAndroidSurface(instance, pCreateInfo, pAllocator, pSurface);
    if (res == VK_SUCCESS && pCreateInfo && pCreateInfo->window && pSurface && *pSurface) {
        registerSurfaceWindow(*pSurface, pCreateInfo->window);
        boostSurfaceFrameRate(*pSurface, 8'333'333LL);
        LOGI("Captured AndroidSurface 0x%llx -> ANativeWindow %p",
             static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(*pSurface)), pCreateInfo->window);
    }
    return res;
}

static VKAPI_ATTR void VKAPI_CALL hook_vkDestroySurfaceKHR(
    VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks* pAllocator) {
    unregisterSurfaceWindow(surface);
    if (!g_real_destroySurface && g_real_gipa) {
        g_real_destroySurface = reinterpret_cast<PFN_vkDestroySurfaceKHR>(
            g_real_gipa(instance, "vkDestroySurfaceKHR"));
    }
    if (g_real_destroySurface) g_real_destroySurface(instance, surface, pAllocator);
}

struct VkSwapJob {
    VkQueue queue = VK_NULL_HANDLE;
    std::mutex* queueMtx = nullptr;
    PFN_vkQueuePresentKHR realPresent = nullptr;
    uint32_t qFam = 0;
    uint32_t realIdx = 0;
    uint32_t cSlot = 0;
    uint32_t pSlot = 0;
    bool hasSynthSlot = false;
    uint32_t synthIdx = UINT32_MAX;
    int64_t halfDtNs = 8'333'333LL;
    const char* bypassWhy = "ok";
    bool didDownscale = false;
    uint32_t synthCnt = 0;
    uint32_t synthIdx2 = UINT32_MAX;
    int64_t effDtNs = 16'666'667LL;
};

struct VkSwapState {
    VkDevState* dev = nullptr;
    VkSwapchainKHR handle = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkExtent2D extent{0, 0};
    VkExtent2D inExtent{0, 0};
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
    std::vector<VkImage> images;
    bool canTransfer = false;
    bool canColorAttach = false;
    bool useCopy = false;

    static constexpr uint32_t kSlots = 3u;

    bool pipeTried = false;
    bool pipeReady = false;
    // Separate command pools: cmdPoolIn exclusively on game thread, cmdPoolOut exclusively on worker thread
    VkCommandPool cmdPoolIn = VK_NULL_HANDLE;
    VkCommandPool cmdPoolOut = VK_NULL_HANDLE;
    VkCommandBuffer cmdCopyIn[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkCommandBuffer cmdCopyOut[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence fenceIn[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::atomic<bool> fenceInSubmitted[kSlots]{{false}, {false}, {false}};
    VkFence fenceOut[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool fenceOutSubmitted[kSlots]{false, false, false};
    std::mutex slotFenceMtx[kSlots];
    VkSemaphore semSynthAcq[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkSemaphore semSynthAcq2[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkSemaphore semSynthDone[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkSemaphore semSynthDone2[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool npuUse3x = false;

    VkAhbImage inImg[kSlots]{};
    VkAhbImage outImg{};

    // Pure-NPU + Direct-to-Swapchain FP16 Warp pipeline (0% GPU in fgmtkd)
    struct VkAhbBuf {
        AHardwareBuffer* ahb = nullptr;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        size_t bytes = 0;
    };
    struct VkLocalImg {
        VkImage img = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };
    bool directNpuReady = false;
    bool directOutSrgb = false;
    uint32_t npuLowW = 0, npuLowH = 0, npuFlowW = 0, npuFlowH = 0;
    VkAhbBuf npuLow[kSlots]{};
    VkAhbBuf npuFlow[kSlots]{};
    VkLocalImg flowMv[kSlots]{};
    VkLocalImg flowMask[kSlots]{};
    VkSampler directSampler = VK_NULL_HANDLE;
    VkRenderPass directRp = VK_NULL_HANDLE;
    std::vector<VkImageView> swapViews;
    std::vector<VkFramebuffer> swapFbs;
    VkDescriptorSetLayout dsDsl = VK_NULL_HANDLE, fuDsl = VK_NULL_HANDLE, wpDsl = VK_NULL_HANDLE;
    VkPipelineLayout dsPl = VK_NULL_HANDLE, fuPl = VK_NULL_HANDLE, wpPl = VK_NULL_HANDLE;
    VkPipeline dsPipe = VK_NULL_HANDLE, fuPipe = VK_NULL_HANDLE, wpPipe = VK_NULL_HANDLE;
    VkDescriptorPool directDescPool = VK_NULL_HANDLE;
    VkDescriptorSet dsSet[kSlots]{};
    VkDescriptorSet fuSet[kSlots]{};
    VkDescriptorSet wpSet[kSlots]{};

    // In-process Qualcomm SGSR v1 compute pipeline
    bool fsr4Ready = false;
    fgmtk_fsr4::FgFsr4Vulkan fsr4Vk;
    VkCommandBuffer cmdFsr4Pre[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence fenceFsr4Pre[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool fsr4NeedReset = true;
    int lastFsr4OutSlot = -1;
    bool lastFsr4WasReal = false;

    bool sgsrReady = false;
    VkImage sgsrOutImg = VK_NULL_HANDLE;
    VkDeviceMemory sgsrOutMem = VK_NULL_HANDLE;
    VkImageView sgsrOutView = VK_NULL_HANDLE;
    VkImageView inView[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImageView outView = VK_NULL_HANDLE;
    VkSampler sgsrSampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout sgsrDsl = VK_NULL_HANDLE;
    VkPipelineLayout sgsrPipeLayout = VK_NULL_HANDLE;
    VkPipeline sgsrPipe = VK_NULL_HANDLE;
    VkDescriptorPool sgsrDescPool = VK_NULL_HANDLE;
    VkDescriptorSet sgsrDsIn[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet sgsrDsOut = VK_NULL_HANDLE;
    VkCommandBuffer cmdRealOut[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence fenceReal[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool fenceRealSubmitted[kSlots]{false, false, false};
    VkSemaphore semRealDone[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};

    uint32_t currSlot = 0;
    uint32_t prevSlot = 0;
    int lastOutSlot = -1;
    bool hasPrev = false;
    int64_t lastCapNs = 0;
    int64_t lastFrameNs = 0;
    int64_t smoothedDtNs = 16'666'667LL;
    int64_t lastAcqWarnNs = 0;
    int64_t refreshNs = 8'333'333LL;
    int64_t lastRefreshQueryNs = 0;
    int64_t paceAnchorNs = 0;
    uint32_t nextPresentId = 1;

    std::mutex workerMtx;
    std::condition_variable workerCv;
    std::thread workerThread;
    bool workerStop = false;
    bool workerBusy = false;
    std::deque<VkSwapJob> jobQueue;

    // In-process 7-level AMD FidelityFX Optical Flow v1.1.4 + Adaptive 2x/3x Pacer (0% fgmtkd IPC)
    struct AmdPaceBatch {
        VkQueue queue = VK_NULL_HANDLE;
        std::mutex* queueMtx = nullptr;
        PFN_vkQueuePresentKHR realPresent = nullptr;
        VkFence fence = VK_NULL_HANDLE;
        uint32_t count = 0;
        uint32_t imgIdx[2]{0, 0};
        VkSemaphore waitSem[2]{VK_NULL_HANDLE, VK_NULL_HANDLE};
        int64_t stepNs = 0;
    };
    bool amdReady = false;
    bool amdUse3x = false;
    fgmtk_fsr3::DevFns amdFns{};
    fgmtk_fsr3::Fsr3GpuPipeline amdPipe;
    std::mutex amdPaceMtx;
    std::condition_variable amdPaceCv;
    std::deque<AmdPaceBatch> amdPaceQ;
    bool amdPaceStop = false;
    bool amdPaceBusy = false;
    bool slotInFlight[kSlots]{};
    std::thread amdPaceThread;
};

static std::unordered_map<VkDevice, std::unique_ptr<VkDevState>> g_vkDevs;
static std::unordered_map<VkQueue, VkDevState*> g_vkQueueToDev;
static std::unordered_map<VkSwapchainKHR, std::unique_ptr<VkSwapState>> g_vkSwaps;

static void recordBarrier(VkDevState* d, VkCommandBuffer cmd, VkImage img,
                          VkImageLayout oldL, VkImageLayout newL,
                          VkAccessFlags srcA, VkAccessFlags dstA,
                          VkPipelineStageFlags srcS, VkPipelineStageFlags dstS,
                          uint32_t srcQ = VK_QUEUE_FAMILY_IGNORED,
                          uint32_t dstQ = VK_QUEUE_FAMILY_IGNORED) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout = oldL;
    b.newLayout = newL;
    b.srcAccessMask = srcA;
    b.dstAccessMask = dstA;
    b.srcQueueFamilyIndex = srcQ;
    b.dstQueueFamilyIndex = dstQ;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    d->cmdPipelineBarrier(cmd, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &b);
}

static void recordTransferExt(VkDevState* d, VkSwapState* sw, VkCommandBuffer cmd,
                              VkImage srcImg, VkImage dstImg, VkExtent2D ext) {
    if (sw->useCopy && d->cmdCopyImage) {
        VkImageCopy cp{};
        cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.extent = {ext.width, ext.height, 1};
        d->cmdCopyImage(cmd, srcImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        dstImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
    } else {
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {static_cast<int32_t>(ext.width), static_cast<int32_t>(ext.height), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {static_cast<int32_t>(ext.width), static_cast<int32_t>(ext.height), 1};
        d->cmdBlitImage(cmd, srcImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        dstImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
    }
}

static void recordTransfer(VkDevState* d, VkSwapState* sw, VkCommandBuffer cmd,
                           VkImage srcImg, VkImage dstImg) {
    recordTransferExt(d, sw, cmd, srcImg, dstImg, sw->extent);
}

struct SgsrPushConstants {
    uint32_t inW;
    uint32_t inH;
    uint32_t outW;
    uint32_t outH;
    float edgeSharpness;
    float edgeThreshold;
    uint32_t flags;
    uint32_t pad;
};

struct VkDownscalePC { uint32_t fullW, fullH, lowW, lowH; };
struct VkUnpackPC    { uint32_t flowW, flowH; };
struct VkWarpPC      { uint32_t inW, inH, outW, outH, flowW, flowH; float sharpness; uint32_t flags; float interpT; };

static void recordBufBarrier(VkDevState* d, VkCommandBuffer cmd, VkBuffer buf,
                             VkAccessFlags srcA, VkAccessFlags dstA,
                             VkPipelineStageFlags srcS, VkPipelineStageFlags dstS,
                             uint32_t srcQ = VK_QUEUE_FAMILY_IGNORED,
                             uint32_t dstQ = VK_QUEUE_FAMILY_IGNORED) {
    VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    b.srcAccessMask = srcA;
    b.dstAccessMask = dstA;
    b.srcQueueFamilyIndex = srcQ;
    b.dstQueueFamilyIndex = dstQ;
    b.buffer = buf;
    b.offset = 0;
    b.size = VK_WHOLE_SIZE;
    d->cmdPipelineBarrier(cmd, srcS, dstS, 0, 0, nullptr, 1, &b, 0, nullptr);
}

static void recordSgsrToSwap(VkDevState* d, VkSwapState* sw, VkCommandBuffer cmd,
                             VkImage srcImg, VkImageLayout srcOldL, VkDescriptorSet ds,
                             VkImage dstSwapImg, VkImageLayout dstOldL,
                             uint32_t fSrcQ, uint32_t fDstQ) {
    recordBarrier(d, cmd, srcImg,
                  srcOldL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  fSrcQ, fDstQ);
    recordBarrier(d, cmd, sw->sgsrOutImg,
                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                  0, VK_ACCESS_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    SgsrPushConstants pc{};
    pc.inW = sw->inExtent.width;
    pc.inH = sw->inExtent.height;
    pc.outW = sw->extent.width;
    pc.outH = sw->extent.height;
    pc.edgeSharpness = (g_cfg.sharpness <= 0.005f) ? 0.0f : (0.5f + g_cfg.sharpness * 2.0f);
    pc.edgeThreshold = 8.0f / 255.0f;
    pc.flags = g_cfg.splitWipe ? 1u : 0u;
    pc.pad = 0u;

    d->cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sw->sgsrPipe);
    d->cmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sw->sgsrPipeLayout, 0, 1, &ds, 0, nullptr);
    d->cmdPushConstants(cmd, sw->sgsrPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    d->cmdDispatch(cmd, (sw->extent.width + 15u) / 16u, (sw->extent.height + 15u) / 16u, 1u);

    recordBarrier(d, cmd, sw->sgsrOutImg,
                  VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    recordBarrier(d, cmd, dstSwapImg,
                  dstOldL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

    recordTransferExt(d, sw, cmd, sw->sgsrOutImg, dstSwapImg, sw->extent);

    recordBarrier(d, cmd, dstSwapImg,
                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                  VK_ACCESS_TRANSFER_WRITE_BIT, 0,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    recordBarrier(d, cmd, srcImg,
                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, srcOldL,
                  VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                  fDstQ, fSrcQ);
}

static void amdPaceLoop(VkSwapState* sw);
static void flushAmdPacer(VkSwapState* sw);

static void vkSwapWorkerLoop(VkSwapState* sw) {
    setpriority(PRIO_PROCESS, 0, -10);
    VkDevState* d = sw->dev;
    VkCommandBufferBeginInfo bi{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr
    };

    auto waitOutFence = [&](uint32_t slot) {
        std::lock_guard<std::mutex> flk(sw->slotFenceMtx[slot]);
        if (sw->fenceOutSubmitted[slot]) {
            d->waitForFences(d->device, 1, &sw->fenceOut[slot], VK_TRUE, 2'000'000'000ULL);
            sw->fenceOutSubmitted[slot] = false;
        }
    };

    while (true) {
        VkSwapJob cur{};
        {
            std::unique_lock<std::mutex> lk(sw->workerMtx);
            sw->workerCv.wait(lk, [&]() { return !sw->jobQueue.empty() || sw->workerStop; });
            if (sw->workerStop) break;
            cur = sw->jobQueue.front();
            sw->jobQueue.pop_front();
            sw->workerBusy = true;
        }

        // Wait for GPU frame render + copy to inImg[cur.cSlot] (overlapped with game's next frame!)
        d->waitForFences(d->device, 1, &sw->fenceIn[cur.cSlot], VK_TRUE, 2'000'000'000ULL);
        sw->fenceInSubmitted[cur.cSlot].store(false, std::memory_order_release);

        bool didSynth = false;
        float stepMs = 0.0f;
        const char* why = cur.bypassWhy;
        int64_t desiredRealNs = 0;

        {
            int64_t tChk = monoNowNs();
            if (tChk - sw->lastRefreshQueryNs > 2'000'000'000LL) {
                sw->lastRefreshQueryNs = tChk;
                if (d->hasDisplayTiming && d->getRefreshCycleDuration) {
                    VkRefreshCycleDurationGOOGLE rcd{};
                    if (d->getRefreshCycleDuration(d->device, sw->handle, &rcd) == VK_SUCCESS &&
                        rcd.refreshDuration >= 4'000'000ULL && rcd.refreshDuration <= 35'000'000ULL) {
                        sw->refreshNs = static_cast<int64_t>(rcd.refreshDuration);
                    }
                }
                boostSurfaceFrameRate(sw->surface, sw->refreshNs);
            }
        }

        // Only attach explicit VK_GOOGLE_display_timing timestamps when target spacing exceeds 1 VSync
        // (e.g. 30->60 or 45->90 on 120Hz); at 60->120 on 120Hz let plain FIFO scan out 1:1 with zero drops.
        bool useTiming = d->hasDisplayTiming &&
                         (sw->presentMode == VK_PRESENT_MODE_FIFO_KHR) &&
                         (cur.halfDtNs > (sw->refreshNs * 115LL) / 100LL);

        if (sw->directNpuReady) {
            // Pure-NPU Direct-to-Swapchain FP16 2x/3x Path (0% GPU in fgmtkd, non-blocking pacer)
            uint32_t sCnt = cur.synthCnt;
            bool stepOk = false;
            if (sCnt > 0u && cur.didDownscale && g_npu.isPureNpuReady()) {
                stepOk = g_npu.runNpu(cur.cSlot, &stepMs);
                if (!stepOk) why = "step_fail";
            }

            // Ensure previous frame's delayed presents have finished before resetting fOut or presenting Synth(N)
            flushAmdPacer(sw);

            VkCommandBuffer cmdOut = sw->cmdCopyOut[cur.cSlot];
            VkFence fOut = sw->fenceOut[cur.cSlot];
            uint32_t outGen = 0u;
            bool needRealRender = (g_cfg.upscale == "sgsr1" || sw->fsr4Ready || g_cfg.splitWipe) && (cur.realIdx < sw->swapFbs.size());
            bool fsr4Ok = false;
            if (sw->fsr4Ready && cur.realIdx < sw->images.size()) {
                if (sw->lastFsr4OutSlot >= 0) {
                    uint32_t ls = static_cast<uint32_t>(sw->lastFsr4OutSlot);
                    if (sw->lastFsr4WasReal) {
                        if (sw->fenceRealSubmitted[ls]) {
                            d->waitForFences(d->device, 1, &sw->fenceReal[ls], VK_TRUE, 2'000'000'000ULL);
                            sw->fenceRealSubmitted[ls] = false;
                        }
                    } else {
                        waitOutFence(ls);
                    }
                }
                VkCommandBuffer cmdPre = sw->cmdFsr4Pre[cur.cSlot];
                VkFence fPre = sw->fenceFsr4Pre[cur.cSlot];
                d->resetFences(d->device, 1, &fPre);
                d->resetCommandBuffer(cmdPre, 0);
                d->beginCommandBuffer(cmdPre, &bi);
                sw->fsr4Vk.recordPrepass(cmdPre, cur.cSlot, cur.qFam,
                                         sw->inView[cur.cSlot], VK_NULL_HANDLE,
                                         sw->inExtent.width, sw->inExtent.height,
                                         0.0f, 0.0f, sw->fsr4NeedReset);
                sw->fsr4NeedReset = false;
                d->endCommandBuffer(cmdPre);

                VkSubmitInfo subPre{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                subPre.commandBufferCount = 1u;
                subPre.pCommandBuffers = &cmdPre;
                VkResult rPre = VK_ERROR_DEVICE_LOST;
                {
                    std::lock_guard<std::mutex> qlk(*cur.queueMtx);
                    rPre = d->queueSubmit(cur.queue, 1, &subPre, fPre);
                }
                if (rPre == VK_SUCCESS &&
                    d->waitForFences(d->device, 1, &fPre, VK_TRUE, 500'000'000ULL) == VK_SUCCESS) {
                    float fsr4Ms = 0.0f;
                    if (g_npu.runFsr4(cur.cSlot, &fsr4Ms)) {
                        fsr4Ok = true;
                        if (sCnt == 0u) stepMs = fsr4Ms;
                    }
                }
            }

            if (sCnt > 0u && cur.synthIdx < sw->swapFbs.size()) {
                waitOutFence(cur.cSlot);
                d->resetFences(d->device, 1, &fOut);
                d->resetCommandBuffer(cmdOut, 0);
                d->beginCommandBuffer(cmdOut, &bi);

                if (stepOk) {
                    // Mali L2 invalidate via FOREIGN_EXT acquire before flow_unpack reads MDLA 5.0 output
                    uint32_t fSrcQ = d->hasForeignQueue ? VK_QUEUE_FAMILY_FOREIGN_EXT : VK_QUEUE_FAMILY_IGNORED;
                    uint32_t fDstQ = d->hasForeignQueue ? cur.qFam : VK_QUEUE_FAMILY_IGNORED;
                    recordBufBarrier(d, cmdOut, sw->npuFlow[cur.cSlot].buf,
                                     d->hasForeignQueue ? 0 : (VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT),
                                     VK_ACCESS_SHADER_READ_BIT,
                                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fSrcQ, fDstQ);
                    recordBarrier(d, cmdOut, sw->flowMv[cur.cSlot].img,
                                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                  0, VK_ACCESS_SHADER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    recordBarrier(d, cmdOut, sw->flowMask[cur.cSlot].img,
                                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                  0, VK_ACCESS_SHADER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

                    VkUnpackPC upc{sw->npuFlowW, sw->npuFlowH};
                    d->cmdBindPipeline(cmdOut, VK_PIPELINE_BIND_POINT_COMPUTE, sw->fuPipe);
                    d->cmdBindDescriptorSets(cmdOut, VK_PIPELINE_BIND_POINT_COMPUTE, sw->fuPl, 0, 1, &sw->fuSet[cur.cSlot], 0, nullptr);
                    d->cmdPushConstants(cmdOut, sw->fuPl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(upc), &upc);
                    d->cmdDispatch(cmdOut, (sw->npuFlowW + 15u) / 16u, (sw->npuFlowH + 15u) / 16u, 1u);

                    recordBarrier(d, cmdOut, sw->flowMv[cur.cSlot].img,
                                  VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                    recordBarrier(d, cmdOut, sw->flowMask[cur.cSlot].img,
                                  VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                    if (d->hasForeignQueue) {
                        recordBufBarrier(d, cmdOut, sw->npuFlow[cur.cSlot].buf,
                                         VK_ACCESS_SHADER_READ_BIT, 0,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                         fDstQ, fSrcQ);
                    }
                }

                auto emitDirectPass = [&](uint32_t fbIdx, float tVal, bool passReal) {
                    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                    rpbi.renderPass = sw->directRp;
                    rpbi.framebuffer = sw->swapFbs[fbIdx];
                    rpbi.renderArea = {{0, 0}, sw->extent};
                    d->cmdBeginRenderPass(cmdOut, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

                    VkViewport vp{0.0f, 0.0f, static_cast<float>(sw->extent.width), static_cast<float>(sw->extent.height), 0.0f, 1.0f};
                    VkRect2D sc{{0, 0}, sw->extent};
                    d->cmdSetViewport(cmdOut, 0, 1, &vp);
                    d->cmdSetScissor(cmdOut, 0, 1, &sc);

                    uint32_t wFlags = (passReal || !stepOk) ? FG_FLAG_PASSTHROUGH_T1 : FG_FLAG_USE_NPU_FLOW;
                    if (g_cfg.upscale == "sgsr1" || g_cfg.upscale == "fsr4lite") wFlags |= (1u << 3u);
                    if (g_cfg.splitWipe) wFlags |= FG_FLAG_SPLIT_WIPE;
                    if (sw->directOutSrgb) wFlags |= FG_FLAG_OUT_SRGB;

                    VkWarpPC wpc{sw->inExtent.width, sw->inExtent.height, sw->extent.width, sw->extent.height,
                                 sw->npuFlowW, sw->npuFlowH, passReal ? (g_cfg.upscale == "sgsr1" ? g_cfg.sharpness : 0.0f) : g_cfg.sharpness,
                                 wFlags, tVal};
                    d->cmdBindPipeline(cmdOut, VK_PIPELINE_BIND_POINT_GRAPHICS, sw->wpPipe);
                    d->cmdBindDescriptorSets(cmdOut, VK_PIPELINE_BIND_POINT_GRAPHICS, sw->wpPl, 0, 1, &sw->wpSet[cur.cSlot], 0, nullptr);
                    d->cmdPushConstants(cmdOut, sw->wpPl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(wpc), &wpc);
                    d->cmdDraw(cmdOut, 3, 1, 0, 0);
                    d->cmdEndRenderPass(cmdOut);
                };

                bool has2 = (sCnt == 2u) && (cur.synthIdx2 < sw->swapFbs.size());
                uint32_t actualCnt = has2 ? 2u : 1u;
                emitDirectPass(cur.synthIdx, has2 ? (1.0f / 3.0f) : 0.5f, false);
                if (has2) {
                    emitDirectPass(cur.synthIdx2, 2.0f / 3.0f, false);
                }
                if (needRealRender) {
                    if (sw->fsr4Ready && fsr4Ok) {
                        sw->fsr4Vk.recordPostpassAndBlit(cmdOut, cur.cSlot, cur.qFam,
                                                         sw->inView[cur.cSlot],
                                                         sw->images[cur.realIdx], sw->extent,
                                                         VK_IMAGE_LAYOUT_UNDEFINED,
                                                         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
                    } else {
                        emitDirectPass(cur.realIdx, 1.0f, true);
                    }
                }
                d->endCommandBuffer(cmdOut);

                VkSemaphore waitSems[2] = { sw->semSynthAcq[cur.cSlot], sw->semSynthAcq2[cur.cSlot] };
                VkPipelineStageFlags waitStages[2] = { VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT };
                VkSemaphore sigSems[3] = { sw->semRealDone[cur.cSlot], sw->semSynthDone[cur.cSlot], sw->semSynthDone2[cur.cSlot] };

                VkSubmitInfo subOut{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                subOut.waitSemaphoreCount = actualCnt;
                subOut.pWaitSemaphores = waitSems;
                subOut.pWaitDstStageMask = waitStages;
                subOut.commandBufferCount = 1u;
                subOut.pCommandBuffers = &cmdOut;
                subOut.signalSemaphoreCount = 1u + actualCnt;
                subOut.pSignalSemaphores = sigSems;

                int64_t slotStepNs = cur.effDtNs / static_cast<int64_t>(actualCnt + 1u);
                bool directFifo1to1 = (sw->presentMode == VK_PRESENT_MODE_FIFO_KHR) &&
                                      ((g_cfg.swapImgs != "auto") || (slotStepNs <= (sw->refreshNs * 118LL) / 100LL));

                VkResult subRes = VK_ERROR_DEVICE_LOST;
                VkResult spRes = VK_ERROR_DEVICE_LOST;
                {
                    {
                        std::lock_guard<std::mutex> qlk(*cur.queueMtx);
                        subRes = d->queueSubmit(cur.queue, 1, &subOut, fOut);
                    }
                    if (subRes == VK_SUCCESS) {
                        {
                            std::lock_guard<std::mutex> flk(sw->slotFenceMtx[cur.cSlot]);
                            sw->fenceOutSubmitted[cur.cSlot] = true;
                        }
                        if (sw->fsr4Ready && fsr4Ok) {
                            sw->lastFsr4OutSlot = static_cast<int>(cur.cSlot);
                            sw->lastFsr4WasReal = false;
                        }
                        if (directFifo1to1) {
                            bool targetIs120 = (g_cfg.preset == "60to120" || g_cfg.preset == "40to120");
                            bool hwPace = !targetIs120 && d->hasDisplayTiming && (slotStepNs > (sw->refreshNs * 112LL) / 100LL);
                            int64_t tPres = hwPace ? monoNowNs() : 0;
                            int64_t stepNs = std::clamp<int64_t>(slotStepNs, sw->refreshNs, 22'000'000LL);
                            int64_t marginNs = sw->refreshNs / 2LL;
                            int64_t t0Ideal = tPres;
                            if (hwPace) {
                                t0Ideal = (sw->paceAnchorNs > 0) ? (sw->paceAnchorNs + stepNs) : tPres;
                                if (t0Ideal < tPres || t0Ideal > tPres + stepNs * 2LL) t0Ideal = tPres;
                                else if (t0Ideal > tPres + sw->refreshNs) t0Ideal = tPres + sw->refreshNs;
                            }
                            int64_t t0Des = (hwPace && t0Ideal - marginNs > tPres) ? (t0Ideal - marginNs) : 0;
                            int64_t t1Ideal = t0Ideal + stepNs;
                            int64_t t1Des = (hwPace && t1Ideal - marginNs > tPres) ? (t1Ideal - marginNs) : 0;
                            int64_t tRIdeal = (has2 ? t1Ideal : t0Ideal) + stepNs;
                            int64_t tRDes = (hwPace && tRIdeal - marginNs > tPres) ? (tRIdeal - marginNs) : 0;
                            sw->paceAnchorNs = hwPace ? tRIdeal : 0;

                            VkPresentTimeGOOGLE pt0{sw->nextPresentId++, static_cast<uint64_t>(t0Des)};
                            VkPresentTimesInfoGOOGLE pti0{VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE, nullptr, 1, &pt0};
                            VkPresentInfoKHR piS0{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                            if (hwPace && t0Des > 0) piS0.pNext = &pti0;
                            piS0.waitSemaphoreCount = 1u;
                            piS0.pWaitSemaphores = &sw->semSynthDone[cur.cSlot];
                            piS0.swapchainCount = 1u;
                            piS0.pSwapchains = &sw->handle;
                            piS0.pImageIndices = &cur.synthIdx;
                            {
                                std::lock_guard<std::mutex> qlk(*cur.queueMtx);
                                spRes = cur.realPresent(cur.queue, &piS0);
                            }
                            if (has2) {
                                VkPresentTimeGOOGLE pt1{sw->nextPresentId++, static_cast<uint64_t>(t1Des)};
                                VkPresentTimesInfoGOOGLE pti1{VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE, nullptr, 1, &pt1};
                                VkPresentInfoKHR piS1{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                                if (hwPace && t1Des > 0) piS1.pNext = &pti1;
                                piS1.waitSemaphoreCount = 1u;
                                piS1.pWaitSemaphores = &sw->semSynthDone2[cur.cSlot];
                                piS1.swapchainCount = 1u;
                                piS1.pSwapchains = &sw->handle;
                                piS1.pImageIndices = &cur.synthIdx2;
                                std::lock_guard<std::mutex> qlk(*cur.queueMtx);
                                cur.realPresent(cur.queue, &piS1);
                            }
                            VkPresentTimeGOOGLE ptR{sw->nextPresentId++, static_cast<uint64_t>(tRDes)};
                            VkPresentTimesInfoGOOGLE ptiR{VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE, nullptr, 1, &ptR};
                            VkPresentInfoKHR piR{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                            if (hwPace && tRDes > 0) piR.pNext = &ptiR;
                            piR.waitSemaphoreCount = 1u;
                            piR.pWaitSemaphores = &sw->semRealDone[cur.cSlot];
                            piR.swapchainCount = 1u;
                            piR.pSwapchains = &sw->handle;
                            piR.pImageIndices = &cur.realIdx;
                            {
                                std::lock_guard<std::mutex> qlk(*cur.queueMtx);
                                cur.realPresent(cur.queue, &piR);
                            }
                        } else {
                            VkPresentInfoKHR piS0{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                            piS0.waitSemaphoreCount = 1u;
                            piS0.pWaitSemaphores = &sw->semSynthDone[cur.cSlot];
                            piS0.swapchainCount = 1u;
                            piS0.pSwapchains = &sw->handle;
                            piS0.pImageIndices = &cur.synthIdx;
                            {
                                std::lock_guard<std::mutex> qlk(*cur.queueMtx);
                                spRes = cur.realPresent(cur.queue, &piS0);
                            }

                            VkSwapState::AmdPaceBatch batch{};
                            batch.queue = cur.queue;
                            batch.queueMtx = cur.queueMtx;
                            batch.realPresent = cur.realPresent;
                            batch.fence = fOut;
                            batch.stepNs = std::clamp<int64_t>(slotStepNs - 1'500'000LL, 4'500'000LL, 20'000'000LL);
                            if (has2) {
                                batch.count = 2u;
                                batch.imgIdx[0] = cur.synthIdx2;
                                batch.waitSem[0] = sw->semSynthDone2[cur.cSlot];
                                batch.imgIdx[1] = cur.realIdx;
                                batch.waitSem[1] = sw->semRealDone[cur.cSlot];
                            } else {
                                batch.count = 1u;
                                batch.imgIdx[0] = cur.realIdx;
                                batch.waitSem[0] = sw->semRealDone[cur.cSlot];
                            }
                            {
                                std::lock_guard<std::mutex> plk(sw->amdPaceMtx);
                                sw->amdPaceQ.push_back(batch);
                            }
                            sw->amdPaceCv.notify_one();
                        }
                    }
                }
                if (stepOk && (spRes == VK_SUCCESS || spRes == VK_SUBOPTIMAL_KHR)) {
                    outGen = actualCnt;
                } else if (stepOk) {
                    why = "pres_fail";
                }
            } else {
                // Warmup / threshold bypass: present real frame directly (with split bar / SGSR if enabled)
                bool realWait = false;
                if (needRealRender) {
                    if (sw->fenceRealSubmitted[cur.cSlot]) {
                        d->waitForFences(d->device, 1, &sw->fenceReal[cur.cSlot], VK_TRUE, 2'000'000'000ULL);
                        sw->fenceRealSubmitted[cur.cSlot] = false;
                    }
                    VkCommandBuffer cmdReal = sw->cmdRealOut[cur.cSlot];
                    VkFence fReal = sw->fenceReal[cur.cSlot];
                    d->resetFences(d->device, 1, &fReal);
                    d->resetCommandBuffer(cmdReal, 0);
                    d->beginCommandBuffer(cmdReal, &bi);
                    if (sw->fsr4Ready && fsr4Ok) {
                        sw->fsr4Vk.recordPostpassAndBlit(cmdReal, cur.cSlot, cur.qFam,
                                                         sw->inView[cur.cSlot],
                                                         sw->images[cur.realIdx], sw->extent,
                                                         VK_IMAGE_LAYOUT_UNDEFINED,
                                                         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
                    } else {
                        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                        rpbi.renderPass = sw->directRp;
                        rpbi.framebuffer = sw->swapFbs[cur.realIdx];
                        rpbi.renderArea = {{0, 0}, sw->extent};
                        d->cmdBeginRenderPass(cmdReal, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
                        VkViewport vp{0.0f, 0.0f, static_cast<float>(sw->extent.width), static_cast<float>(sw->extent.height), 0.0f, 1.0f};
                        VkRect2D sc{{0, 0}, sw->extent};
                        d->cmdSetViewport(cmdReal, 0, 1, &vp);
                        d->cmdSetScissor(cmdReal, 0, 1, &sc);
                        uint32_t rFlags = FG_FLAG_PASSTHROUGH_T1 | ((g_cfg.upscale == "sgsr1" || g_cfg.upscale == "fsr4lite") ? (1u << 3u) : 0u);
                        if (g_cfg.splitWipe) rFlags |= FG_FLAG_SPLIT_WIPE;
                        if (sw->directOutSrgb) rFlags |= FG_FLAG_OUT_SRGB;
                        VkWarpPC rpc{sw->inExtent.width, sw->inExtent.height, sw->extent.width, sw->extent.height,
                                     sw->npuFlowW, sw->npuFlowH, (g_cfg.upscale == "sgsr1" || g_cfg.upscale == "fsr4lite") ? g_cfg.sharpness : 0.0f, rFlags, 1.0f};
                        d->cmdBindPipeline(cmdReal, VK_PIPELINE_BIND_POINT_GRAPHICS, sw->wpPipe);
                        d->cmdBindDescriptorSets(cmdReal, VK_PIPELINE_BIND_POINT_GRAPHICS, sw->wpPl, 0, 1, &sw->wpSet[cur.cSlot], 0, nullptr);
                        d->cmdPushConstants(cmdReal, sw->wpPl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(rpc), &rpc);
                        d->cmdDraw(cmdReal, 3, 1, 0, 0);
                        d->cmdEndRenderPass(cmdReal);
                    }
                    d->endCommandBuffer(cmdReal);

                    VkSubmitInfo subReal{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    subReal.commandBufferCount = 1u;
                    subReal.pCommandBuffers = &cmdReal;
                    subReal.signalSemaphoreCount = 1u;
                    subReal.pSignalSemaphores = &sw->semRealDone[cur.cSlot];
                    std::lock_guard<std::mutex> qlk(*cur.queueMtx);
                    if (d->queueSubmit(cur.queue, 1, &subReal, fReal) == VK_SUCCESS) {
                        sw->fenceRealSubmitted[cur.cSlot] = true;
                        realWait = true;
                        if (sw->fsr4Ready && fsr4Ok) {
                            sw->lastFsr4OutSlot = static_cast<int>(cur.cSlot);
                            sw->lastFsr4WasReal = true;
                        }
                    }
                }
                VkPresentInfoKHR piR{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                if (realWait) {
                    piR.waitSemaphoreCount = 1u;
                    piR.pWaitSemaphores = &sw->semRealDone[cur.cSlot];
                }
                piR.swapchainCount = 1u;
                piR.pSwapchains = &sw->handle;
                piR.pImageIndices = &cur.realIdx;
                std::lock_guard<std::mutex> qlk(*cur.queueMtx);
                cur.realPresent(cur.queue, &piR);
            }

            const char* npuEng = (outGen == 2u) ? "NPU-3X" : "NPU-2X";
            recordTelemetryMulti("Vulkan", outGen, stepMs, sw->extent.width, sw->extent.height,
                                 outGen > 0u ? "ok" : why, sw->inExtent.width, sw->inExtent.height,
                                 sw->fsr4Ready ? "FSR4" : ((g_cfg.upscale == "sgsr1") ? "SGSR1" : "off"), npuEng);
        } else {
            // Legacy fgmtkd fallback path
            if (cur.hasSynthSlot && cur.synthIdx < sw->images.size()) {
                if (sw->lastOutSlot >= 0) waitOutFence(static_cast<uint32_t>(sw->lastOutSlot));
                waitOutFence(cur.cSlot);

                int64_t tStepStart = nowNs();
                bool stepOk = g_npu.isReady() && g_npu.step(cur.pSlot, cur.cSlot, &stepMs);
                if (!stepOk) why = "step_fail";

                VkCommandBuffer cmdOut = sw->cmdCopyOut[cur.cSlot];
                VkFence fOut = sw->fenceOut[cur.cSlot];
                VkSemaphore sAcq = sw->semSynthAcq[cur.cSlot];
                VkSemaphore sDone = sw->semSynthDone[cur.cSlot];
                uint32_t fSrcQ = d->hasForeignQueue ? VK_QUEUE_FAMILY_FOREIGN_EXT : VK_QUEUE_FAMILY_IGNORED;
                uint32_t fDstQ = d->hasForeignQueue ? cur.qFam : VK_QUEUE_FAMILY_IGNORED;
                VkImage srcImg = stepOk ? sw->outImg.image : sw->inImg[cur.cSlot].image;
                VkImageLayout srcOldL = stepOk ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                d->resetFences(d->device, 1, &fOut);
                d->resetCommandBuffer(cmdOut, 0);
                d->beginCommandBuffer(cmdOut, &bi);
                if (sw->sgsrReady) {
                    VkDescriptorSet srcDs = stepOk ? sw->sgsrDsOut : sw->sgsrDsIn[cur.cSlot];
                    recordSgsrToSwap(d, sw, cmdOut, srcImg, srcOldL, srcDs,
                                     sw->images[cur.synthIdx], VK_IMAGE_LAYOUT_UNDEFINED, fSrcQ, fDstQ);
                } else {
                    recordBarrier(d, cmdOut, srcImg,
                                  srcOldL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                  VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  fSrcQ, fDstQ);
                    recordBarrier(d, cmdOut, sw->images[cur.synthIdx],
                                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    recordTransfer(d, sw, cmdOut, srcImg, sw->images[cur.synthIdx]);
                    recordBarrier(d, cmdOut, sw->images[cur.synthIdx],
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                  VK_ACCESS_TRANSFER_WRITE_BIT, 0,
                                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
                    recordBarrier(d, cmdOut, srcImg,
                                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, srcOldL,
                                  VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                  fDstQ, fSrcQ);
                }
                d->endCommandBuffer(cmdOut);

                VkPipelineStageFlags acqStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
                VkSubmitInfo subOut{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                subOut.waitSemaphoreCount = 1u;
                subOut.pWaitSemaphores = &sAcq;
                subOut.pWaitDstStageMask = &acqStage;
                subOut.commandBufferCount = 1u;
                subOut.pCommandBuffers = &cmdOut;
                subOut.signalSemaphoreCount = 1u;
                subOut.pSignalSemaphores = &sDone;

                int64_t desiredSynthNs = 0;
                int64_t synthIdealNs = 0;
                if (useTiming && stepOk) {
                    int64_t tPres = monoNowNs();
                    int64_t stepNs = std::clamp<int64_t>(cur.halfDtNs, sw->refreshNs, 20'000'000LL);
                    int64_t marginNs = sw->refreshNs / 2LL;
                    synthIdealNs = (sw->paceAnchorNs > 0) ? (sw->paceAnchorNs + stepNs) : tPres;
                    if (synthIdealNs < tPres || synthIdealNs > tPres + stepNs * 2LL) synthIdealNs = tPres;
                    else if (synthIdealNs > tPres + sw->refreshNs) synthIdealNs = tPres + sw->refreshNs;
                    desiredSynthNs = (synthIdealNs - marginNs > tPres) ? (synthIdealNs - marginNs) : 0;
                }

                VkResult subRes = VK_ERROR_DEVICE_LOST;
                VkResult spRes = VK_ERROR_DEVICE_LOST;
                {
                    std::lock_guard<std::mutex> qlk(*cur.queueMtx);
                    subRes = d->queueSubmit(cur.queue, 1, &subOut, fOut);
                    if (subRes == VK_SUCCESS) {
                        {
                            std::lock_guard<std::mutex> flk(sw->slotFenceMtx[cur.cSlot]);
                            sw->fenceOutSubmitted[cur.cSlot] = true;
                        }
                        sw->lastOutSlot = static_cast<int>(cur.cSlot);
                        VkPresentTimeGOOGLE synthPt{sw->nextPresentId++, static_cast<uint64_t>(desiredSynthNs)};
                        VkPresentTimesInfoGOOGLE synthPti{VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE, nullptr, 1, &synthPt};
                        VkPresentInfoKHR synthPi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                        if (useTiming && desiredSynthNs > 0) synthPi.pNext = &synthPti;
                        synthPi.waitSemaphoreCount = 1u;
                        synthPi.pWaitSemaphores = &sDone;
                        synthPi.swapchainCount = 1u;
                        synthPi.pSwapchains = &sw->handle;
                        synthPi.pImageIndices = &cur.synthIdx;
                        spRes = cur.realPresent(cur.queue, &synthPi);
                    }
                }
                if (stepOk && (spRes == VK_SUCCESS || spRes == VK_SUBOPTIMAL_KHR)) {
                    didSynth = true;
                    if (useTiming) {
                        int64_t tReady = monoNowNs();
                        int64_t stepNs = std::clamp<int64_t>(cur.halfDtNs, sw->refreshNs, 20'000'000LL);
                        int64_t marginNs = sw->refreshNs / 2LL;
                        int64_t realIdealNs = std::max(synthIdealNs, tReady) + stepNs;
                        sw->paceAnchorNs = realIdealNs;
                        desiredRealNs = (realIdealNs - marginNs > tReady) ? (realIdealNs - marginNs) : 0;
                    }
                    if (sw->presentMode != VK_PRESENT_MODE_FIFO_KHR) {
                        int64_t spent = nowNs() - tStepStart;
                        if (cur.halfDtNs > spent + 500'000LL) {
                            int64_t nap = std::min<int64_t>(cur.halfDtNs - spent, 8'000'000LL);
                            std::this_thread::sleep_for(std::chrono::nanoseconds(nap));
                        }
                    }
                } else if (stepOk) {
                    why = "pres_fail";
                }
            }

            if (!didSynth) sw->paceAnchorNs = 0;
            bool realHasWait = false;
            if (sw->sgsrReady) {
                waitOutFence(cur.cSlot);
                if (sw->fenceRealSubmitted[cur.cSlot]) {
                    d->waitForFences(d->device, 1, &sw->fenceReal[cur.cSlot], VK_TRUE, 2'000'000'000ULL);
                    sw->fenceRealSubmitted[cur.cSlot] = false;
                }
                VkCommandBuffer cmdReal = sw->cmdRealOut[cur.cSlot];
                VkFence fReal = sw->fenceReal[cur.cSlot];
                VkSemaphore sRealDone = sw->semRealDone[cur.cSlot];
                uint32_t fSrcQ = d->hasForeignQueue ? VK_QUEUE_FAMILY_FOREIGN_EXT : VK_QUEUE_FAMILY_IGNORED;
                uint32_t fDstQ = d->hasForeignQueue ? cur.qFam : VK_QUEUE_FAMILY_IGNORED;
                d->resetFences(d->device, 1, &fReal);
                d->resetCommandBuffer(cmdReal, 0);
                d->beginCommandBuffer(cmdReal, &bi);
                recordSgsrToSwap(d, sw, cmdReal, sw->inImg[cur.cSlot].image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 sw->sgsrDsIn[cur.cSlot], sw->images[cur.realIdx], VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, fSrcQ, fDstQ);
                d->endCommandBuffer(cmdReal);
                VkSubmitInfo subReal{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                subReal.commandBufferCount = 1u;
                subReal.pCommandBuffers = &cmdReal;
                subReal.signalSemaphoreCount = 1u;
                subReal.pSignalSemaphores = &sRealDone;
                std::lock_guard<std::mutex> qlk(*cur.queueMtx);
                if (d->queueSubmit(cur.queue, 1, &subReal, fReal) == VK_SUCCESS) {
                    sw->fenceRealSubmitted[cur.cSlot] = true;
                    realHasWait = true;
                }
            }
            VkPresentTimeGOOGLE realPt{sw->nextPresentId++, static_cast<uint64_t>(desiredRealNs)};
            VkPresentTimesInfoGOOGLE realPti{VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE, nullptr, 1, &realPt};
            VkPresentInfoKHR realPi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            if (useTiming && didSynth && desiredRealNs > 0) realPi.pNext = &realPti;
            if (realHasWait) {
                realPi.waitSemaphoreCount = 1u;
                realPi.pWaitSemaphores = &sw->semRealDone[cur.cSlot];
            }
            realPi.swapchainCount = 1u;
            realPi.pSwapchains = &sw->handle;
            realPi.pImageIndices = &cur.realIdx;
            {
                std::lock_guard<std::mutex> qlk(*cur.queueMtx);
                cur.realPresent(cur.queue, &realPi);
            }
            recordTelemetry("Vulkan", didSynth, stepMs, sw->extent.width, sw->extent.height, didSynth ? "ok" : why, sw->inExtent.width, sw->inExtent.height, sw->sgsrReady ? "SGSR1" : "off");
        }

        {
            std::lock_guard<std::mutex> lk(sw->workerMtx);
            if (cur.cSlot < VkSwapState::kSlots) sw->slotInFlight[cur.cSlot] = false;
            sw->workerBusy = false;
        }
        sw->workerCv.notify_all();
    }
}

static void destroyAhbVkImage(VkDevState* d, VkAhbImage& img) {
    if (img.image && d->destroyImage) d->destroyImage(d->device, img.image, nullptr);
    if (img.memory && d->freeMemory) d->freeMemory(d->device, img.memory, nullptr);
    if (img.ahb && g_ahb.release) g_ahb.release(img.ahb);
    img = {};
}

static bool createAhbVkImage(VkDevState* d, uint32_t w, uint32_t h, VkImageUsageFlags usage, VkAhbImage& out) {
    if (!g_ahb.init() || !d->getAhbProps || !d->createImage || !d->allocateMemory || !d->bindImageMemory) {
        return false;
    }
    AHardwareBuffer_Desc desc{};
    desc.width = w;
    desc.height = h;
    desc.layers = 1;
    desc.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
    desc.usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER;
    if (g_ahb.allocate(&desc, &out.ahb) != 0 || !out.ahb) return false;

    VkAndroidHardwareBufferPropertiesANDROID ahbProps{};
    ahbProps.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID;
    if (d->getAhbProps(d->device, out.ahb, &ahbProps) != VK_SUCCESS) {
        destroyAhbVkImage(d, out);
        return false;
    }

    VkExternalMemoryImageCreateInfo extImg{};
    extImg.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
    extImg.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.pNext = &extImg;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (d->createImage(d->device, &ici, nullptr, &out.image) != VK_SUCCESS) {
        destroyAhbVkImage(d, out);
        return false;
    }

    uint32_t memIdx = d->findMemType(ahbProps.memoryTypeBits, 0);
    if (memIdx == UINT32_MAX) {
        destroyAhbVkImage(d, out);
        return false;
    }

    VkMemoryDedicatedAllocateInfo ded{};
    ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    ded.image = out.image;

    VkImportAndroidHardwareBufferInfoANDROID imp{};
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID;
    imp.pNext = &ded;
    imp.buffer = out.ahb;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imp;
    mai.allocationSize = ahbProps.allocationSize;
    mai.memoryTypeIndex = memIdx;
    if (d->allocateMemory(d->device, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        destroyAhbVkImage(d, out);
        return false;
    }
    if (d->bindImageMemory(d->device, out.image, out.memory, 0) != VK_SUCCESS) {
        destroyAhbVkImage(d, out);
        return false;
    }
    out.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
}

static void destroySwapPipe(VkSwapState* sw) {
    if (!sw) return;
    if (sw->workerThread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(sw->workerMtx);
            sw->workerStop = true;
            sw->jobQueue.clear();
        }
        sw->workerCv.notify_all();
        sw->workerThread.join();
    }
    if (sw->amdPaceThread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(sw->amdPaceMtx);
            sw->amdPaceStop = true;
            sw->amdPaceQ.clear();
        }
        sw->amdPaceCv.notify_all();
        sw->amdPaceThread.join();
    }
    if (!sw->dev) return;
    VkDevState* d = sw->dev;
    if (d->deviceWaitIdle) d->deviceWaitIdle(d->device);
    if (sw->amdReady) {
        sw->amdPipe.destroy();
        sw->amdReady = false;
    }
    for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) {
        if (sw->fenceIn[i] && d->destroyFence) d->destroyFence(d->device, sw->fenceIn[i], nullptr);
        if (sw->semSynthAcq[i] && d->destroySemaphore) d->destroySemaphore(d->device, sw->semSynthAcq[i], nullptr);
        if (sw->semSynthAcq2[i] && d->destroySemaphore) d->destroySemaphore(d->device, sw->semSynthAcq2[i], nullptr);
        if (sw->semSynthDone[i] && d->destroySemaphore) d->destroySemaphore(d->device, sw->semSynthDone[i], nullptr);
        if (sw->semSynthDone2[i] && d->destroySemaphore) d->destroySemaphore(d->device, sw->semSynthDone2[i], nullptr);
        if (sw->fenceOut[i] && d->destroyFence) d->destroyFence(d->device, sw->fenceOut[i], nullptr);
        if (sw->semRealDone[i] && d->destroySemaphore) d->destroySemaphore(d->device, sw->semRealDone[i], nullptr);
        if (sw->fenceReal[i] && d->destroyFence) d->destroyFence(d->device, sw->fenceReal[i], nullptr);
        if (sw->inView[i] && d->destroyImageView) d->destroyImageView(d->device, sw->inView[i], nullptr);
        sw->fenceIn[i] = VK_NULL_HANDLE;
        sw->fenceInSubmitted[i].store(false, std::memory_order_relaxed);
        sw->semSynthAcq[i] = VK_NULL_HANDLE;
        sw->semSynthAcq2[i] = VK_NULL_HANDLE;
        sw->semSynthDone[i] = VK_NULL_HANDLE;
        sw->semSynthDone2[i] = VK_NULL_HANDLE;
        sw->fenceOut[i] = VK_NULL_HANDLE;
        sw->fenceOutSubmitted[i] = false;
        sw->semRealDone[i] = VK_NULL_HANDLE;
        sw->fenceReal[i] = VK_NULL_HANDLE;
        sw->fenceRealSubmitted[i] = false;
        sw->inView[i] = VK_NULL_HANDLE;
    }
    if (sw->outView && d->destroyImageView) d->destroyImageView(d->device, sw->outView, nullptr);
    if (sw->sgsrOutView && d->destroyImageView) d->destroyImageView(d->device, sw->sgsrOutView, nullptr);
    if (sw->sgsrOutImg && d->destroyImage) d->destroyImage(d->device, sw->sgsrOutImg, nullptr);
    if (sw->sgsrOutMem && d->freeMemory) d->freeMemory(d->device, sw->sgsrOutMem, nullptr);
    if (sw->sgsrPipe && d->destroyPipeline) d->destroyPipeline(d->device, sw->sgsrPipe, nullptr);
    if (sw->sgsrPipeLayout && d->destroyPipelineLayout) d->destroyPipelineLayout(d->device, sw->sgsrPipeLayout, nullptr);
    if (sw->sgsrDsl && d->destroyDescriptorSetLayout) d->destroyDescriptorSetLayout(d->device, sw->sgsrDsl, nullptr);
    if (sw->sgsrDescPool && d->destroyDescriptorPool) d->destroyDescriptorPool(d->device, sw->sgsrDescPool, nullptr);
    if (sw->sgsrSampler && d->destroySampler) d->destroySampler(d->device, sw->sgsrSampler, nullptr);
    sw->outView = sw->sgsrOutView = VK_NULL_HANDLE;
    sw->sgsrOutImg = VK_NULL_HANDLE;
    sw->sgsrOutMem = VK_NULL_HANDLE;
    sw->sgsrPipe = VK_NULL_HANDLE;
    sw->sgsrPipeLayout = VK_NULL_HANDLE;
    sw->sgsrDsl = VK_NULL_HANDLE;
    sw->sgsrDescPool = VK_NULL_HANDLE;
    sw->sgsrSampler = VK_NULL_HANDLE;
    sw->sgsrReady = false;
    for (auto fb : sw->swapFbs) if (fb && d->destroyFramebuffer) d->destroyFramebuffer(d->device, fb, nullptr);
    for (auto iv : sw->swapViews) if (iv && d->destroyImageView) d->destroyImageView(d->device, iv, nullptr);
    sw->swapFbs.clear();
    sw->swapViews.clear();
    if (sw->wpPipe && d->destroyPipeline) d->destroyPipeline(d->device, sw->wpPipe, nullptr);
    if (sw->fuPipe && d->destroyPipeline) d->destroyPipeline(d->device, sw->fuPipe, nullptr);
    if (sw->dsPipe && d->destroyPipeline) d->destroyPipeline(d->device, sw->dsPipe, nullptr);
    if (sw->wpPl && d->destroyPipelineLayout) d->destroyPipelineLayout(d->device, sw->wpPl, nullptr);
    if (sw->fuPl && d->destroyPipelineLayout) d->destroyPipelineLayout(d->device, sw->fuPl, nullptr);
    if (sw->dsPl && d->destroyPipelineLayout) d->destroyPipelineLayout(d->device, sw->dsPl, nullptr);
    if (sw->wpDsl && d->destroyDescriptorSetLayout) d->destroyDescriptorSetLayout(d->device, sw->wpDsl, nullptr);
    if (sw->fuDsl && d->destroyDescriptorSetLayout) d->destroyDescriptorSetLayout(d->device, sw->fuDsl, nullptr);
    if (sw->dsDsl && d->destroyDescriptorSetLayout) d->destroyDescriptorSetLayout(d->device, sw->dsDsl, nullptr);
    if (sw->directDescPool && d->destroyDescriptorPool) d->destroyDescriptorPool(d->device, sw->directDescPool, nullptr);
    if (sw->directRp && d->destroyRenderPass) d->destroyRenderPass(d->device, sw->directRp, nullptr);
    if (sw->directSampler && d->destroySampler) d->destroySampler(d->device, sw->directSampler, nullptr);
    sw->wpPipe = sw->fuPipe = sw->dsPipe = VK_NULL_HANDLE;
    sw->wpPl = sw->fuPl = sw->dsPl = VK_NULL_HANDLE;
    sw->wpDsl = sw->fuDsl = sw->dsDsl = VK_NULL_HANDLE;
    sw->directDescPool = VK_NULL_HANDLE;
    sw->directRp = VK_NULL_HANDLE;
    sw->directSampler = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) {
        auto killLoc = [&](VkSwapState::VkLocalImg& li) {
            if (li.view && d->destroyImageView) d->destroyImageView(d->device, li.view, nullptr);
            if (li.img && d->destroyImage) d->destroyImage(d->device, li.img, nullptr);
            if (li.mem && d->freeMemory) d->freeMemory(d->device, li.mem, nullptr);
            li = {};
        };
        auto killBuf = [&](VkSwapState::VkAhbBuf& b) {
            if (b.buf && d->destroyBuffer) d->destroyBuffer(d->device, b.buf, nullptr);
            if (b.mem && d->freeMemory) d->freeMemory(d->device, b.mem, nullptr);
            if (b.ahb && g_ahb.release) g_ahb.release(b.ahb);
            b = {};
        };
        killLoc(sw->flowMv[i]);
        killLoc(sw->flowMask[i]);
        killBuf(sw->npuLow[i]);
        killBuf(sw->npuFlow[i]);
    }
    sw->fsr4Vk.destroy();
    for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) {
        if (sw->fenceFsr4Pre[i] && d->destroyFence) d->destroyFence(d->device, sw->fenceFsr4Pre[i], nullptr);
        sw->fenceFsr4Pre[i] = VK_NULL_HANDLE;
        sw->cmdFsr4Pre[i] = VK_NULL_HANDLE;
    }
    sw->fsr4Ready = false;
    sw->fsr4NeedReset = true;
    sw->lastFsr4OutSlot = -1;
    sw->lastFsr4WasReal = false;
    sw->directNpuReady = false;
    sw->directOutSrgb = false;
    if (sw->cmdPoolIn && d->destroyCommandPool) d->destroyCommandPool(d->device, sw->cmdPoolIn, nullptr);
    if (sw->cmdPoolOut && d->destroyCommandPool) d->destroyCommandPool(d->device, sw->cmdPoolOut, nullptr);
    for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) destroyAhbVkImage(d, sw->inImg[i]);
    destroyAhbVkImage(d, sw->outImg);
    sw->cmdPoolIn = VK_NULL_HANDLE;
    sw->cmdPoolOut = VK_NULL_HANDLE;
    sw->lastOutSlot = -1;
    sw->pipeReady = false;
}

static bool createDeviceLocalImg(VkDevState* d, uint32_t w, uint32_t h, VkFormat fmt,
                                 VkImageUsageFlags usage, VkImage& outImg, VkDeviceMemory& outMem, VkImageView* outView) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (d->createImage(d->device, &ici, nullptr, &outImg) != VK_SUCCESS) return false;
    VkMemoryRequirements mr{};
    d->getImageMemoryRequirements(d->device, outImg, &mr);
    uint32_t mType = d->findMemType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mType == UINT32_MAX) mType = d->findMemType(mr.memoryTypeBits, 0);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mType;
    if (mType == UINT32_MAX ||
        d->allocateMemory(d->device, &mai, nullptr, &outMem) != VK_SUCCESS ||
        d->bindImageMemory(d->device, outImg, outMem, 0) != VK_SUCCESS) {
        if (outMem) { d->freeMemory(d->device, outMem, nullptr); outMem = VK_NULL_HANDLE; }
        d->destroyImage(d->device, outImg, nullptr);
        outImg = VK_NULL_HANDLE;
        return false;
    }
    if (outView) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = outImg;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (d->createImageView(d->device, &ivci, nullptr, outView) != VK_SUCCESS) {
            d->freeMemory(d->device, outMem, nullptr); outMem = VK_NULL_HANDLE;
            d->destroyImage(d->device, outImg, nullptr); outImg = VK_NULL_HANDLE;
            *outView = VK_NULL_HANDLE;
            return false;
        }
    }
    return true;
}

static bool createAhbBlobBuf(VkDevState* d, size_t allocBytes, VkSwapState::VkAhbBuf& out) {
    if (!g_ahb.init() || !d->getAhbProps || !d->createBuffer || !d->allocateMemory || !d->bindBufferMemory) return false;
    AHardwareBuffer_Desc desc{static_cast<uint32_t>(allocBytes), 1, 1, AHARDWAREBUFFER_FORMAT_BLOB,
                              AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER, 0, 0, 0};
    if (g_ahb.allocate(&desc, &out.ahb) != 0 || !out.ahb) return false;
    VkAndroidHardwareBufferPropertiesANDROID props{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
    if (d->getAhbProps(d->device, out.ahb, &props) != VK_SUCCESS) {
        g_ahb.release(out.ahb); out.ahb = nullptr; return false;
    }
    uint32_t memIdx = d->findMemType(props.memoryTypeBits, 0);
    if (memIdx == UINT32_MAX) {
        g_ahb.release(out.ahb); out.ahb = nullptr; return false;
    }
    VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr,
                                         VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID};
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext, 0, allocBytes,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    if (d->createBuffer(d->device, &bci, nullptr, &out.buf) != VK_SUCCESS) {
        g_ahb.release(out.ahb); out.ahb = nullptr; return false;
    }
    VkImportAndroidHardwareBufferInfoANDROID imp{VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID, nullptr, out.ahb};
    VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &imp, VK_NULL_HANDLE, out.buf};
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded, props.allocationSize, memIdx};
    if (d->allocateMemory(d->device, &mai, nullptr, &out.mem) != VK_SUCCESS ||
        d->bindBufferMemory(d->device, out.buf, out.mem, 0) != VK_SUCCESS) {
        if (out.mem) d->freeMemory(d->device, out.mem, nullptr);
        d->destroyBuffer(d->device, out.buf, nullptr);
        g_ahb.release(out.ahb);
        out = {};
        return false;
    }
    out.bytes = allocBytes;
    return true;
}

static bool initDirectNpuPipe(VkSwapState* sw, uint32_t qFamily) {
    VkDevState* d = sw->dev;
    if (g_cfg.backend == "gpu" || !sw->canColorAttach || sw->images.empty() ||
        !d->createBuffer || !d->destroyBuffer || !d->bindBufferMemory ||
        !d->createRenderPass || !d->destroyRenderPass || !d->createFramebuffer || !d->destroyFramebuffer ||
        !d->createGraphicsPipelines || !d->cmdBeginRenderPass || !d->cmdEndRenderPass ||
        !d->cmdSetViewport || !d->cmdSetScissor || !d->cmdDraw ||
        !d->createComputePipelines || !d->createImageView || !d->createSampler ||
        !d->createShaderModule || !d->createDescriptorSetLayout || !d->createPipelineLayout ||
        !d->createDescriptorPool || !d->allocateDescriptorSets || !d->updateDescriptorSets ||
        !d->getImageMemoryRequirements || !d->cmdBindPipeline || !d->cmdBindDescriptorSets ||
        !d->cmdPushConstants || !d->cmdDispatch) {
        return false;
    }

    FgInitNpuResp npuInfo{};
    if (!g_npu.initNpuOnly(npuInfo) || npuInfo.lowW == 0 || npuInfo.flowW == 0 ||
        npuInfo.lowAllocBytes == 0 || npuInfo.flowAllocBytes == 0) {
        return false;
    }
    sw->npuLowW = npuInfo.lowW;
    sw->npuLowH = npuInfo.lowH;
    sw->npuFlowW = npuInfo.flowW;
    sw->npuFlowH = npuInfo.flowH;

    // 1. Allocate 3 pure DEVICE_LOCAL AFBC input frames + 3 shared BLOB AHB pairs + 3 local flow textures
    for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) {
        if (!createDeviceLocalImg(d, sw->inExtent.width, sw->inExtent.height, VK_FORMAT_R8G8B8A8_UNORM,
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                  sw->inImg[i].image, sw->inImg[i].memory, &sw->inView[i]) ||
            !createAhbBlobBuf(d, npuInfo.lowAllocBytes, sw->npuLow[i]) ||
            !createAhbBlobBuf(d, npuInfo.flowAllocBytes, sw->npuFlow[i]) ||
            !g_npu.registerNpuSlot(i, sw->npuLow[i].ahb, sw->npuFlow[i].ahb) ||
            !createDeviceLocalImg(d, sw->npuFlowW, sw->npuFlowH, VK_FORMAT_R16G16B16A16_SFLOAT,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                  sw->flowMv[i].img, sw->flowMv[i].mem, &sw->flowMv[i].view) ||
            !createDeviceLocalImg(d, sw->npuFlowW, sw->npuFlowH, VK_FORMAT_R16_SFLOAT,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                  sw->flowMask[i].img, sw->flowMask[i].mem, &sw->flowMask[i].view)) {
            return false;
        }
    }

    // 2. Command pools, buffers, fences, semaphores
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = qFamily;
    if (d->createCommandPool(d->device, &pci, nullptr, &sw->cmdPoolIn) != VK_SUCCESS ||
        d->createCommandPool(d->device, &pci, nullptr, &sw->cmdPoolOut) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferAllocateInfo caiIn{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, sw->cmdPoolIn, VK_COMMAND_BUFFER_LEVEL_PRIMARY, VkSwapState::kSlots};
    if (d->allocateCommandBuffers(d->device, &caiIn, sw->cmdCopyIn) != VK_SUCCESS) return false;
    VkCommandBuffer outBufs[VkSwapState::kSlots * 2]{};
    VkCommandBufferAllocateInfo caiOut{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, sw->cmdPoolOut, VK_COMMAND_BUFFER_LEVEL_PRIMARY, VkSwapState::kSlots * 2};
    if (d->allocateCommandBuffers(d->device, &caiOut, outBufs) != VK_SUCCESS) return false;
    for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) {
        sw->cmdCopyOut[i] = outBufs[i];
        sw->cmdRealOut[i] = outBufs[VkSwapState::kSlots + i];
    }
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
    for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) {
        if (d->createFence(d->device, &fci, nullptr, &sw->fenceIn[i]) != VK_SUCCESS ||
            d->createFence(d->device, &fci, nullptr, &sw->fenceOut[i]) != VK_SUCCESS ||
            d->createFence(d->device, &fci, nullptr, &sw->fenceReal[i]) != VK_SUCCESS ||
            d->createSemaphore(d->device, &sci, nullptr, &sw->semSynthAcq[i]) != VK_SUCCESS ||
            d->createSemaphore(d->device, &sci, nullptr, &sw->semSynthAcq2[i]) != VK_SUCCESS ||
            d->createSemaphore(d->device, &sci, nullptr, &sw->semSynthDone[i]) != VK_SUCCESS ||
            d->createSemaphore(d->device, &sci, nullptr, &sw->semSynthDone2[i]) != VK_SUCCESS ||
            d->createSemaphore(d->device, &sci, nullptr, &sw->semRealDone[i]) != VK_SUCCESS) {
            return false;
        }
    }

    // 3. Linear sampler + direct-to-swapchain render pass & framebuffers
    VkSamplerCreateInfo smci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    smci.magFilter = VK_FILTER_LINEAR;
    smci.minFilter = VK_FILTER_LINEAR;
    smci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    smci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    smci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    smci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (d->createSampler(d->device, &smci, nullptr, &sw->directSampler) != VK_SUCCESS) return false;

    VkAttachmentDescription colorAtt{
        0, sw->format, VK_SAMPLE_COUNT_1_BIT,
        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE,
        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
    };
    VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &colorRef, nullptr, nullptr, 0, nullptr};
    VkSubpassDependency dep{
        VK_SUBPASS_EXTERNAL, 0,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0
    };
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &colorAtt, 1, &subpass, 1, &dep};
    if (d->createRenderPass(d->device, &rpci, nullptr, &sw->directRp) != VK_SUCCESS) return false;

    sw->swapViews.resize(sw->images.size(), VK_NULL_HANDLE);
    sw->swapFbs.resize(sw->images.size(), VK_NULL_HANDLE);
    for (size_t i = 0; i < sw->images.size(); ++i) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = sw->images[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = sw->format;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (d->createImageView(d->device, &ivci, nullptr, &sw->swapViews[i]) != VK_SUCCESS) return false;
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0,
                                     sw->directRp, 1, &sw->swapViews[i], sw->extent.width, sw->extent.height, 1};
        if (d->createFramebuffer(d->device, &fbci, nullptr, &sw->swapFbs[i]) != VK_SUCCESS) return false;
    }

    // 4. Compute pipelines (downscale_tex, flow_unpack) + FP16 graphics warp pipeline
    auto mkComp = [&](const uint32_t* spv, size_t bytes, uint32_t nb, const VkDescriptorSetLayoutBinding* b,
                      uint32_t pcBytes, VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) -> bool {
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, nb, b};
        if (d->createDescriptorSetLayout(d->device, &dci, nullptr, &dsl) != VK_SUCCESS) return false;
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcBytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        if (d->createPipelineLayout(d->device, &plci, nullptr, &pl) != VK_SUCCESS) return false;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, spv};
        VkShaderModule sm = VK_NULL_HANDLE;
        if (d->createShaderModule(d->device, &smci, nullptr, &sm) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        cpci.layout = pl;
        bool ok = (d->createComputePipelines(d->device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) == VK_SUCCESS);
        d->destroyShaderModule(d->device, sm, nullptr);
        return ok;
    };

    VkDescriptorSetLayoutBinding dsB[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
    };
    VkDescriptorSetLayoutBinding fuB[3] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
    };
    if (!mkComp(downscale_tex_spv, sizeof(downscale_tex_spv), 3, dsB, sizeof(VkDownscalePC), sw->dsDsl, sw->dsPl, sw->dsPipe) ||
        !mkComp(flow_unpack_spv,   sizeof(flow_unpack_spv),   3, fuB, sizeof(VkUnpackPC),    sw->fuDsl, sw->fuPl, sw->fuPipe)) {
        return false;
    }

    VkDescriptorSetLayoutBinding wpB[4] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}
    };
    VkDescriptorSetLayoutCreateInfo wpDci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, wpB};
    if (d->createDescriptorSetLayout(d->device, &wpDci, nullptr, &sw->wpDsl) != VK_SUCCESS) return false;
    VkPushConstantRange wpPcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(VkWarpPC)};
    VkPipelineLayoutCreateInfo wpPlci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &sw->wpDsl, 1, &wpPcr};
    if (d->createPipelineLayout(d->device, &wpPlci, nullptr, &sw->wpPl) != VK_SUCCESS) return false;

    VkShaderModule vSm = VK_NULL_HANDLE, fSm = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo vSmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(fullscreen_vert_spv), fullscreen_vert_spv};
    VkShaderModuleCreateInfo fSmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(warp_frag_spv), warp_frag_spv};
    if (d->createShaderModule(d->device, &vSmci, nullptr, &vSm) != VK_SUCCESS ||
        d->createShaderModule(d->device, &fSmci, nullptr, &fSm) != VK_SUCCESS) {
        if (vSm) d->destroyShaderModule(d->device, vSm, nullptr);
        if (fSm) d->destroyShaderModule(d->device, fSm, nullptr);
        return false;
    }
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,   vSm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fSm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT, VK_FALSE, 1.0f};
    VkPipelineColorBlendAttachmentState cbAtt{VK_FALSE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cbAtt, {0,0,0,0}};
    VkDynamicState dynS[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dynS};
    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0,
        2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, &dyn, sw->wpPl, sw->directRp, 0, VK_NULL_HANDLE, -1};
    VkResult gRes = d->createGraphicsPipelines(d->device, VK_NULL_HANDLE, 1, &gpci, nullptr, &sw->wpPipe);
    d->destroyShaderModule(d->device, vSm, nullptr);
    d->destroyShaderModule(d->device, fSm, nullptr);
    if (gRes != VK_SUCCESS) return false;

    // 5. Pre-bake all 9 descriptor sets (zero per-frame vkUpdateDescriptorSets!)
    VkDescriptorPoolSize psizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VkSwapState::kSlots * 6u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         VkSwapState::kSlots * 2u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          VkSwapState::kSlots * 2u}
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, VkSwapState::kSlots * 3u, 3, psizes};
    if (d->createDescriptorPool(d->device, &dpci, nullptr, &sw->directDescPool) != VK_SUCCESS) return false;

    VkDescriptorSetLayout dsls[VkSwapState::kSlots * 3];
    for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) {
        dsls[i] = sw->dsDsl;
        dsls[VkSwapState::kSlots + i] = sw->fuDsl;
        dsls[VkSwapState::kSlots * 2 + i] = sw->wpDsl;
    }
    VkDescriptorSet dsets[VkSwapState::kSlots * 3]{};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, sw->directDescPool, VkSwapState::kSlots * 3u, dsls};
    if (d->allocateDescriptorSets(d->device, &dsai, dsets) != VK_SUCCESS) return false;

    for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) {
        sw->dsSet[i] = dsets[i];
        sw->fuSet[i] = dsets[VkSwapState::kSlots + i];
        sw->wpSet[i] = dsets[VkSwapState::kSlots * 2 + i];

        uint32_t p = (i + VkSwapState::kSlots - 1u) % VkSwapState::kSlots;
        VkDescriptorImageInfo imPrev{sw->directSampler, sw->inView[p], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo imCurr{sw->directSampler, sw->inView[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorBufferInfo bLow{sw->npuLow[i].buf, 0, sw->npuLow[i].bytes};
        VkDescriptorBufferInfo bFlow{sw->npuFlow[i].buf, 0, sw->npuFlow[i].bytes};
        VkDescriptorImageInfo imMvW{VK_NULL_HANDLE, sw->flowMv[i].view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo imMkW{VK_NULL_HANDLE, sw->flowMask[i].view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo imMvS{sw->directSampler, sw->flowMv[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo imMkS{sw->directSampler, sw->flowMask[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

        VkWriteDescriptorSet w[10] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sw->dsSet[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imPrev, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sw->dsSet[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imCurr, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sw->dsSet[i], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr, &bLow,   nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sw->fuSet[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr, &bFlow,  nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sw->fuSet[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &imMvW,  nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sw->fuSet[i], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &imMkW,  nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sw->wpSet[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imPrev, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sw->wpSet[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imCurr, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sw->wpSet[i], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imMvS,  nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sw->wpSet[i], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imMkS,  nullptr, nullptr}
        };
        d->updateDescriptorSets(d->device, 10, w, 0, nullptr);
    }

    g_npu.setPureNpuReady(true);
    sw->directNpuReady = true;
    sw->fsr4Ready = false;
    sw->fsr4NeedReset = true;
    sw->lastFsr4OutSlot = -1;
    if (g_cfg.upscale == "fsr4lite" && sw->canTransfer) {
        fgmtk_fsr4::Fsr4VkApi fa{};
        fa.device = d->device;
        fa.memProps = d->memProps;
        fa.hasForeignQueue = d->hasForeignQueue;
        fa.createImage = d->createImage;
        fa.destroyImage = d->destroyImage;
        fa.getImageMemReq = d->getImageMemoryRequirements;
        fa.bindImageMemory = d->bindImageMemory;
        fa.createImageView = d->createImageView;
        fa.destroyImageView = d->destroyImageView;
        fa.createBuffer = d->createBuffer;
        fa.destroyBuffer = d->destroyBuffer;
        fa.getBufferMemReq = d->getBufferMemoryRequirements;
        fa.bindBufferMemory = d->bindBufferMemory;
        fa.allocateMemory = d->allocateMemory;
        fa.freeMemory = d->freeMemory;
        fa.mapMemory = d->mapMemory;
        fa.unmapMemory = d->unmapMemory;
        fa.createSampler = d->createSampler;
        fa.destroySampler = d->destroySampler;
        fa.createShaderModule = d->createShaderModule;
        fa.destroyShaderModule = d->destroyShaderModule;
        fa.createDescriptorSetLayout = d->createDescriptorSetLayout;
        fa.destroyDescriptorSetLayout = d->destroyDescriptorSetLayout;
        fa.createPipelineLayout = d->createPipelineLayout;
        fa.destroyPipelineLayout = d->destroyPipelineLayout;
        fa.createComputePipelines = d->createComputePipelines;
        fa.destroyPipeline = d->destroyPipeline;
        fa.createDescriptorPool = d->createDescriptorPool;
        fa.destroyDescriptorPool = d->destroyDescriptorPool;
        fa.allocateDescriptorSets = d->allocateDescriptorSets;
        fa.updateDescriptorSets = d->updateDescriptorSets;
        fa.cmdBindPipeline = d->cmdBindPipeline;
        fa.cmdBindDescriptorSets = d->cmdBindDescriptorSets;
        fa.cmdDispatch = d->cmdDispatch;
        fa.cmdPipelineBarrier = d->cmdPipelineBarrier;
        fa.cmdClearColorImage = d->cmdClearColorImage;
        fa.cmdBlitImage = d->cmdBlitImage;
        fa.getAhbProps = d->getAhbProps;
        fa.ahbAlloc = g_ahb.allocate;
        fa.ahbRelease = g_ahb.release;

        FgInitFsr4Resp fInfo{};
        VkCommandBufferAllocateInfo caiPre{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, sw->cmdPoolOut, VK_COMMAND_BUFFER_LEVEL_PRIMARY, VkSwapState::kSlots};
        VkFenceCreateInfo fciPre{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        bool preOk = (d->allocateCommandBuffers(d->device, &caiPre, sw->cmdFsr4Pre) == VK_SUCCESS);
        for (uint32_t i = 0; preOk && i < VkSwapState::kSlots; ++i) {
            if (d->createFence(d->device, &fciPre, nullptr, &sw->fenceFsr4Pre[i]) != VK_SUCCESS) preOk = false;
        }
        if (preOk && sw->fsr4Vk.init(fa) && g_npu.initFsr4(fInfo)) {
            bool slotsOk = true;
            for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) {
                if (!g_npu.registerFsr4Slot(i, sw->fsr4Vk.scratchAhb(i), 0u, fInfo.outOffset)) {
                    slotsOk = false;
                    break;
                }
            }
            if (slotsOk) {
                g_npu.setFsr4Ready(true);
                sw->fsr4Ready = true;
                LOGI("FSR 4.1.2 Lite (MDLA 5.0 S8 + Mali-G615 0000/0009/0013) READY (%ux%u -> %ux%u)",
                     sw->inExtent.width, sw->inExtent.height, sw->extent.width, sw->extent.height);
            }
        }
        if (!sw->fsr4Ready) {
            sw->fsr4Vk.destroy();
            LOGW("FSR 4.1.2 Lite init fell back to SGSR1/direct warp");
        }
    }
    sw->directOutSrgb = sw->useCopy && (sw->format == VK_FORMAT_R8G8B8A8_SRGB);
    sw->workerStop = false;
    sw->workerBusy = false;
    sw->jobQueue.clear();
    sw->currSlot = 0;
    sw->prevSlot = 0;
    sw->lastOutSlot = -1;
    sw->amdPaceStop = false;
    sw->amdPaceBusy = false;
    sw->amdPaceQ.clear();
    sw->amdPaceThread = std::thread(amdPaceLoop, sw);
    sw->npuUse3x = (g_cfg.preset == "40to120");
    sw->workerThread = std::thread(vkSwapWorkerLoop, sw);
    sw->pipeReady = true;
    LOGI("VK Pure-NPU Direct-to-Swapchain FP16 2x/3x READY (%ux%u -> %ux%u, fmt=%d srgb=%d, imgs=%zu, up=%s, preset=%s",
         sw->inExtent.width, sw->inExtent.height, sw->extent.width, sw->extent.height,
         static_cast<int>(sw->format), sw->directOutSrgb ? 1 : 0, sw->images.size(), g_cfg.upscale.c_str(), g_cfg.preset.c_str());
    return true;
}

static void amdPaceLoop(VkSwapState* sw) {
    setpriority(PRIO_PROCESS, 0, -10);
    VkDevState* d = sw->dev;
    while (true) {
        VkSwapState::AmdPaceBatch batch{};
        {
            std::unique_lock<std::mutex> lk(sw->amdPaceMtx);
            sw->amdPaceCv.wait(lk, [&]() { return !sw->amdPaceQ.empty() || sw->amdPaceStop; });
            if (sw->amdPaceStop && sw->amdPaceQ.empty()) break;
            batch = sw->amdPaceQ.front();
            sw->amdPaceQ.pop_front();
            sw->amdPaceBusy = true;
        }

        // Wait until the GPU actually finishes rendering Synth0 so pacing never collapses onto 1 VSync
        if (batch.fence && d && d->waitForFences) {
            d->waitForFences(d->device, 1, &batch.fence, VK_TRUE, 60'000'000ULL);
        }
        int64_t baseNs = nowNs();

        for (uint32_t i = 0; i < batch.count; ++i) {
            int64_t dueNs = baseNs + batch.stepNs * static_cast<int64_t>(i + 1);
            {
                std::unique_lock<std::mutex> lk(sw->amdPaceMtx);
                while (!sw->amdPaceStop && sw->amdPaceQ.empty()) {
                    int64_t rem = dueNs - nowNs();
                    if (rem <= 600'000LL) break;
                    sw->amdPaceCv.wait_for(lk, std::chrono::nanoseconds(rem));
                }
            }
            VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            if (batch.waitSem[i] != VK_NULL_HANDLE) {
                pi.waitSemaphoreCount = 1u;
                pi.pWaitSemaphores = &batch.waitSem[i];
            }
            pi.swapchainCount = 1u;
            pi.pSwapchains = &sw->handle;
            pi.pImageIndices = &batch.imgIdx[i];
            std::lock_guard<std::mutex> qlk(*batch.queueMtx);
            batch.realPresent(batch.queue, &pi);
        }

        {
            std::lock_guard<std::mutex> lk(sw->amdPaceMtx);
            sw->amdPaceBusy = false;
        }
        sw->amdPaceCv.notify_all();
    }
}

static void flushAmdPacer(VkSwapState* sw) {
    if (!sw || (!sw->amdReady && !sw->directNpuReady)) return;
    std::unique_lock<std::mutex> lk(sw->amdPaceMtx);
    if (!sw->amdPaceQ.empty() || sw->amdPaceBusy) {
        sw->amdPaceCv.notify_all();
        sw->amdPaceCv.wait(lk, [&]() { return (sw->amdPaceQ.empty() && !sw->amdPaceBusy) || sw->amdPaceStop; });
    }
}

static bool initAmdGpuPipe(VkSwapState* sw, uint32_t qFamily) {
    VkDevState* d = sw->dev;
    if (!d || !sw->canTransfer || sw->extent.width < 64 || sw->extent.height < 64) return false;
    if (!d->createBuffer || !d->destroyBuffer || !d->getBufferMemoryRequirements || !d->bindBufferMemory ||
        !d->mapMemory || !d->unmapMemory || !d->cmdClearColorImage ||
        !d->createImage || !d->destroyImage || !d->getImageMemoryRequirements ||
        !d->allocateMemory || !d->freeMemory || !d->bindImageMemory ||
        !d->createImageView || !d->destroyImageView || !d->createSampler || !d->destroySampler ||
        !d->createShaderModule || !d->destroyShaderModule ||
        !d->createDescriptorSetLayout || !d->destroyDescriptorSetLayout ||
        !d->createPipelineLayout || !d->destroyPipelineLayout ||
        !d->createComputePipelines || !d->destroyPipeline ||
        !d->createDescriptorPool || !d->destroyDescriptorPool ||
        !d->allocateDescriptorSets || !d->updateDescriptorSets ||
        !d->createCommandPool || !d->destroyCommandPool ||
        !d->allocateCommandBuffers || !d->beginCommandBuffer || !d->endCommandBuffer || !d->resetCommandBuffer ||
        !d->createSemaphore || !d->destroySemaphore ||
        !d->createFence || !d->destroyFence || !d->waitForFences || !d->resetFences ||
        !d->cmdPipelineBarrier || !d->cmdBlitImage ||
        !d->cmdBindPipeline || !d->cmdBindDescriptorSets || !d->cmdPushConstants || !d->cmdDispatch) {
        LOGW("Skip in-process AMD OF pipe: missing required VkDevice function pointers");
        return false;
    }

    auto& f = sw->amdFns;
    f = {};
    f.createBuffer = d->createBuffer;
    f.destroyBuffer = d->destroyBuffer;
    f.getBufferMemoryRequirements = d->getBufferMemoryRequirements;
    f.bindBufferMemory = d->bindBufferMemory;
    f.mapMemory = d->mapMemory;
    f.unmapMemory = d->unmapMemory;
    f.cmdClearColorImage = d->cmdClearColorImage;
    f.createImage = d->createImage;
    f.destroyImage = d->destroyImage;
    f.getImageMemoryRequirements = d->getImageMemoryRequirements;
    f.allocateMemory = d->allocateMemory;
    f.freeMemory = d->freeMemory;
    f.bindImageMemory = d->bindImageMemory;
    f.createImageView = d->createImageView;
    f.destroyImageView = d->destroyImageView;
    f.createSampler = d->createSampler;
    f.destroySampler = d->destroySampler;
    f.createShaderModule = d->createShaderModule;
    f.destroyShaderModule = d->destroyShaderModule;
    f.createDescriptorSetLayout = d->createDescriptorSetLayout;
    f.destroyDescriptorSetLayout = d->destroyDescriptorSetLayout;
    f.createPipelineLayout = d->createPipelineLayout;
    f.destroyPipelineLayout = d->destroyPipelineLayout;
    f.createComputePipelines = d->createComputePipelines;
    f.destroyPipeline = d->destroyPipeline;
    f.createDescriptorPool = d->createDescriptorPool;
    f.destroyDescriptorPool = d->destroyDescriptorPool;
    f.allocateDescriptorSets = d->allocateDescriptorSets;
    f.updateDescriptorSets = d->updateDescriptorSets;
    f.createCommandPool = d->createCommandPool;
    f.destroyCommandPool = d->destroyCommandPool;
    f.allocateCommandBuffers = d->allocateCommandBuffers;
    f.beginCommandBuffer = d->beginCommandBuffer;
    f.endCommandBuffer = d->endCommandBuffer;
    f.resetCommandBuffer = d->resetCommandBuffer;
    f.createSemaphore = d->createSemaphore;
    f.destroySemaphore = d->destroySemaphore;
    f.createFence = d->createFence;
    f.destroyFence = d->destroyFence;
    f.waitForFences = d->waitForFences;
    f.resetFences = d->resetFences;
    f.cmdPipelineBarrier = d->cmdPipelineBarrier;
    f.cmdCopyImage = d->cmdCopyImage;
    f.cmdBlitImage = d->cmdBlitImage;
    f.cmdBindPipeline = d->cmdBindPipeline;
    f.cmdBindDescriptorSets = d->cmdBindDescriptorSets;
    f.cmdPushConstants = d->cmdPushConstants;
    f.cmdDispatch = d->cmdDispatch;

    if (!sw->amdPipe.init(d->device, sw->amdFns, d->memProps, qFamily, sw->extent.width, sw->extent.height)) {
        sw->amdPipe.destroy();
        LOGW("In-process AMD FidelityFX Optical Flow init failed");
        return false;
    }

    sw->amdPaceStop = false;
    sw->amdPaceBusy = false;
    sw->amdPaceQ.clear();
    sw->amdPaceThread = std::thread(amdPaceLoop, sw);
    sw->amdReady = true;
    sw->amdUse3x = (g_cfg.preset == "40to120");
    sw->pipeReady = true;
    LOGI("VK In-Process AMD FidelityFX Optical Flow v1.1.4 (%u-level) + Adaptive 2x/3x READY (%ux%u, imgs=%zu, copy=%d, present=%d, preset=%s)",
         sw->amdPipe.pyrLevels(), sw->extent.width, sw->extent.height,
         sw->images.size(), sw->useCopy ? 1 : 0, static_cast<int>(sw->presentMode), g_cfg.preset.c_str());
    return true;
}

static bool initSwapPipe(VkSwapState* sw, uint32_t qFamily) {
    sw->pipeTried = true;
    VkDevState* d = sw->dev;
    if (g_cfg.backend == "gpu") {
        if (initAmdGpuPipe(sw, qFamily)) return true;
    }
    if (!d || !d->canImportAhb || !sw->canTransfer || sw->extent.width < 64 || sw->extent.height < 64) {
        g_lastFailReason = (!d || !d->canImportAhb) ? "no_ahb" : (!sw->canTransfer ? "no_xfer" : "small");
        LOGW("Skip VK NPU pipe init: canImportAhb=%d canTransfer=%d ext=%ux%u why=%s",
             d ? (int)d->canImportAhb : 0, (int)sw->canTransfer, sw->extent.width, sw->extent.height, g_lastFailReason);
        return false;
    }

    // Prefer Pure-NPU + Direct-to-Swapchain FP16 2x/3x (0% GPU in fgmtkd, CacheFlushHint=1, non-blocking pacer)
    if (initDirectNpuPipe(sw, qFamily)) {
        return true;
    }
    destroySwapPipe(sw);
    for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) {
        if (!createAhbVkImage(d, sw->inExtent.width, sw->inExtent.height,
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, sw->inImg[i])) {
            g_lastFailReason = "ahb_alloc";
            LOGW("Failed to create input AHB VkImage[%u] (%ux%u)", i, sw->extent.width, sw->extent.height);
            destroySwapPipe(sw);
            return false;
        }
    }
    if (!createAhbVkImage(d, sw->inExtent.width, sw->inExtent.height,
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, sw->outImg)) {
        g_lastFailReason = "ahb_alloc";
        LOGW("Failed to create output AHB VkImage (%ux%u)", sw->extent.width, sw->extent.height);
        destroySwapPipe(sw);
        return false;
    }

    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = qFamily;
    if (d->createCommandPool(d->device, &pci, nullptr, &sw->cmdPoolIn) != VK_SUCCESS ||
        d->createCommandPool(d->device, &pci, nullptr, &sw->cmdPoolOut) != VK_SUCCESS) {
        destroySwapPipe(sw);
        return false;
    }
    VkCommandBufferAllocateInfo caiIn{};
    caiIn.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    caiIn.commandPool = sw->cmdPoolIn;
    caiIn.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    caiIn.commandBufferCount = VkSwapState::kSlots;
    if (d->allocateCommandBuffers(d->device, &caiIn, sw->cmdCopyIn) != VK_SUCCESS) {
        destroySwapPipe(sw);
        return false;
    }
    VkCommandBuffer outBufs[VkSwapState::kSlots * 2]{};
    VkCommandBufferAllocateInfo caiOut{};
    caiOut.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    caiOut.commandPool = sw->cmdPoolOut;
    caiOut.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    caiOut.commandBufferCount = VkSwapState::kSlots * 2;
    if (d->allocateCommandBuffers(d->device, &caiOut, outBufs) != VK_SUCCESS) {
        destroySwapPipe(sw);
        return false;
    }
    for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) {
        sw->cmdCopyOut[i] = outBufs[i];
        sw->cmdRealOut[i] = outBufs[VkSwapState::kSlots + i];
    }

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
    for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) {
        if (d->createFence(d->device, &fci, nullptr, &sw->fenceIn[i]) != VK_SUCCESS ||
            d->createFence(d->device, &fci, nullptr, &sw->fenceOut[i]) != VK_SUCCESS ||
            d->createFence(d->device, &fci, nullptr, &sw->fenceReal[i]) != VK_SUCCESS ||
            d->createSemaphore(d->device, &sci, nullptr, &sw->semSynthAcq[i]) != VK_SUCCESS ||
            d->createSemaphore(d->device, &sci, nullptr, &sw->semSynthDone[i]) != VK_SUCCESS ||
            d->createSemaphore(d->device, &sci, nullptr, &sw->semRealDone[i]) != VK_SUCCESS) {
            destroySwapPipe(sw);
            return false;
        }
    }

    if (g_cfg.upscale == "sgsr1" && d->createImageView && d->createSampler && d->createShaderModule &&
        d->createDescriptorSetLayout && d->createPipelineLayout && d->createComputePipelines &&
        d->createDescriptorPool && d->allocateDescriptorSets && d->updateDescriptorSets &&
        d->getImageMemoryRequirements && d->cmdBindPipeline && d->cmdBindDescriptorSets &&
        d->cmdPushConstants && d->cmdDispatch) {
        auto makeView = [&](VkImage img) -> VkImageView {
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            ivci.image = img;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageView v = VK_NULL_HANDLE;
            return (d->createImageView(d->device, &ivci, nullptr, &v) == VK_SUCCESS) ? v : VK_NULL_HANDLE;
        };

        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {sw->extent.width, sw->extent.height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        bool sOk = (d->createImage(d->device, &ici, nullptr, &sw->sgsrOutImg) == VK_SUCCESS);
        if (sOk) {
            VkMemoryRequirements mr{};
            d->getImageMemoryRequirements(d->device, sw->sgsrOutImg, &mr);
            uint32_t mType = d->findMemType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mType == UINT32_MAX) mType = d->findMemType(mr.memoryTypeBits, 0);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = mr.size;
            mai.memoryTypeIndex = mType;
            sOk = (mType != UINT32_MAX &&
                   d->allocateMemory(d->device, &mai, nullptr, &sw->sgsrOutMem) == VK_SUCCESS &&
                   d->bindImageMemory(d->device, sw->sgsrOutImg, sw->sgsrOutMem, 0) == VK_SUCCESS);
        }
        if (sOk) {
            sw->sgsrOutView = makeView(sw->sgsrOutImg);
            for (uint32_t i = 0; i < VkSwapState::kSlots; ++i) sw->inView[i] = makeView(sw->inImg[i].image);
            sw->outView = makeView(sw->outImg.image);
            VkSamplerCreateInfo smci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            smci.magFilter = VK_FILTER_LINEAR;
            smci.minFilter = VK_FILTER_LINEAR;
            smci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            smci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            smci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sOk = (sw->sgsrOutView && sw->inView[0] && sw->inView[1] && sw->inView[2] && sw->outView &&
                   d->createSampler(d->device, &smci, nullptr, &sw->sgsrSampler) == VK_SUCCESS);
        }
        if (sOk) {
            VkDescriptorSetLayoutBinding binds[2]{};
            binds[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            binds[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dslci.bindingCount = 2;
            dslci.pBindings = binds;
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SgsrPushConstants)};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            plci.setLayoutCount = 1;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges = &pcr;

            VkShaderModuleCreateInfo smodci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smodci.codeSize = sizeof(sgsr1_spv);
            smodci.pCode = sgsr1_spv;
            VkShaderModule smod = VK_NULL_HANDLE;

            sOk = (d->createDescriptorSetLayout(d->device, &dslci, nullptr, &sw->sgsrDsl) == VK_SUCCESS);
            if (sOk) {
                plci.pSetLayouts = &sw->sgsrDsl;
                sOk = (d->createPipelineLayout(d->device, &plci, nullptr, &sw->sgsrPipeLayout) == VK_SUCCESS &&
                       d->createShaderModule(d->device, &smodci, nullptr, &smod) == VK_SUCCESS);
            }
            if (sOk) {
                VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                              VK_SHADER_STAGE_COMPUTE_BIT, smod, "main", nullptr};
                cpci.layout = sw->sgsrPipeLayout;
                sOk = (d->createComputePipelines(d->device, VK_NULL_HANDLE, 1, &cpci, nullptr, &sw->sgsrPipe) == VK_SUCCESS);
            }
            if (smod) d->destroyShaderModule(d->device, smod, nullptr);
        }
        if (sOk) {
            VkDescriptorPoolSize psizes[2]{
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4}
            };
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            dpci.maxSets = 4;
            dpci.poolSizeCount = 2;
            dpci.pPoolSizes = psizes;
            VkDescriptorSetLayout dsls[4]{sw->sgsrDsl, sw->sgsrDsl, sw->sgsrDsl, sw->sgsrDsl};
            VkDescriptorSet dsets[4]{};
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dsai.descriptorSetCount = 4;
            dsai.pSetLayouts = dsls;
            sOk = (d->createDescriptorPool(d->device, &dpci, nullptr, &sw->sgsrDescPool) == VK_SUCCESS);
            if (sOk) {
                dsai.descriptorPool = sw->sgsrDescPool;
                sOk = (d->allocateDescriptorSets(d->device, &dsai, dsets) == VK_SUCCESS);
            }
            if (sOk) {
                sw->sgsrDsIn[0] = dsets[0];
                sw->sgsrDsIn[1] = dsets[1];
                sw->sgsrDsIn[2] = dsets[2];
                sw->sgsrDsOut   = dsets[3];
                VkImageView srcViews[4]{sw->inView[0], sw->inView[1], sw->inView[2], sw->outView};
                for (int i = 0; i < 4; ++i) {
                    VkDescriptorImageInfo diSrc{sw->sgsrSampler, srcViews[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                    VkDescriptorImageInfo diDst{VK_NULL_HANDLE, sw->sgsrOutView, VK_IMAGE_LAYOUT_GENERAL};
                    VkWriteDescriptorSet wds[2]{};
                    wds[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[i], 0, 0, 1,
                              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diSrc, nullptr, nullptr};
                    wds[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[i], 1, 0, 1,
                              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diDst, nullptr, nullptr};
                    d->updateDescriptorSets(d->device, 2, wds, 0, nullptr);
                }
                sw->sgsrReady = true;
                LOGI("Qualcomm SGSR v1 in-process compute pipeline READY (%ux%u -> %ux%u, sharp=%.2f)",
                     sw->inExtent.width, sw->inExtent.height, sw->extent.width, sw->extent.height, g_cfg.sharpness);
            }
        }
        if (!sOk) {
            LOGW("SGSR v1 compute pipeline init failed — falling back to direct copy");
        }
    }

    if (!g_npu.initSession(sw->inExtent.width, sw->inExtent.height,
                           sw->inImg[0].ahb, sw->inImg[1].ahb, sw->outImg.ahb, sw->inImg[2].ahb)) {
        destroySwapPipe(sw);
        return false;
    }

    sw->workerStop = false;
    sw->workerBusy = false;
    sw->jobQueue.clear();
    sw->currSlot = 0;
    sw->prevSlot = 0;
    sw->lastOutSlot = -1;
    sw->workerThread = std::thread(vkSwapWorkerLoop, sw);
    sw->pipeReady = true;
    LOGI("VK MDLA 5.0 NPU async pipeline READY (%ux%u, imgs=%zu, copy=%d, present=%d)",
         sw->extent.width, sw->extent.height, sw->images.size(), sw->useCopy ? 1 : 0, static_cast<int>(sw->presentMode));
    return true;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateInstance(
    const VkInstanceCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkInstance* pInstance) {
    if (!g_real_createInstance) {
        void* vk = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (vk) g_real_createInstance = reinterpret_cast<PFN_vkCreateInstance>(dlsym(vk, "vkCreateInstance"));
    }
    VkResult res = g_real_createInstance(pCreateInfo, pAllocator, pInstance);
    if (res == VK_SUCCESS && pInstance && *pInstance) {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        g_vkInstance = *pInstance;
        LOGI("Observed vkCreateInstance -> %p (unmodified, zero fallback)", *pInstance);
    }
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateDevice(
    VkPhysicalDevice physDev, const VkDeviceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkDevice* pDevice) {
    if (!g_real_createDevice && g_real_gipa && g_vkInstance) {
        g_real_createDevice = reinterpret_cast<PFN_vkCreateDevice>(g_real_gipa(g_vkInstance, "vkCreateDevice"));
    }
    if (!g_real_createDevice) return VK_ERROR_INITIALIZATION_FAILED;

    bool addedAhb = false;
    bool addedForeign = false;
    bool addedDisplayTiming = false;
    VkResult res = VK_ERROR_INITIALIZATION_FAILED;

    if (allowVulkan() && g_real_gipa && g_vkInstance && pCreateInfo) {
        auto fnEnumExt = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
            g_real_gipa(g_vkInstance, "vkEnumerateDeviceExtensionProperties"));
        static const char* const kAhbDeps[] = {
            "VK_KHR_get_memory_requirements2",
            "VK_KHR_dedicated_allocation",
            "VK_KHR_external_memory",
            "VK_KHR_bind_memory2",
            "VK_KHR_maintenance1",
            "VK_KHR_sampler_ycbcr_conversion",
            VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME,
            VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
            VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME,
        };
        std::unordered_set<std::string> availExts;
        if (fnEnumExt) {
            uint32_t n = 0;
            if (fnEnumExt(physDev, nullptr, &n, nullptr) == VK_SUCCESS && n > 0) {
                std::vector<VkExtensionProperties> props(n);
                if (fnEnumExt(physDev, nullptr, &n, props.data()) == VK_SUCCESS) {
                    for (const auto& ep : props) availExts.insert(ep.extensionName);
                }
            }
        }
        if (availExts.count(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME)) {
            std::vector<const char*> exts;
            std::unordered_set<std::string> enabledSet;
            exts.reserve(pCreateInfo->enabledExtensionCount + 9);
            for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
                const char* e = pCreateInfo->ppEnabledExtensionNames[i];
                exts.push_back(e);
                enabledSet.insert(e);
            }
            for (const char* dep : kAhbDeps) {
                if (availExts.count(dep) && !enabledSet.count(dep)) {
                    exts.push_back(dep);
                    enabledSet.insert(dep);
                }
            }
            VkDeviceCreateInfo modCi = *pCreateInfo;
            modCi.enabledExtensionCount = static_cast<uint32_t>(exts.size());
            modCi.ppEnabledExtensionNames = exts.data();
            if (g_cfg.upscale == "fsr4lite") {
                std::vector<const char*> fsrExts = exts;
                auto addFsrExt = [&](const char* e) {
                    if (availExts.count(e) && !enabledSet.count(e)) fsrExts.push_back(e);
                };
                addFsrExt("VK_KHR_shader_float16_int8");
                addFsrExt("VK_KHR_8bit_storage");
                addFsrExt("VK_KHR_16bit_storage");
                addFsrExt("VK_KHR_shader_integer_dot_product");

                bool hasF2 = false, hasV12 = false, hasV13 = false, hasF16I8 = false, has8Bit = false, hasDot = false;
                for (const auto* n = static_cast<const VkBaseInStructure*>(pCreateInfo->pNext); n; n = n->pNext) {
                    if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) hasF2 = true;
                    else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) hasV12 = true;
                    else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES) hasV13 = true;
                    else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES) hasF16I8 = true;
                    else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES) has8Bit = true;
                    else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES) hasDot = true;
                }
                VkDeviceCreateInfo fsrCi = modCi;
                fsrCi.enabledExtensionCount = static_cast<uint32_t>(fsrExts.size());
                fsrCi.ppEnabledExtensionNames = fsrExts.data();

                VkPhysicalDeviceFeatures localFeats{};
                if (!hasF2) {
                    if (pCreateInfo->pEnabledFeatures) localFeats = *pCreateInfo->pEnabledFeatures;
                    localFeats.shaderStorageImageWriteWithoutFormat = VK_TRUE;
                    fsrCi.pEnabledFeatures = &localFeats;
                }
                VkPhysicalDeviceShaderFloat16Int8Features f16i8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
                f16i8.shaderFloat16 = VK_TRUE;
                f16i8.shaderInt8 = VK_TRUE;
                VkPhysicalDevice8BitStorageFeatures s8bit{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
                s8bit.storageBuffer8BitAccess = VK_TRUE;
                VkPhysicalDeviceShaderIntegerDotProductFeatures dotf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
                dotf.shaderIntegerDotProduct = VK_TRUE;

                const void* chain = fsrCi.pNext;
                if (!hasV12 && !hasF16I8 && availExts.count("VK_KHR_shader_float16_int8")) {
                    f16i8.pNext = const_cast<void*>(chain); chain = &f16i8;
                }
                if (!hasV12 && !has8Bit && availExts.count("VK_KHR_8bit_storage")) {
                    s8bit.pNext = const_cast<void*>(chain); chain = &s8bit;
                }
                if (!hasV13 && !hasDot && availExts.count("VK_KHR_shader_integer_dot_product")) {
                    dotf.pNext = const_cast<void*>(chain); chain = &dotf;
                }
                fsrCi.pNext = chain;
                res = g_real_createDevice(physDev, &fsrCi, pAllocator, pDevice);
            }
            if (res != VK_SUCCESS) {
                res = g_real_createDevice(physDev, &modCi, pAllocator, pDevice);
            }
            if (res == VK_SUCCESS) {
                addedAhb = true;
                addedForeign = enabledSet.count(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME) > 0;
                addedDisplayTiming = enabledSet.count(VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME) > 0;
            }
        }
    }

    if (res != VK_SUCCESS) {
        res = g_real_createDevice(physDev, pCreateInfo, pAllocator, pDevice);
        addedAhb = false;
    }
    if (res != VK_SUCCESS || !pDevice || !*pDevice) return res;

    auto st = std::make_unique<VkDevState>();
    st->device = *pDevice;
    st->physDev = physDev;
    st->canImportAhb = addedAhb;
    st->hasForeignQueue = addedForeign;
    st->hasDisplayTiming = addedDisplayTiming;
    if (pCreateInfo && pCreateInfo->queueCreateInfoCount > 0 && pCreateInfo->pQueueCreateInfos) {
        st->defaultQueueFamily = pCreateInfo->pQueueCreateInfos[0].queueFamilyIndex;
    }

    PFN_vkGetDeviceProcAddr gdpa = g_real_gdpa;
    if (!gdpa && g_real_gipa && g_vkInstance) {
        gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(g_real_gipa(g_vkInstance, "vkGetDeviceProcAddr"));
    }
    if (!gdpa) {
        void* vk = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (vk) gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(dlsym(vk, "vkGetDeviceProcAddr"));
    }
    st->gdpa = gdpa;

    if (g_real_gipa && g_vkInstance) {
        auto fnMemProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            g_real_gipa(g_vkInstance, "vkGetPhysicalDeviceMemoryProperties"));
        if (fnMemProps) fnMemProps(physDev, &st->memProps);
    }

    auto loadD = [&](auto& fn, const char* name) {
        if (gdpa) fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(gdpa(*pDevice, name));
    };
    loadD(st->destroyDevice, "vkDestroyDevice");
    loadD(st->getDeviceQueue, "vkGetDeviceQueue");
    loadD(st->getDeviceQueue2, "vkGetDeviceQueue2");
    loadD(st->createSwapchain, "vkCreateSwapchainKHR");
    loadD(st->destroySwapchain, "vkDestroySwapchainKHR");
    loadD(st->getSwapchainImages, "vkGetSwapchainImagesKHR");
    loadD(st->acquireNextImage, "vkAcquireNextImageKHR");
    loadD(st->queuePresent, "vkQueuePresentKHR");
    loadD(st->queueSubmit, "vkQueueSubmit");
#ifdef VK_VERSION_1_3
    loadD(st->queueSubmit2, "vkQueueSubmit2");
#endif
    loadD(st->queueWaitIdle, "vkQueueWaitIdle");
    loadD(st->deviceWaitIdle, "vkDeviceWaitIdle");
    loadD(st->createCommandPool, "vkCreateCommandPool");
    loadD(st->destroyCommandPool, "vkDestroyCommandPool");
    loadD(st->allocateCommandBuffers, "vkAllocateCommandBuffers");
    loadD(st->resetCommandBuffer, "vkResetCommandBuffer");
    loadD(st->beginCommandBuffer, "vkBeginCommandBuffer");
    loadD(st->endCommandBuffer, "vkEndCommandBuffer");
    loadD(st->cmdPipelineBarrier, "vkCmdPipelineBarrier");
    loadD(st->cmdCopyImage, "vkCmdCopyImage");
    loadD(st->getImageMemoryRequirements, "vkGetImageMemoryRequirements");
    loadD(st->createImageView, "vkCreateImageView");
    loadD(st->destroyImageView, "vkDestroyImageView");
    loadD(st->createSampler, "vkCreateSampler");
    loadD(st->destroySampler, "vkDestroySampler");
    loadD(st->createShaderModule, "vkCreateShaderModule");
    loadD(st->destroyShaderModule, "vkDestroyShaderModule");
    loadD(st->createDescriptorSetLayout, "vkCreateDescriptorSetLayout");
    loadD(st->destroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout");
    loadD(st->createPipelineLayout, "vkCreatePipelineLayout");
    loadD(st->destroyPipelineLayout, "vkDestroyPipelineLayout");
    loadD(st->createComputePipelines, "vkCreateComputePipelines");
    loadD(st->destroyPipeline, "vkDestroyPipeline");
    loadD(st->createDescriptorPool, "vkCreateDescriptorPool");
    loadD(st->destroyDescriptorPool, "vkDestroyDescriptorPool");
    loadD(st->allocateDescriptorSets, "vkAllocateDescriptorSets");
    loadD(st->updateDescriptorSets, "vkUpdateDescriptorSets");
    loadD(st->cmdBindPipeline, "vkCmdBindPipeline");
    loadD(st->cmdBindDescriptorSets, "vkCmdBindDescriptorSets");
    loadD(st->cmdPushConstants, "vkCmdPushConstants");
    loadD(st->cmdDispatch, "vkCmdDispatch");
    loadD(st->createBuffer, "vkCreateBuffer");
    loadD(st->destroyBuffer, "vkDestroyBuffer");
    loadD(st->getBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
    loadD(st->bindBufferMemory, "vkBindBufferMemory");
    loadD(st->createRenderPass, "vkCreateRenderPass");
    loadD(st->destroyRenderPass, "vkDestroyRenderPass");
    loadD(st->createFramebuffer, "vkCreateFramebuffer");
    loadD(st->destroyFramebuffer, "vkDestroyFramebuffer");
    loadD(st->createGraphicsPipelines, "vkCreateGraphicsPipelines");
    loadD(st->cmdBeginRenderPass, "vkCmdBeginRenderPass");
    loadD(st->cmdEndRenderPass, "vkCmdEndRenderPass");
    loadD(st->cmdSetViewport, "vkCmdSetViewport");
    loadD(st->cmdSetScissor, "vkCmdSetScissor");
    loadD(st->cmdDraw, "vkCmdDraw");
    loadD(st->mapMemory, "vkMapMemory");
    loadD(st->unmapMemory, "vkUnmapMemory");
    loadD(st->cmdClearColorImage, "vkCmdClearColorImage");
    loadD(st->cmdBlitImage, "vkCmdBlitImage");
    loadD(st->createFence, "vkCreateFence");
    loadD(st->destroyFence, "vkDestroyFence");
    loadD(st->waitForFences, "vkWaitForFences");
    loadD(st->resetFences, "vkResetFences");
    loadD(st->createSemaphore, "vkCreateSemaphore");
    loadD(st->destroySemaphore, "vkDestroySemaphore");
    loadD(st->createImage, "vkCreateImage");
    loadD(st->destroyImage, "vkDestroyImage");
    loadD(st->allocateMemory, "vkAllocateMemory");
    loadD(st->freeMemory, "vkFreeMemory");
    loadD(st->bindImageMemory, "vkBindImageMemory");
    loadD(st->getAhbProps, "vkGetAndroidHardwareBufferPropertiesANDROID");
    loadD(st->getRefreshCycleDuration, "vkGetRefreshCycleDurationGOOGLE");
    if (!st->getAhbProps) st->canImportAhb = false;

    LOGI("Hooked vkCreateDevice -> %p (canImportAhb=%d foreign=%d displayTiming=%d)",
         *pDevice, st->canImportAhb ? 1 : 0, st->hasForeignQueue ? 1 : 0, st->hasDisplayTiming ? 1 : 0);
    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        g_vkDevs[*pDevice] = std::move(st);
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL hook_vkDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
    PFN_vkDestroyDevice realFn = g_real_destroyDevice;
    std::vector<std::unique_ptr<VkSwapState>> swapsToDestroy;
    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        auto it = g_vkDevs.find(device);
        if (it != g_vkDevs.end()) {
            VkDevState* d = it->second.get();
            if (d->destroyDevice) realFn = d->destroyDevice;
            for (auto sit = g_vkSwaps.begin(); sit != g_vkSwaps.end();) {
                if (sit->second->dev == d) {
                    swapsToDestroy.push_back(std::move(sit->second));
                    sit = g_vkSwaps.erase(sit);
                } else {
                    ++sit;
                }
            }
        }
    }
    for (auto& sw : swapsToDestroy) destroySwapPipe(sw.get());
    swapsToDestroy.clear();

    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        auto it = g_vkDevs.find(device);
        if (it != g_vkDevs.end()) {
            VkDevState* d = it->second.get();
            for (auto qit = g_vkQueueToDev.begin(); qit != g_vkQueueToDev.end();) {
                if (qit->second == d) qit = g_vkQueueToDev.erase(qit);
                else ++qit;
            }
            g_vkDevs.erase(it);
        }
    }
    if (realFn) realFn(device, pAllocator);
}

static VKAPI_ATTR void VKAPI_CALL hook_vkGetDeviceQueue(
    VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue* pQueue) {
    VkDevState* d = nullptr;
    PFN_vkGetDeviceQueue realFn = g_real_getDeviceQueue;
    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        auto it = g_vkDevs.find(device);
        if (it != g_vkDevs.end()) {
            d = it->second.get();
            if (d->getDeviceQueue) realFn = d->getDeviceQueue;
        }
    }
    if (realFn) realFn(device, queueFamilyIndex, queueIndex, pQueue);
    if (d && pQueue && *pQueue) {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        d->queueFamilies[*pQueue] = queueFamilyIndex;
        d->getQueueMtxLocked(*pQueue);
        g_vkQueueToDev[*pQueue] = d;
    }
}

static VKAPI_ATTR void VKAPI_CALL hook_vkGetDeviceQueue2(
    VkDevice device, const VkDeviceQueueInfo2* pQueueInfo, VkQueue* pQueue) {
    VkDevState* d = nullptr;
    PFN_vkGetDeviceQueue2 realFn = g_real_getDeviceQueue2;
    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        auto it = g_vkDevs.find(device);
        if (it != g_vkDevs.end()) {
            d = it->second.get();
            if (d->getDeviceQueue2) realFn = d->getDeviceQueue2;
        }
    }
    if (realFn) realFn(device, pQueueInfo, pQueue);
    if (d && pQueueInfo && pQueue && *pQueue) {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        d->queueFamilies[*pQueue] = pQueueInfo->queueFamilyIndex;
        d->getQueueMtxLocked(*pQueue);
        g_vkQueueToDev[*pQueue] = d;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueueSubmit(
    VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits, VkFence fence) {
    PFN_vkQueueSubmit realFn = g_real_queueSubmit;
    std::mutex* qMtx = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        auto it = g_vkQueueToDev.find(queue);
        if (it != g_vkQueueToDev.end()) {
            if (it->second->queueSubmit) realFn = it->second->queueSubmit;
            qMtx = it->second->getQueueMtxLocked(queue);
        }
    }
    if (!realFn) return VK_ERROR_DEVICE_LOST;
    if (qMtx) {
        std::lock_guard<std::mutex> qlk(*qMtx);
        return realFn(queue, submitCount, pSubmits, fence);
    }
    return realFn(queue, submitCount, pSubmits, fence);
}

#ifdef VK_VERSION_1_3
static VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueueSubmit2(
    VkQueue queue, uint32_t submitCount, const VkSubmitInfo2* pSubmits, VkFence fence) {
    PFN_vkQueueSubmit2 realFn = g_real_queueSubmit2;
    std::mutex* qMtx = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        auto it = g_vkQueueToDev.find(queue);
        if (it != g_vkQueueToDev.end()) {
            if (it->second->queueSubmit2) realFn = it->second->queueSubmit2;
            qMtx = it->second->getQueueMtxLocked(queue);
        }
    }
    if (!realFn) return VK_ERROR_DEVICE_LOST;
    if (qMtx) {
        std::lock_guard<std::mutex> qlk(*qMtx);
        return realFn(queue, submitCount, pSubmits, fence);
    }
    return realFn(queue, submitCount, pSubmits, fence);
}
#endif

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueueWaitIdle(VkQueue queue) {
    PFN_vkQueueWaitIdle realFn = g_real_queueWaitIdle;
    std::mutex* qMtx = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        auto it = g_vkQueueToDev.find(queue);
        if (it != g_vkQueueToDev.end()) {
            if (it->second->queueWaitIdle) realFn = it->second->queueWaitIdle;
            qMtx = it->second->getQueueMtxLocked(queue);
        }
    }
    if (!realFn) return VK_ERROR_DEVICE_LOST;
    if (qMtx) {
        std::lock_guard<std::mutex> qlk(*qMtx);
        return realFn(queue);
    }
    return realFn(queue);
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateSwapchainKHR(
    VkDevice device, const VkSwapchainCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSwapchainKHR* pSwapchain) {
    VkDevState* d = nullptr;
    PFN_vkCreateSwapchainKHR realFn = g_real_createSwapchain;
    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        auto it = g_vkDevs.find(device);
        if (it != g_vkDevs.end()) {
            d = it->second.get();
            if (d->createSwapchain) realFn = d->createSwapchain;
        }
    }
    if (!realFn) return VK_ERROR_INITIALIZATION_FAILED;

    VkSwapchainCreateInfoKHR modCi = *pCreateInfo;
    bool canXfer = false;
    if (d && allowVulkan()) {
        VkSurfaceCapabilitiesKHR caps{};
        bool haveCaps = false;
        if (g_real_gipa && g_vkInstance) {
            auto fnCaps = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(
                g_real_gipa(g_vkInstance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));
            if (fnCaps && fnCaps(d->physDev, modCi.surface, &caps) == VK_SUCCESS) haveCaps = true;
        }
        if (!haveCaps || ((caps.supportedUsageFlags & (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) ==
                          (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT))) {
            modCi.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            canXfer = true;
        }
        if (!haveCaps || (caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
            modCi.imageUsage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        }
        if (g_cfg.swapImgs != "app") {
            uint32_t targetImgs = 9u;
            if (g_cfg.swapImgs == "8") targetImgs = 8u;
            else if (g_cfg.swapImgs == "6") targetImgs = 6u;
            else if (g_cfg.swapImgs == "4") targetImgs = 4u;
            uint32_t wantCnt = std::max<uint32_t>(modCi.minImageCount, targetImgs);
            if (haveCaps && caps.maxImageCount > 0) wantCnt = std::min(wantCnt, caps.maxImageCount);
            modCi.minImageCount = wantCnt;
        }
        if (g_cfg.forcePresentMode) modCi.presentMode = g_cfg.forcedPresentMode;
        if ((g_cfg.upscale == "sgsr1" || g_cfg.upscale == "fsr4lite") && g_cfg.outRes != "game" && haveCaps &&
            caps.currentExtent.width != 0xFFFFFFFFu && caps.currentExtent.height != 0xFFFFFFFFu) {
            VkExtent2D target = caps.currentExtent;
            uint32_t capLong = (g_cfg.outRes == "1080p") ? 1920u : (g_cfg.outRes == "900p" ? 1600u : 0u);
            if (capLong > 0u) {
                uint32_t curLong = std::max(target.width, target.height);
                if (curLong > capLong) {
                    double scale = static_cast<double>(capLong) / static_cast<double>(curLong);
                    target.width  = static_cast<uint32_t>(target.width  * scale + 0.5) & ~1u;
                    target.height = static_cast<uint32_t>(target.height * scale + 0.5) & ~1u;
                }
            }
            target.width  = std::clamp(target.width,  caps.minImageExtent.width,  caps.maxImageExtent.width);
            target.height = std::clamp(target.height, caps.minImageExtent.height, caps.maxImageExtent.height);
            if (target.width > modCi.imageExtent.width && target.height > modCi.imageExtent.height) {
                modCi.imageExtent = target;
            }
        }
    }

    VkResult res = realFn(device, &modCi, pAllocator, pSwapchain);
    if (res != VK_SUCCESS) {
        modCi = *pCreateInfo;
        canXfer = (pCreateInfo->imageUsage & (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) ==
                  (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        res = realFn(device, pCreateInfo, pAllocator, pSwapchain);
    }
    if (res != VK_SUCCESS || !pSwapchain || !*pSwapchain || !d) return res;

    auto sw = std::make_unique<VkSwapState>();
    sw->dev = d;
    sw->handle = *pSwapchain;
    sw->inExtent = pCreateInfo->imageExtent;
    sw->extent = modCi.imageExtent;
    sw->format = pCreateInfo->imageFormat;
    sw->presentMode = modCi.presentMode;
    sw->canTransfer = canXfer;
    sw->canColorAttach = (modCi.imageUsage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0;
    sw->useCopy = (d->cmdCopyImage != nullptr) &&
                  (sw->format == VK_FORMAT_R8G8B8A8_UNORM || sw->format == VK_FORMAT_R8G8B8A8_SRGB);

    if (d->getSwapchainImages) {
        uint32_t cnt = 0;
        if (d->getSwapchainImages(device, *pSwapchain, &cnt, nullptr) == VK_SUCCESS && cnt > 0) {
            sw->images.resize(cnt);
            d->getSwapchainImages(device, *pSwapchain, &cnt, sw->images.data());
        }
    }
    sw->surface = modCi.surface;
    if (d->hasDisplayTiming && d->getRefreshCycleDuration) {
        VkRefreshCycleDurationGOOGLE rcd{};
        if (d->getRefreshCycleDuration(device, *pSwapchain, &rcd) == VK_SUCCESS &&
            rcd.refreshDuration >= 4'000'000ULL && rcd.refreshDuration <= 35'000'000ULL) {
            sw->refreshNs = static_cast<int64_t>(rcd.refreshDuration);
            sw->lastRefreshQueryNs = monoNowNs();
        }
    }
    boostSurfaceFrameRate(sw->surface, sw->refreshNs);
    LOGI("Swapchain hooked: %ux%u fmt=%d imgs=%zu present=%d canXfer=%d copy=%d refresh=%.2fms",
         sw->extent.width, sw->extent.height, static_cast<int>(sw->format),
         sw->images.size(), static_cast<int>(sw->presentMode), canXfer ? 1 : 0, sw->useCopy ? 1 : 0,
         static_cast<double>(sw->refreshNs) / 1e6);
    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        g_vkSwaps[*pSwapchain] = std::move(sw);
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL hook_vkDestroySwapchainKHR(
    VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* pAllocator) {
    PFN_vkDestroySwapchainKHR realFn = g_real_destroySwapchain;
    std::unique_ptr<VkSwapState> toDestroy;
    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        auto dit = g_vkDevs.find(device);
        if (dit != g_vkDevs.end() && dit->second->destroySwapchain) realFn = dit->second->destroySwapchain;
        auto sit = g_vkSwaps.find(swapchain);
        if (sit != g_vkSwaps.end()) {
            toDestroy = std::move(sit->second);
            g_vkSwaps.erase(sit);
        }
    }
    if (toDestroy) destroySwapPipe(toDestroy.get());
    if (realFn) realFn(device, swapchain, pAllocator);
}

static PFN_vkAcquireNextImageKHR g_real_acquireNextImage = nullptr;
static std::atomic<uint32_t> g_compatAcqRecov{0};

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkAcquireNextImageKHR(
    VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout,
    VkSemaphore semaphore, VkFence fence, uint32_t* pImageIndex) {
    PFN_vkAcquireNextImageKHR realFn = g_real_acquireNextImage;
    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        auto dit = g_vkDevs.find(device);
        if (dit != g_vkDevs.end() && dit->second->acquireNextImage) {
            realFn = dit->second->acquireNextImage;
        }
    }
    if (!realFn || realFn == hook_vkAcquireNextImageKHR) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = realFn(device, swapchain, timeout, semaphore, fence, pImageIndex);
    if ((res != VK_TIMEOUT && res != VK_NOT_READY) || g_cfg.swapImgs == "auto" || !allowVulkan()) {
        return res;
    }

    // Compat mode (swapimgs != auto): drain async worker & retry when BufferQueue returns -38 (VK_TIMEOUT)
    for (int attempt = 0; attempt < 40 && (res == VK_TIMEOUT || res == VK_NOT_READY); ++attempt) {
        VkSwapState* sw = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_vkMtx);
            auto sit = g_vkSwaps.find(swapchain);
            if (sit != g_vkSwaps.end()) sw = sit->second.get();
        }
        bool waitedWorker = false;
        if (sw) {
            std::unique_lock<std::mutex> wlk(sw->workerMtx);
            if (sw->workerBusy) {
                sw->workerCv.wait_for(wlk, std::chrono::milliseconds(25), [&]() { return !sw->workerBusy; });
                waitedWorker = true;
            }
        }
        if (!waitedWorker && sw) {
            std::unique_lock<std::mutex> plk(sw->amdPaceMtx);
            if (!sw->amdPaceQ.empty() || sw->amdPaceBusy) {
                sw->amdPaceCv.wait_for(plk, std::chrono::milliseconds(15));
                waitedWorker = true;
            }
        }
        if (!waitedWorker) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        res = realFn(device, swapchain, timeout, semaphore, fence, pImageIndex);
    }
    if (res == VK_SUCCESS || res == VK_SUBOPTIMAL_KHR) {
        g_compatAcqRecov.fetch_add(1, std::memory_order_relaxed);
        static int64_t s_lastLogNs = 0;
        int64_t now = monoNowNs();
        if (now - s_lastLogNs > 5'000'000'000LL) {
            s_lastLogNs = now;
            LOGI("Compat vkAcquireNextImageKHR recovered from VK_TIMEOUT");
        }
    }
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    VkDevState* d = nullptr;
    VkSwapState* sw = nullptr;
    std::mutex* qMtx = nullptr;
    uint32_t qFam = 0;
    PFN_vkQueuePresentKHR realFn = g_real_queuePresent;

    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        auto qit = g_vkQueueToDev.find(queue);
        if (qit != g_vkQueueToDev.end()) d = qit->second;
        if (pPresentInfo && pPresentInfo->swapchainCount == 1) {
            auto sit = g_vkSwaps.find(pPresentInfo->pSwapchains[0]);
            if (sit != g_vkSwaps.end()) {
                sw = sit->second.get();
                if (!d) d = sw->dev;
            }
        }
        if (d) {
            if (d->queuePresent) realFn = d->queuePresent;
            auto fit = d->queueFamilies.find(queue);
            qFam = (fit != d->queueFamilies.end()) ? fit->second : d->defaultQueueFamily;
            qMtx = d->getQueueMtxLocked(queue);
        }
    }

    if (!realFn) return VK_ERROR_DEVICE_LOST;
    auto passthrough = [&]() -> VkResult {
        if (qMtx) {
            std::lock_guard<std::mutex> qlk(*qMtx);
            return realFn(queue, pPresentInfo);
        }
        return realFn(queue, pPresentInfo);
    };

    if (!g_cfg.enabled || !allowVulkan() || !d || !sw || !qMtx || !pPresentInfo || pPresentInfo->swapchainCount != 1) {
        return passthrough();
    }

    uint32_t realIdx = pPresentInfo->pImageIndices[0];
    if (realIdx >= sw->images.size()) return passthrough();

    if (!sw->pipeReady && !sw->pipeTried) {
        initSwapPipe(sw, qFam);
    }
    if (!sw->pipeReady) {
        recordTelemetry("Vulkan", false, 0.0f, sw->extent.width, sw->extent.height, g_lastFailReason, sw->inExtent.width, sw->inExtent.height, (sw->fsr4Ready ? "FSR4" : ((sw->sgsrReady || (sw->directNpuReady && g_cfg.upscale == "sgsr1")) ? "SGSR1" : "off")));
        return passthrough();
    }

    // =========================================================================
    // FAST PATH: In-Process 7-Level AMD FidelityFX Optical Flow v1.1.4 + Adaptive 2x/3x FG
    // =========================================================================
    if (sw->amdReady) {
        flushAmdPacer(sw);

        {
            int64_t tChk = monoNowNs();
            if (tChk - sw->lastRefreshQueryNs > 2'000'000'000LL) {
                sw->lastRefreshQueryNs = tChk;
                if (d->hasDisplayTiming && d->getRefreshCycleDuration) {
                    VkRefreshCycleDurationGOOGLE rcd{};
                    if (d->getRefreshCycleDuration(d->device, sw->handle, &rcd) == VK_SUCCESS &&
                        rcd.refreshDuration >= 4'000'000ULL && rcd.refreshDuration <= 35'000'000ULL) {
                        sw->refreshNs = static_cast<int64_t>(rcd.refreshDuration);
                    }
                }
                boostSurfaceFrameRate(sw->surface, sw->refreshNs);
            }
        }

        // Drift-free input cadence cap (skip on auto and on native 1:1 60->120 FIFO)
        int64_t tNow = nowNs();
        bool fifoNativeHalf = (sw->presentMode == VK_PRESENT_MODE_FIFO_KHR) &&
                              (g_cfg.targetInputNs > 0) &&
                              (g_cfg.preset != "40to120") &&
                              (g_cfg.targetInputNs <= (sw->refreshNs * 215LL) / 100LL);
        if (g_cfg.targetInputNs > 0 && !fifoNativeHalf && sw->lastCapNs > 0) {
            int64_t targetNs = sw->lastCapNs + g_cfg.targetInputNs;
            int64_t rem = targetNs - tNow;
            if (rem > 1'000'000LL && rem < 28'000'000LL) {
                std::this_thread::sleep_for(std::chrono::nanoseconds(rem));
                tNow = nowNs();
                sw->lastCapNs = targetNs;
            } else {
                sw->lastCapNs = tNow;
            }
        } else {
            sw->lastCapNs = tNow;
        }

        if (sw->lastFrameNs > 0) {
            int64_t dt = std::clamp<int64_t>(tNow - sw->lastFrameNs, 6'000'000LL, 45'000'000LL);
            sw->smoothedDtNs = (sw->smoothedDtNs * 4LL + dt) / 5LL;
        }
        sw->lastFrameNs = tNow;

        double estInFps = 1e9 / static_cast<double>(std::max<int64_t>(sw->smoothedDtNs, 1'000'000LL));
        bool withinThresh = (g_cfg.targetInputNs > 0) || (estInFps >= g_cfg.minFps && estInFps <= g_cfg.maxFps);

        // Adaptive 2x / 3x multiplier selection with hysteresis
        uint32_t wantSynth = 0u;
        if (sw->amdPipe.hasHistory() && withinThresh && d->acquireNextImage) {
            if (g_cfg.preset == "40to120") {
                wantSynth = (sw->images.size() >= 6u) ? 2u : 1u;
            } else if (g_cfg.preset == "auto" && sw->refreshNs <= 10'500'000LL && sw->images.size() >= 6u) {
                if (!sw->amdUse3x && sw->smoothedDtNs >= 21'500'000LL) sw->amdUse3x = true;       // <= 46.5 FPS -> 3x (fills 120Hz)
                else if (sw->amdUse3x && sw->smoothedDtNs <= 19'500'000LL) sw->amdUse3x = false;  // >= 51.3 FPS -> 2x
                wantSynth = sw->amdUse3x ? 2u : 1u;
            } else {
                wantSynth = 1u;
            }
        }

        uint32_t slotIdx = 0;
        fgmtk_fsr3::FrameSlot& slot = sw->amdPipe.acquireSlot(slotIdx);

        uint32_t synthIdx[2]{UINT32_MAX, UINT32_MAX};
        VkImage synthImgs[2]{VK_NULL_HANDLE, VK_NULL_HANDLE};
        float synthTs[2]{0.5f, 0.5f};
        uint32_t synthCnt = 0u;
        const char* why = !sw->amdPipe.hasHistory() ? "warmup" : (!withinThresh ? "thresh" : "ok");

        if (wantSynth >= 1u) {
            VkResult a0 = d->acquireNextImage(d->device, sw->handle, 11'000'000ULL, slot.semSynthAcq, VK_NULL_HANDLE, &synthIdx[0]);
            if ((a0 == VK_SUCCESS || a0 == VK_SUBOPTIMAL_KHR) && synthIdx[0] < sw->images.size() && synthIdx[0] != realIdx) {
                synthImgs[0] = sw->images[synthIdx[0]];
                synthCnt = 1u;
                if (wantSynth == 2u) {
                    VkResult a1 = d->acquireNextImage(d->device, sw->handle, 11'000'000ULL, slot.semSynthAcq2, VK_NULL_HANDLE, &synthIdx[1]);
                    if ((a1 == VK_SUCCESS || a1 == VK_SUBOPTIMAL_KHR) && synthIdx[1] < sw->images.size() &&
                        synthIdx[1] != realIdx && synthIdx[1] != synthIdx[0]) {
                        synthImgs[1] = sw->images[synthIdx[1]];
                        synthCnt = 2u;
                    }
                }
            } else {
                why = "acq_fail";
            }
        }
        if (synthCnt == 2u) {
            synthTs[0] = 1.0f / 3.0f;
            synthTs[1] = 2.0f / 3.0f;
        } else {
            synthTs[0] = 0.5f;
        }

        uint32_t interpFlags = ((g_cfg.sharpness > 0.01f) ? 1u : 0u) | (g_cfg.splitWipe ? 2u : 0u);
        sw->amdPipe.recordMultiFrame(slot, slotIdx, sw->images[realIdx], synthImgs, synthTs, synthCnt,
                                     g_cfg.sharpness, interpFlags, sw->useCopy);

        std::vector<VkSemaphore> waits(pPresentInfo->pWaitSemaphores,
                                       pPresentInfo->pWaitSemaphores + pPresentInfo->waitSemaphoreCount);
        std::vector<VkPipelineStageFlags> stages(waits.size(), VK_PIPELINE_STAGE_TRANSFER_BIT);
        if (synthCnt >= 1u) {
            waits.push_back(slot.semSynthAcq);
            stages.push_back(VK_PIPELINE_STAGE_TRANSFER_BIT);
        }
        if (synthCnt >= 2u) {
            waits.push_back(slot.semSynthAcq2);
            stages.push_back(VK_PIPELINE_STAGE_TRANSFER_BIT);
        }

        VkSemaphore sigs[3] = {slot.semRealOut, slot.semSynthOut, slot.semSynthOut2};
        VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        sub.waitSemaphoreCount = static_cast<uint32_t>(waits.size());
        sub.pWaitSemaphores = waits.empty() ? nullptr : waits.data();
        sub.pWaitDstStageMask = stages.empty() ? nullptr : stages.data();
        sub.commandBufferCount = 1u;
        sub.pCommandBuffers = &slot.cmd;
        sub.signalSemaphoreCount = 1u + synthCnt;
        sub.pSignalSemaphores = sigs;

        int64_t effDtNs = (g_cfg.targetInputNs > 0) ? std::max(sw->smoothedDtNs, g_cfg.targetInputNs) : sw->smoothedDtNs;
        int64_t slotStepNs = effDtNs / static_cast<int64_t>(synthCnt + 1u);
        bool directFifo1to1 = (sw->presentMode == VK_PRESENT_MODE_FIFO_KHR) &&
                              (slotStepNs <= (sw->refreshNs * 118LL) / 100LL);

        VkResult presRes = VK_SUCCESS;
        {
            std::lock_guard<std::mutex> qlk(*qMtx);
            VkResult sr = d->queueSubmit(queue, 1, &sub, slot.fence);
            if (sr != VK_SUCCESS) {
                recordTelemetryMulti("Vulkan", 0u, 0.0f, sw->extent.width, sw->extent.height, "sub_fail",
                                     sw->extent.width, sw->extent.height, "off", "AMD-OF");
                return realFn(queue, pPresentInfo);
            }

            if (synthCnt == 0u) {
                VkPresentInfoKHR piReal{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                piReal.waitSemaphoreCount = 1u;
                piReal.pWaitSemaphores = &slot.semRealOut;
                piReal.swapchainCount = 1u;
                piReal.pSwapchains = &sw->handle;
                piReal.pImageIndices = &realIdx;
                presRes = realFn(queue, &piReal);
            } else if (directFifo1to1) {
                // 1 frame per VSync (60->120 2x or 38-44->114-120 3x): direct FIFO order = zero drops, exact 8.33ms scanout
                for (uint32_t i = 0; i < synthCnt; ++i) {
                    VkSemaphore sW = (i == 0u) ? slot.semSynthOut : slot.semSynthOut2;
                    VkPresentInfoKHR piS{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                    piS.waitSemaphoreCount = 1u;
                    piS.pWaitSemaphores = &sW;
                    piS.swapchainCount = 1u;
                    piS.pSwapchains = &sw->handle;
                    piS.pImageIndices = &synthIdx[i];
                    realFn(queue, &piS);
                }
                VkPresentInfoKHR piReal{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                piReal.waitSemaphoreCount = 1u;
                piReal.pWaitSemaphores = &slot.semRealOut;
                piReal.swapchainCount = 1u;
                piReal.pSwapchains = &sw->handle;
                piReal.pImageIndices = &realIdx;
                presRes = realFn(queue, &piReal);
            } else {
                // Spaced cadence (30->60, 45->90, or low-FPS 3x): present Synth0 now, pace Synth1 + Real on background thread
                VkPresentInfoKHR piS0{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                piS0.waitSemaphoreCount = 1u;
                piS0.pWaitSemaphores = &slot.semSynthOut;
                piS0.swapchainCount = 1u;
                piS0.pSwapchains = &sw->handle;
                piS0.pImageIndices = &synthIdx[0];
                presRes = realFn(queue, &piS0);

                VkSwapState::AmdPaceBatch batch{};
                batch.queue = queue;
                batch.queueMtx = qMtx;
                batch.realPresent = realFn;
                batch.fence = slot.fence;
                batch.stepNs = std::clamp<int64_t>(slotStepNs - 1'500'000LL, 4'500'000LL, 20'000'000LL);
                if (synthCnt == 2u) {
                    batch.count = 2u;
                    batch.imgIdx[0] = synthIdx[1];
                    batch.waitSem[0] = slot.semSynthOut2;
                    batch.imgIdx[1] = realIdx;
                    batch.waitSem[1] = slot.semRealOut;
                } else {
                    batch.count = 1u;
                    batch.imgIdx[0] = realIdx;
                    batch.waitSem[0] = slot.semRealOut;
                }
                {
                    std::lock_guard<std::mutex> plk(sw->amdPaceMtx);
                    sw->amdPaceQ.push_back(batch);
                }
                sw->amdPaceCv.notify_one();
            }
        }

        const char* engLabel = (synthCnt == 2u) ? "AMD-3X" : "AMD-2X";
        recordTelemetryMulti("Vulkan", synthCnt, 0.0f, sw->extent.width, sw->extent.height,
                             synthCnt > 0u ? "ok" : why, sw->extent.width, sw->extent.height, "off", engLabel);
        if (pPresentInfo->pResults) pPresentInfo->pResults[0] = presRes;
        return presRes;
    }

    // Tight in-flight depth (1 for Pure-NPU 2x/3x -> low touch latency + zero 3x swapchain starvation)
    const size_t maxInFlight = (!sw->directNpuReady && sw->images.size() >= 7u) ? 2u : 1u;
    {
        std::unique_lock<std::mutex> wlk(sw->workerMtx);
        sw->workerCv.wait(wlk, [&]() {
            size_t inflight = sw->jobQueue.size() + (sw->workerBusy ? 1u : 0u);
            return inflight < maxInFlight || sw->workerStop;
        });
    }

    // Drift-free input cadence cap (skip on auto, 60->120 FIFO, and 40->120 120Hz FIFO)
    int64_t tNow = nowNs();
    int64_t tCapStart = tNow;
    bool fifoNativeHalf = (sw->presentMode == VK_PRESENT_MODE_FIFO_KHR) &&
                          (g_cfg.targetInputNs > 0) &&
                          (((g_cfg.preset != "40to120") && (g_cfg.targetInputNs <= (sw->refreshNs * 215LL) / 100LL)) ||
                           ((g_cfg.preset == "40to120") && (sw->refreshNs <= 10'500'000LL)));
    if (g_cfg.targetInputNs > 0 && !fifoNativeHalf && sw->lastCapNs > 0) {
        int64_t targetNs = sw->lastCapNs + g_cfg.targetInputNs;
        int64_t rem = targetNs - tNow;
        if (rem > 1'000'000LL && rem < 28'000'000LL) {
            std::this_thread::sleep_for(std::chrono::nanoseconds(rem));
            tNow = nowNs();
            sw->lastCapNs = targetNs;
        } else {
            sw->lastCapNs = tNow;
        }
    } else {
        sw->lastCapNs = tNow;
    }

    int64_t perfCapNs = nowNs() - tCapStart;
    if (sw->lastFrameNs > 0) {
        int64_t dt = std::clamp<int64_t>(tNow - sw->lastFrameNs, 6'000'000LL, 45'000'000LL);
        sw->smoothedDtNs = (sw->smoothedDtNs * 4LL + dt) / 5LL;
    }
    sw->lastFrameNs = tNow;

    double estInFps = 1e9 / static_cast<double>(std::max<int64_t>(sw->smoothedDtNs, 1'000'000LL));
    bool withinThresh = (g_cfg.targetInputNs > 0) || (estInFps >= g_cfg.minFps && estInFps <= g_cfg.maxFps);
    int64_t halfDtNs = std::clamp<int64_t>(sw->smoothedDtNs / 2LL, 4'000'000LL, 20'000'000LL);
    int64_t effDtNs = (g_cfg.targetInputNs > 0) ? std::max(sw->smoothedDtNs, g_cfg.targetInputNs) : sw->smoothedDtNs;

    // Submit async GPU copy of Real(N) -> inImg[cSlot] (+ inline downscale in Pure-NPU mode) and return immediately!
    uint32_t cSlot = sw->currSlot;
    uint32_t pSlot = sw->prevSlot;
    VkAhbImage& dstIn = sw->inImg[cSlot];
    VkCommandBuffer cmdIn = sw->cmdCopyIn[cSlot];
    VkFence fIn = sw->fenceIn[cSlot];

    bool npuActive = sw->directNpuReady ? g_npu.isPureNpuReady() : g_npu.isReady();
    bool canSynth = sw->hasPrev && withinThresh && npuActive && d->acquireNextImage;
    const char* bypassWhy = !sw->hasPrev ? "warmup" : (!withinThresh ? "thresh" : (!npuActive ? g_lastFailReason : "ok"));
    bool didDownscale = false;

    uint32_t wantSynth = 0u;
    if (canSynth) {
        if (sw->directNpuReady && g_cfg.preset == "40to120" && sw->images.size() >= 6u) {
            wantSynth = 2u;
        } else if (sw->directNpuReady && g_cfg.preset == "auto" && sw->refreshNs <= 10'500'000LL && sw->images.size() >= 6u) {
            if (!sw->npuUse3x && sw->smoothedDtNs >= 21'500'000LL) sw->npuUse3x = true;       // <= 46.5 FPS -> 3x
            else if (sw->npuUse3x && sw->smoothedDtNs <= 19'500'000LL) sw->npuUse3x = false;  // >= 51.3 FPS -> 2x
            wantSynth = sw->npuUse3x ? 2u : 1u;
        } else {
            wantSynth = 1u;
        }
    }

    int64_t tWaitStart = nowNs();
    {
        std::unique_lock<std::mutex> wlk(sw->workerMtx);
        sw->workerCv.wait_for(wlk, std::chrono::milliseconds(500), [&]() {
            return !sw->slotInFlight[cSlot] || sw->workerStop;
        });
        if (g_cfg.swapImgs != "auto" && wantSynth == 2u) {
            sw->workerCv.wait_for(wlk, std::chrono::milliseconds(40), [&]() {
                return sw->jobQueue.empty() || sw->workerStop;
            });
        }
    }
    if (sw->fenceInSubmitted[cSlot].load(std::memory_order_acquire)) {
        d->waitForFences(d->device, 1, &fIn, VK_TRUE, 2'000'000'000ULL);
        sw->fenceInSubmitted[cSlot].store(false, std::memory_order_release);
    }
    int64_t perfWaitNs = nowNs() - tWaitStart;
    d->resetFences(d->device, 1, &fIn);
    d->resetCommandBuffer(cmdIn, 0);
    VkCommandBufferBeginInfo bi{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr
    };
    d->beginCommandBuffer(cmdIn, &bi);

    recordBarrier(d, cmdIn, sw->images[realIdx],
                  VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_TRANSFER_READ_BIT,
                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT);
    recordBarrier(d, cmdIn, dstIn.image,
                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  0, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT);

    recordTransferExt(d, sw, cmdIn, sw->images[realIdx], dstIn.image, sw->inExtent);

    recordBarrier(d, cmdIn, sw->images[realIdx],
                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                  VK_ACCESS_TRANSFER_READ_BIT, 0,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

    if (sw->directNpuReady) {
        recordBarrier(d, cmdIn, dstIn.image,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        if (wantSynth > 0u) {
            uint32_t fSrcQ = d->hasForeignQueue ? VK_QUEUE_FAMILY_FOREIGN_EXT : VK_QUEUE_FAMILY_IGNORED;
            uint32_t fDstQ = d->hasForeignQueue ? qFam : VK_QUEUE_FAMILY_IGNORED;
            if (d->hasForeignQueue) {
                recordBufBarrier(d, cmdIn, sw->npuLow[cSlot].buf,
                                 0, VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 fSrcQ, fDstQ);
            }
            VkDownscalePC dpc{sw->inExtent.width, sw->inExtent.height, sw->npuLowW, sw->npuLowH};
            d->cmdBindPipeline(cmdIn, VK_PIPELINE_BIND_POINT_COMPUTE, sw->dsPipe);
            d->cmdBindDescriptorSets(cmdIn, VK_PIPELINE_BIND_POINT_COMPUTE, sw->dsPl, 0, 1, &sw->dsSet[cSlot], 0, nullptr);
            d->cmdPushConstants(cmdIn, sw->dsPl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
            d->cmdDispatch(cmdIn, (sw->npuLowW + 15u) / 16u, (sw->npuLowH + 15u) / 16u, 1u);

            // Mali L2 flush to DRAM via FOREIGN_EXT release before MDLA 5.0 reads npuLow[cSlot]
            recordBufBarrier(d, cmdIn, sw->npuLow[cSlot].buf,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             d->hasForeignQueue ? 0 : VK_ACCESS_MEMORY_READ_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             d->hasForeignQueue ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             fDstQ, fSrcQ);
            didDownscale = true;
        }
    } else {
        recordBarrier(d, cmdIn, dstIn.image,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_ACCESS_TRANSFER_WRITE_BIT, d->hasForeignQueue ? 0 : VK_ACCESS_MEMORY_READ_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT,
                      d->hasForeignQueue ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                      d->hasForeignQueue ? qFam : VK_QUEUE_FAMILY_IGNORED,
                      d->hasForeignQueue ? VK_QUEUE_FAMILY_FOREIGN_EXT : VK_QUEUE_FAMILY_IGNORED);
    }
    dstIn.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    d->endCommandBuffer(cmdIn);

    std::vector<VkPipelineStageFlags> waitStages(pPresentInfo->waitSemaphoreCount, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkSubmitInfo subIn{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    subIn.waitSemaphoreCount = pPresentInfo->waitSemaphoreCount;
    subIn.pWaitSemaphores = pPresentInfo->pWaitSemaphores;
    subIn.pWaitDstStageMask = waitStages.empty() ? nullptr : waitStages.data();
    subIn.commandBufferCount = 1;
    subIn.pCommandBuffers = &cmdIn;

    VkResult subRes;
    {
        std::lock_guard<std::mutex> qlk(*qMtx);
        subRes = d->queueSubmit(queue, 1, &subIn, fIn);
    }
    if (subRes != VK_SUCCESS) {
        recordTelemetry("Vulkan", false, 0.0f, sw->extent.width, sw->extent.height, "sub_fail", sw->inExtent.width, sw->inExtent.height, (sw->fsr4Ready ? "FSR4" : ((sw->sgsrReady || (sw->directNpuReady && g_cfg.upscale == "sgsr1")) ? "SGSR1" : "off")));
        return passthrough();
    }
    sw->fenceInSubmitted[cSlot].store(true, std::memory_order_release);

    bool hasSynthSlot = false;
    uint32_t synthIdx = UINT32_MAX;
    uint32_t synthIdx2 = UINT32_MAX;
    uint32_t synthCnt = 0u;

    // Pre-acquire 1 (2x) or 2 (3x) synth swapchain slots on game render thread
    int64_t tAcqStart = nowNs();
    if (wantSynth >= 1u) {
        {
            std::lock_guard<std::mutex> flk(sw->slotFenceMtx[cSlot]);
            if (sw->fenceOutSubmitted[cSlot]) {
                d->waitForFences(d->device, 1, &sw->fenceOut[cSlot], VK_TRUE, 2'000'000'000ULL);
                sw->fenceOutSubmitted[cSlot] = false;
            }
        }
        uint64_t acq0Ns = (g_cfg.swapImgs != "auto") ? 9'500'000ULL : 11'000'000ULL;
        uint64_t acq1Ns = (g_cfg.swapImgs != "auto") ? 9'500'000ULL : 11'000'000ULL;
        VkResult acq = d->acquireNextImage(
            d->device, sw->handle, acq0Ns, sw->semSynthAcq[cSlot], VK_NULL_HANDLE, &synthIdx);
        if ((acq == VK_SUCCESS || acq == VK_SUBOPTIMAL_KHR) &&
            synthIdx < sw->images.size() && synthIdx != realIdx) {
            hasSynthSlot = true;
            synthCnt = 1u;
            if (wantSynth == 2u) {
                VkResult acq2 = d->acquireNextImage(
                    d->device, sw->handle, acq1Ns, sw->semSynthAcq2[cSlot], VK_NULL_HANDLE, &synthIdx2);
                if ((acq2 == VK_SUCCESS || acq2 == VK_SUBOPTIMAL_KHR) &&
                    synthIdx2 < sw->images.size() && synthIdx2 != realIdx && synthIdx2 != synthIdx) {
                    synthCnt = 2u;
                }
            }
        } else {
            bypassWhy = "acq_fail";
            if (tNow - sw->lastAcqWarnNs > 2'000'000'000LL) {
                sw->lastAcqWarnNs = tNow;
                LOGW("Pre-acquire synthIdx failed: acq=%d synthIdx=%u realIdx=%u imgs=%zu",
                     static_cast<int>(acq), synthIdx, realIdx, sw->images.size());
            }
        }
    }

    int64_t perfAcqNs = nowNs() - tAcqStart;
    if (g_cfg.swapImgs != "auto") {
        static int64_t s_pWinNs = 0;
        static int64_t s_capSum = 0, s_waitSum = 0, s_acqSum = 0;
        static uint32_t s_pFrames = 0;
        s_capSum += perfCapNs; s_waitSum += perfWaitNs; s_acqSum += perfAcqNs; s_pFrames++;
        int64_t tLog = nowNs();
        if (s_pWinNs == 0) s_pWinNs = tLog;
        if (tLog - s_pWinNs >= 2'000'000'000LL && s_pFrames > 0) {
            uint32_t rec = g_compatAcqRecov.exchange(0, std::memory_order_relaxed);
            double inv = 1.0 / (static_cast<double>(s_pFrames) * 1e6);
            LOGI("FGMTK_PERF: frames=%u cap=%.2fms wait=%.2fms acq=%.2fms recov=%u synth=%u/%u",
                 s_pFrames, s_capSum * inv, s_waitSum * inv, s_acqSum * inv, rec, synthCnt, wantSynth);
            s_capSum = s_waitSum = s_acqSum = 0; s_pFrames = 0; s_pWinNs = tLog;
        }
    }

    sw->prevSlot = cSlot;
    sw->currSlot = (cSlot + 1u) % VkSwapState::kSlots;
    sw->hasPrev = true;

    {
        std::lock_guard<std::mutex> wlk(sw->workerMtx);
        sw->slotInFlight[cSlot] = true;
        sw->jobQueue.push_back(VkSwapJob{queue, qMtx, realFn, qFam, realIdx, cSlot, pSlot, hasSynthSlot, synthIdx, halfDtNs, bypassWhy, didDownscale, synthCnt, synthIdx2, effDtNs});
    }
    sw->workerCv.notify_one();

    if (pPresentInfo->pResults) pPresentInfo->pResults[0] = VK_SUCCESS;
    return VK_SUCCESS;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hook_vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    if (!pName) return nullptr;
    PFN_vkGetDeviceProcAddr realGdpa = g_real_gdpa;
    {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        auto it = g_vkDevs.find(device);
        if (it != g_vkDevs.end() && it->second->gdpa) realGdpa = it->second->gdpa;
    }
    if (!realGdpa) {
        void* vk = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (vk) realGdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(dlsym(vk, "vkGetDeviceProcAddr"));
    }
    PFN_vkVoidFunction fn = realGdpa ? realGdpa(device, pName) : nullptr;
    if (!fn) return nullptr;

    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)   return reinterpret_cast<PFN_vkVoidFunction>(hook_vkGetDeviceProcAddr);
    if (std::strcmp(pName, "vkDestroyDevice") == 0)       { g_real_destroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkDestroyDevice); }
    if (std::strcmp(pName, "vkGetDeviceQueue") == 0)      { g_real_getDeviceQueue = reinterpret_cast<PFN_vkGetDeviceQueue>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkGetDeviceQueue); }
    if (std::strcmp(pName, "vkGetDeviceQueue2") == 0)     { g_real_getDeviceQueue2 = reinterpret_cast<PFN_vkGetDeviceQueue2>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkGetDeviceQueue2); }
    if (std::strcmp(pName, "vkQueueSubmit") == 0)         { g_real_queueSubmit = reinterpret_cast<PFN_vkQueueSubmit>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkQueueSubmit); }
#ifdef VK_VERSION_1_3
    if (std::strcmp(pName, "vkQueueSubmit2") == 0)        { g_real_queueSubmit2 = reinterpret_cast<PFN_vkQueueSubmit2>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkQueueSubmit2); }
#endif
    if (std::strcmp(pName, "vkQueueWaitIdle") == 0)       { g_real_queueWaitIdle = reinterpret_cast<PFN_vkQueueWaitIdle>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkQueueWaitIdle); }
    if (std::strcmp(pName, "vkCreateSwapchainKHR") == 0)  { g_real_createSwapchain = reinterpret_cast<PFN_vkCreateSwapchainKHR>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkCreateSwapchainKHR); }
    if (std::strcmp(pName, "vkDestroySwapchainKHR") == 0) { g_real_destroySwapchain = reinterpret_cast<PFN_vkDestroySwapchainKHR>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkDestroySwapchainKHR); }
    if (std::strcmp(pName, "vkQueuePresentKHR") == 0)     { g_real_queuePresent = reinterpret_cast<PFN_vkQueuePresentKHR>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkQueuePresentKHR); }
    if (std::strcmp(pName, "vkAcquireNextImageKHR") == 0) { g_real_acquireNextImage = reinterpret_cast<PFN_vkAcquireNextImageKHR>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkAcquireNextImageKHR); }
    return fn;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hook_vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (!pName) return nullptr;
    if (instance != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(g_vkMtx);
        if (!g_vkInstance) g_vkInstance = instance;
    }
    if (!g_real_gipa) {
        void* vk = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (vk) g_real_gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(vk, "vkGetInstanceProcAddr"));
    }
    PFN_vkVoidFunction fn = g_real_gipa ? g_real_gipa(instance, pName) : nullptr;
    if (!fn) return nullptr;

    if (std::strcmp(pName, "vkGetInstanceProcAddr") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hook_vkGetInstanceProcAddr);
    if (std::strcmp(pName, "vkCreateInstance") == 0)      { g_real_createInstance = reinterpret_cast<PFN_vkCreateInstance>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkCreateInstance); }
    if (std::strcmp(pName, "vkCreateAndroidSurfaceKHR") == 0) { g_real_createAndroidSurface = reinterpret_cast<PFN_vkCreateAndroidSurfaceKHR>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkCreateAndroidSurfaceKHR); }
    if (std::strcmp(pName, "vkDestroySurfaceKHR") == 0)       { g_real_destroySurface = reinterpret_cast<PFN_vkDestroySurfaceKHR>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkDestroySurfaceKHR); }
    if (std::strcmp(pName, "vkCreateDevice") == 0)        { g_real_createDevice = reinterpret_cast<PFN_vkCreateDevice>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkCreateDevice); }
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)   { g_real_gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkGetDeviceProcAddr); }
    if (std::strcmp(pName, "vkDestroyDevice") == 0)       { g_real_destroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkDestroyDevice); }
    if (std::strcmp(pName, "vkGetDeviceQueue") == 0)      { g_real_getDeviceQueue = reinterpret_cast<PFN_vkGetDeviceQueue>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkGetDeviceQueue); }
    if (std::strcmp(pName, "vkGetDeviceQueue2") == 0)     { g_real_getDeviceQueue2 = reinterpret_cast<PFN_vkGetDeviceQueue2>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkGetDeviceQueue2); }
    if (std::strcmp(pName, "vkQueueSubmit") == 0)         { g_real_queueSubmit = reinterpret_cast<PFN_vkQueueSubmit>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkQueueSubmit); }
#ifdef VK_VERSION_1_3
    if (std::strcmp(pName, "vkQueueSubmit2") == 0)        { g_real_queueSubmit2 = reinterpret_cast<PFN_vkQueueSubmit2>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkQueueSubmit2); }
#endif
    if (std::strcmp(pName, "vkQueueWaitIdle") == 0)       { g_real_queueWaitIdle = reinterpret_cast<PFN_vkQueueWaitIdle>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkQueueWaitIdle); }
    if (std::strcmp(pName, "vkCreateSwapchainKHR") == 0)  { g_real_createSwapchain = reinterpret_cast<PFN_vkCreateSwapchainKHR>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkCreateSwapchainKHR); }
    if (std::strcmp(pName, "vkDestroySwapchainKHR") == 0) { g_real_destroySwapchain = reinterpret_cast<PFN_vkDestroySwapchainKHR>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkDestroySwapchainKHR); }
    if (std::strcmp(pName, "vkQueuePresentKHR") == 0)     { g_real_queuePresent = reinterpret_cast<PFN_vkQueuePresentKHR>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkQueuePresentKHR); }
    if (std::strcmp(pName, "vkAcquireNextImageKHR") == 0) { g_real_acquireNextImage = reinterpret_cast<PFN_vkAcquireNextImageKHR>(fn); return reinterpret_cast<PFN_vkVoidFunction>(hook_vkAcquireNextImageKHR); }
    return fn;
}

// =========================================================================
// DIRECT OPENGL ES (eglSwapBuffers) HOOK -> MDLA 5.0 NPU (Async Native Fence)
// =========================================================================
#ifndef EGL_SYNC_NATIVE_FENCE_ANDROID
#define EGL_SYNC_NATIVE_FENCE_ANDROID 0x3144
#endif
#ifndef EGL_NO_NATIVE_FENCE_FD_ANDROID
#define EGL_NO_NATIVE_FENCE_FD_ANDROID -1
#endif
#ifndef EGL_NO_SYNC_KHR
#define EGL_NO_SYNC_KHR ((EGLSyncKHR)0)
#endif
#ifndef GL_COLOR
#define GL_COLOR 0x1800
#endif

using PfnEglSwapBuffers = EGLBoolean (*)(EGLDisplay, EGLSurface);
using PfnEglGetProcAddress = void* (*)(const char*);
using PfnEglQuerySurface = EGLBoolean (*)(EGLDisplay, EGLSurface, EGLint, EGLint*);
using PfnEglGetCurrentContext = EGLContext (*)();
using PfnEglGetNativeClientBuf = EGLClientBuffer (*)(const AHardwareBuffer*);
using PfnEglCreateImageKHR = EGLImageKHR (*)(EGLDisplay, EGLContext, EGLenum, EGLClientBuffer, const EGLint*);
using PfnEglDestroyImageKHR = EGLBoolean (*)(EGLDisplay, EGLImageKHR);
using PfnEglCreateSyncKHR = EGLSyncKHR (*)(EGLDisplay, EGLenum, const EGLint*);
using PfnEglDestroySyncKHR = EGLBoolean (*)(EGLDisplay, EGLSyncKHR);
using PfnEglDupNativeFenceFDANDROID = EGLint (*)(EGLDisplay, EGLSyncKHR);
using PfnEglPresentationTimeANDROID = EGLBoolean (*)(EGLDisplay, EGLSurface, int64_t);
using PfnGlEglImageTargetTex2D = void (*)(GLenum, void*);

static PfnEglSwapBuffers g_real_eglSwapBuffers = nullptr;
static PfnEglGetProcAddress g_real_eglGetProcAddress = nullptr;

struct GlApi {
    PfnEglQuerySurface eglQuerySurface = nullptr;
    PfnEglGetCurrentContext eglGetCurrentContext = nullptr;
    PfnEglGetNativeClientBuf eglGetNativeClientBuf = nullptr;
    PfnEglCreateImageKHR eglCreateImageKHR = nullptr;
    PfnEglDestroyImageKHR eglDestroyImageKHR = nullptr;
    PfnEglCreateSyncKHR eglCreateSyncKHR = nullptr;
    PfnEglDestroySyncKHR eglDestroySyncKHR = nullptr;
    PfnEglDupNativeFenceFDANDROID eglDupNativeFenceFDANDROID = nullptr;
    PfnEglPresentationTimeANDROID eglPresentationTimeANDROID = nullptr;
    PfnGlEglImageTargetTex2D glEglImageTargetTex2D = nullptr;

    void (*glGenTextures)(GLsizei, GLuint*) = nullptr;
    void (*glDeleteTextures)(GLsizei, const GLuint*) = nullptr;
    void (*glBindTexture)(GLenum, GLuint) = nullptr;
    void (*glTexParameteri)(GLenum, GLenum, GLint) = nullptr;
    void (*glActiveTexture)(GLenum) = nullptr;
    void (*glGenFramebuffers)(GLsizei, GLuint*) = nullptr;
    void (*glDeleteFramebuffers)(GLsizei, const GLuint*) = nullptr;
    void (*glBindFramebuffer)(GLenum, GLuint) = nullptr;
    void (*glFramebufferTexture2D)(GLenum, GLenum, GLenum, GLuint, GLint) = nullptr;
    void (*glBlitFramebuffer)(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum) = nullptr;
    void (*glInvalidateFramebuffer)(GLenum, GLsizei, const GLenum*) = nullptr;
    void (*glFlush)() = nullptr;
    void (*glFinish)() = nullptr;
    void (*glViewport)(GLint, GLint, GLsizei, GLsizei) = nullptr;
    void (*glDisable)(GLenum) = nullptr;
    void (*glEnable)(GLenum) = nullptr;
    GLboolean (*glIsEnabled)(GLenum) = nullptr;
    void (*glGetIntegerv)(GLenum, GLint*) = nullptr;
    GLuint (*glCreateShader)(GLenum) = nullptr;
    void (*glShaderSource)(GLuint, GLsizei, const GLchar* const*, const GLint*) = nullptr;
    void (*glCompileShader)(GLuint) = nullptr;
    void (*glDeleteShader)(GLuint) = nullptr;
    GLuint (*glCreateProgram)() = nullptr;
    void (*glAttachShader)(GLuint, GLuint) = nullptr;
    void (*glLinkProgram)(GLuint) = nullptr;
    void (*glUseProgram)(GLuint) = nullptr;
    void (*glDeleteProgram)(GLuint) = nullptr;
    GLint (*glGetUniformLocation)(GLuint, const GLchar*) = nullptr;
    void (*glUniform1i)(GLint, GLint) = nullptr;
    void (*glGenVertexArrays)(GLsizei, GLuint*) = nullptr;
    void (*glDeleteVertexArrays)(GLsizei, const GLuint*) = nullptr;
    void (*glBindVertexArray)(GLuint) = nullptr;
    void (*glDrawArrays)(GLenum, GLint, GLsizei) = nullptr;
    bool loaded = false;

    bool init() {
        if (loaded) return glBlitFramebuffer && eglCreateImageKHR && glEglImageTargetTex2D && glDrawArrays;
        loaded = true;
        void* egl = dlopen("libEGL.so", RTLD_NOW | RTLD_LOCAL);
        void* gl3 = dlopen("libGLESv3.so", RTLD_NOW | RTLD_LOCAL);
        if (!egl || !gl3) return false;

        if (!g_real_eglSwapBuffers) g_real_eglSwapBuffers = reinterpret_cast<PfnEglSwapBuffers>(dlsym(egl, "eglSwapBuffers"));
        if (!g_real_eglGetProcAddress) g_real_eglGetProcAddress = reinterpret_cast<PfnEglGetProcAddress>(dlsym(egl, "eglGetProcAddress"));
        eglQuerySurface = reinterpret_cast<PfnEglQuerySurface>(dlsym(egl, "eglQuerySurface"));
        eglGetCurrentContext = reinterpret_cast<PfnEglGetCurrentContext>(dlsym(egl, "eglGetCurrentContext"));

        auto getExt = [&](auto& fn, const char* name) {
            void* p = g_real_eglGetProcAddress ? g_real_eglGetProcAddress(name) : nullptr;
            if (!p) p = dlsym(egl, name);
            if (!p) p = dlsym(gl3, name);
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
        };
        getExt(eglGetNativeClientBuf, "eglGetNativeClientBufferANDROID");
        getExt(eglCreateImageKHR, "eglCreateImageKHR");
        getExt(eglDestroyImageKHR, "eglDestroyImageKHR");
        getExt(eglCreateSyncKHR, "eglCreateSyncKHR");
        getExt(eglDestroySyncKHR, "eglDestroySyncKHR");
        getExt(eglDupNativeFenceFDANDROID, "eglDupNativeFenceFDANDROID");
        getExt(eglPresentationTimeANDROID, "eglPresentationTimeANDROID");
        getExt(glEglImageTargetTex2D, "glEGLImageTargetTexture2DOES");

        auto getGl = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(gl3, name));
        };
        getGl(glGenTextures, "glGenTextures");
        getGl(glDeleteTextures, "glDeleteTextures");
        getGl(glBindTexture, "glBindTexture");
        getGl(glTexParameteri, "glTexParameteri");
        getGl(glActiveTexture, "glActiveTexture");
        getGl(glGenFramebuffers, "glGenFramebuffers");
        getGl(glDeleteFramebuffers, "glDeleteFramebuffers");
        getGl(glBindFramebuffer, "glBindFramebuffer");
        getGl(glFramebufferTexture2D, "glFramebufferTexture2D");
        getGl(glBlitFramebuffer, "glBlitFramebuffer");
        getGl(glInvalidateFramebuffer, "glInvalidateFramebuffer");
        getGl(glFlush, "glFlush");
        getGl(glFinish, "glFinish");
        getGl(glViewport, "glViewport");
        getGl(glDisable, "glDisable");
        getGl(glEnable, "glEnable");
        getGl(glIsEnabled, "glIsEnabled");
        getGl(glGetIntegerv, "glGetIntegerv");
        getGl(glCreateShader, "glCreateShader");
        getGl(glShaderSource, "glShaderSource");
        getGl(glCompileShader, "glCompileShader");
        getGl(glDeleteShader, "glDeleteShader");
        getGl(glCreateProgram, "glCreateProgram");
        getGl(glAttachShader, "glAttachShader");
        getGl(glLinkProgram, "glLinkProgram");
        getGl(glUseProgram, "glUseProgram");
        getGl(glDeleteProgram, "glDeleteProgram");
        getGl(glGetUniformLocation, "glGetUniformLocation");
        getGl(glUniform1i, "glUniform1i");
        getGl(glGenVertexArrays, "glGenVertexArrays");
        getGl(glDeleteVertexArrays, "glDeleteVertexArrays");
        getGl(glBindVertexArray, "glBindVertexArray");
        getGl(glDrawArrays, "glDrawArrays");

        return glBlitFramebuffer && eglCreateImageKHR && glEglImageTargetTex2D && glDrawArrays;
    }

    int exportNativeFence(EGLDisplay dpy) const {
        if (!eglCreateSyncKHR || !eglDupNativeFenceFDANDROID || !eglDestroySyncKHR || !glFlush) {
            return -1;
        }
        EGLSyncKHR sync = eglCreateSyncKHR(dpy, EGL_SYNC_NATIVE_FENCE_ANDROID, nullptr);
        if (sync == EGL_NO_SYNC_KHR) return -1;
        glFlush();
        int fd = eglDupNativeFenceFDANDROID(dpy, sync);
        eglDestroySyncKHR(dpy, sync);
        return fd;
    }
};

static GlApi g_gl;

struct GlSynthJob {
    uint32_t t0Slot = 0;
    uint32_t t1Slot = 0;
    uint32_t outSlot = 0;
    int blitFenceFd = -1;
    int outReadFenceFd = -1;
};

struct GlPipeState {
    static constexpr uint32_t kInSlots = 3u;
    static constexpr uint32_t kOutSlots = 2u;

    EGLDisplay dpy = EGL_NO_DISPLAY;
    EGLContext ctx = EGL_NO_CONTEXT;
    uint32_t w = 0, h = 0;
    bool ready = false;
    bool failed = false;

    AHardwareBuffer* inAhb[kInSlots]{};
    AHardwareBuffer* outAhb[kOutSlots]{};
    EGLImageKHR inImg[kInSlots]{};
    EGLImageKHR outImg[kOutSlots]{};
    GLuint inTex[kInSlots]{};
    GLuint outTex[kOutSlots]{};
    GLuint inFbo[kInSlots]{};
    int outReadFenceFd[kOutSlots]{-1, -1};
    GLuint prog = 0;
    GLuint vao = 0;
    GLint uTexLoc = -1;

    uint32_t currInSlot = 0;
    uint32_t prevInSlot = 0;
    uint32_t currOutSlot = 0;
    bool hasPrev = false;
    bool pendingPresent = false;
    uint32_t pendingRealSlot = 0;
    uint32_t pendingOutSlot = 0;
    int64_t lastCapNs = 0;
    int64_t lastFrameNs = 0;
    int64_t smoothedDtNs = 16'666'667LL;
    int64_t paceAnchorNs = 0;

    std::mutex workerMtx;
    std::condition_variable workerCv;
    std::thread workerThread;
    bool workerStop = false;
    bool jobPending = false;
    bool jobBusy = false;
    GlSynthJob job{};
    bool lastJobOk = false;
    float lastJobMs = 0.0f;

    void workerLoop() {
        setpriority(PRIO_PROCESS, 0, -10);
        while (true) {
            GlSynthJob cur{};
            {
                std::unique_lock<std::mutex> lk(workerMtx);
                workerCv.wait(lk, [&]() { return jobPending || workerStop; });
                if (workerStop && !jobPending) break;
                cur = job;
                jobPending = false;
                jobBusy = true;
            }

            if (cur.blitFenceFd >= 0) {
                struct pollfd pfd{cur.blitFenceFd, POLLIN, 0};
                poll(&pfd, 1, 100);
                close(cur.blitFenceFd);
            }
            if (cur.outReadFenceFd >= 0) {
                struct pollfd pfd{cur.outReadFenceFd, POLLIN, 0};
                poll(&pfd, 1, 50);
                close(cur.outReadFenceFd);
            }

            float ms = 0.0f;
            bool ok = g_npu.isReady() && g_npu.step(cur.t0Slot, cur.t1Slot, &ms, cur.outSlot);

            {
                std::lock_guard<std::mutex> lk(workerMtx);
                lastJobOk = ok;
                lastJobMs = ms;
                jobBusy = false;
            }
            workerCv.notify_all();
        }
    }

    void stopWorker() {
        if (workerThread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(workerMtx);
                if (jobPending) {
                    if (job.blitFenceFd >= 0) { close(job.blitFenceFd); job.blitFenceFd = -1; }
                    if (job.outReadFenceFd >= 0) { close(job.outReadFenceFd); job.outReadFenceFd = -1; }
                    jobPending = false;
                }
                workerStop = true;
            }
            workerCv.notify_all();
            workerThread.join();
        }
        workerStop = false;
        jobPending = false;
        jobBusy = false;
        lastJobOk = false;
        lastJobMs = 0.0f;
    }

    void reset() {
        stopWorker();
        for (uint32_t i = 0; i < kOutSlots; ++i) {
            if (outReadFenceFd[i] >= 0) { close(outReadFenceFd[i]); outReadFenceFd[i] = -1; }
        }
        if (g_gl.glDeleteFramebuffers && (inFbo[0] || inFbo[1] || inFbo[2])) g_gl.glDeleteFramebuffers(kInSlots, inFbo);
        if (g_gl.glDeleteTextures && (inTex[0] || inTex[1] || inTex[2])) g_gl.glDeleteTextures(kInSlots, inTex);
        if (g_gl.glDeleteTextures && (outTex[0] || outTex[1])) g_gl.glDeleteTextures(kOutSlots, outTex);
        if (g_gl.glDeleteVertexArrays && vao) g_gl.glDeleteVertexArrays(1, &vao);
        if (g_gl.glDeleteProgram && prog) g_gl.glDeleteProgram(prog);
        if (g_gl.eglDestroyImageKHR && dpy != EGL_NO_DISPLAY) {
            for (uint32_t i = 0; i < kInSlots; ++i)  if (inImg[i])  g_gl.eglDestroyImageKHR(dpy, inImg[i]);
            for (uint32_t i = 0; i < kOutSlots; ++i) if (outImg[i]) g_gl.eglDestroyImageKHR(dpy, outImg[i]);
        }
        if (g_ahb.release) {
            for (uint32_t i = 0; i < kInSlots; ++i)  if (inAhb[i])  g_ahb.release(inAhb[i]);
            for (uint32_t i = 0; i < kOutSlots; ++i) if (outAhb[i]) g_ahb.release(outAhb[i]);
        }
        dpy = EGL_NO_DISPLAY;
        ctx = EGL_NO_CONTEXT;
        w = h = 0;
        ready = false;
        failed = false;
        for (uint32_t i = 0; i < kInSlots; ++i) {
            inAhb[i] = nullptr; inImg[i] = EGL_NO_IMAGE_KHR; inTex[i] = 0; inFbo[i] = 0;
        }
        for (uint32_t i = 0; i < kOutSlots; ++i) {
            outAhb[i] = nullptr; outImg[i] = EGL_NO_IMAGE_KHR; outTex[i] = 0; outReadFenceFd[i] = -1;
        }
        prog = 0; vao = 0; uTexLoc = -1;
        currInSlot = prevInSlot = currOutSlot = 0;
        hasPrev = false;
        pendingPresent = false;
        pendingRealSlot = pendingOutSlot = 0;
        lastCapNs = lastFrameNs = paceAnchorNs = 0;
        smoothedDtNs = 16'666'667LL;
    }

    bool init(EGLDisplay display, EGLContext context, uint32_t width, uint32_t height) {
        reset();
        dpy = display;
        ctx = context;
        w = width;
        h = height;
        if (!g_gl.init() || !g_ahb.init()) { failed = true; return false; }

        auto makeTex = [&](AHardwareBuffer*& ahb, EGLImageKHR& eimg, GLuint& tex) -> bool {
            AHardwareBuffer_Desc d{w, h, 1, AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM,
                                   AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER, 0, 0, 0};
            if (g_ahb.allocate(&d, &ahb) != 0 || !ahb) return false;
            EGLClientBuffer cb = g_gl.eglGetNativeClientBuf(ahb);
            if (!cb) return false;
            const EGLint attrs[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
            eimg = g_gl.eglCreateImageKHR(dpy, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID, cb, attrs);
            if (!eimg) return false;
            g_gl.glGenTextures(1, &tex);
            g_gl.glBindTexture(GL_TEXTURE_2D, tex);
            g_gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            g_gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            g_gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            g_gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            g_gl.glEglImageTargetTex2D(GL_TEXTURE_2D, eimg);
            return true;
        };

        for (uint32_t i = 0; i < kInSlots; ++i) {
            if (!makeTex(inAhb[i], inImg[i], inTex[i])) { reset(); failed = true; return false; }
        }
        for (uint32_t i = 0; i < kOutSlots; ++i) {
            if (!makeTex(outAhb[i], outImg[i], outTex[i])) { reset(); failed = true; return false; }
        }

        g_gl.glGenFramebuffers(kInSlots, inFbo);
        for (uint32_t i = 0; i < kInSlots; ++i) {
            g_gl.glBindFramebuffer(GL_FRAMEBUFFER, inFbo[i]);
            g_gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, inTex[i], 0);
        }
        g_gl.glBindFramebuffer(GL_FRAMEBUFFER, 0);

        static const char* kVs =
            "#version 300 es\n"
            "out vec2 vUv;\n"
            "void main(){\n"
            "  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);\n"
            "  gl_Position = vec4(p, 0.0, 1.0);\n"
            "  vUv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);\n"
            "}\n";
        static const char* kFs =
            "#version 300 es\n"
            "precision mediump float;\n"
            "in vec2 vUv;\n"
            "uniform sampler2D uTex;\n"
            "out vec4 oCol;\n"
            "void main(){ oCol = texture(uTex, vUv); }\n";

        GLuint vs = g_gl.glCreateShader(GL_VERTEX_SHADER);
        g_gl.glShaderSource(vs, 1, &kVs, nullptr);
        g_gl.glCompileShader(vs);
        GLuint fs = g_gl.glCreateShader(GL_FRAGMENT_SHADER);
        g_gl.glShaderSource(fs, 1, &kFs, nullptr);
        g_gl.glCompileShader(fs);
        prog = g_gl.glCreateProgram();
        g_gl.glAttachShader(prog, vs);
        g_gl.glAttachShader(prog, fs);
        g_gl.glLinkProgram(prog);
        g_gl.glDeleteShader(vs);
        g_gl.glDeleteShader(fs);
        uTexLoc = g_gl.glGetUniformLocation(prog, "uTex");
        g_gl.glGenVertexArrays(1, &vao);

        if (!g_npu.initSession(w, h, inAhb[0], inAhb[1], outAhb[0], inAhb[2], outAhb[1])) {
            reset();
            failed = true;
            return false;
        }
        workerStop = false;
        jobPending = false;
        jobBusy = false;
        workerThread = std::thread(&GlPipeState::workerLoop, this);
        ready = true;
        LOGI("OpenGL ES MDLA 5.0 NPU async pipeline READY (%ux%u, nativeFence=%d, presTime=%d, invalidate=%d)",
             w, h,
             (g_gl.eglCreateSyncKHR && g_gl.eglDupNativeFenceFDANDROID) ? 1 : 0,
             g_gl.eglPresentationTimeANDROID ? 1 : 0,
             g_gl.glInvalidateFramebuffer ? 1 : 0);
        return true;
    }
};

static std::mutex g_glMtx;
static GlPipeState g_glPipe;

static EGLBoolean hook_eglSwapBuffers(EGLDisplay dpy, EGLSurface surface) {
    if (!g_real_eglSwapBuffers) {
        void* egl = dlopen("libEGL.so", RTLD_NOW | RTLD_LOCAL);
        if (egl) g_real_eglSwapBuffers = reinterpret_cast<PfnEglSwapBuffers>(dlsym(egl, "eglSwapBuffers"));
    }
    if (!g_real_eglSwapBuffers) return EGL_FALSE;
    if (!g_cfg.enabled || !allowOpenGL() || !g_gl.init()) {
        return g_real_eglSwapBuffers(dpy, surface);
    }

    EGLint w = 0, h = 0;
    g_gl.eglQuerySurface(dpy, surface, EGL_WIDTH, &w);
    g_gl.eglQuerySurface(dpy, surface, EGL_HEIGHT, &h);
    EGLContext ctx = g_gl.eglGetCurrentContext();
    if (w < 320 || h < 320 || ctx == EGL_NO_CONTEXT) {
        return g_real_eglSwapBuffers(dpy, surface);
    }

    std::lock_guard<std::mutex> lk(g_glMtx);
    if (!g_glPipe.ready || g_glPipe.ctx != ctx || g_glPipe.w != static_cast<uint32_t>(w) || g_glPipe.h != static_cast<uint32_t>(h)) {
        if (!g_glPipe.failed || g_glPipe.w != static_cast<uint32_t>(w) || g_glPipe.h != static_cast<uint32_t>(h)) {
            g_glPipe.init(dpy, ctx, static_cast<uint32_t>(w), static_cast<uint32_t>(h));
        }
    }
    if (!g_glPipe.ready) {
        recordTelemetry("OpenGLES", false, 0.0f, static_cast<uint32_t>(w), static_cast<uint32_t>(h), g_lastFailReason);
        return g_real_eglSwapBuffers(dpy, surface);
    }

    // Drift-free input cadence pacer: skip software sleep on 60->120 (120Hz VSync paces 1:1 with zero overshoot)
    int64_t tNow = nowNs();
    bool nativeHalfCap = (g_cfg.targetInputNs > 0) && (g_cfg.targetInputNs <= 17'900'000LL);
    if (g_cfg.targetInputNs > 0 && !nativeHalfCap && g_glPipe.lastCapNs > 0) {
        int64_t targetNs = g_glPipe.lastCapNs + g_cfg.targetInputNs;
        int64_t rem = targetNs - tNow;
        if (rem > 1'000'000LL && rem < 25'000'000LL) {
            std::this_thread::sleep_for(std::chrono::nanoseconds(rem));
            tNow = nowNs();
            g_glPipe.lastCapNs = targetNs;
        } else {
            g_glPipe.lastCapNs = tNow;
        }
    } else {
        g_glPipe.lastCapNs = tNow;
    }
    if (g_glPipe.lastFrameNs > 0) {
        int64_t dt = std::clamp<int64_t>(tNow - g_glPipe.lastFrameNs, 6'000'000LL, 33'333'333LL);
        g_glPipe.smoothedDtNs = (g_glPipe.smoothedDtNs * 4LL + dt) / 5LL;
    }
    g_glPipe.lastFrameNs = tNow;

    double estInFps = 1e9 / static_cast<double>(std::max<int64_t>(g_glPipe.smoothedDtNs, 1'000'000LL));
    bool withinThresh = (g_cfg.targetInputNs > 0) || (estInFps >= g_cfg.minFps && estInFps <= g_cfg.maxFps);

    // Fast bypass when out of threshold and no pipelined frame is pending
    if (!g_glPipe.pendingPresent && (!withinThresh || !g_npu.isReady())) {
        g_glPipe.hasPrev = false;
        g_glPipe.paceAnchorNs = 0;
        recordTelemetry("OpenGLES", false, 0.0f, static_cast<uint32_t>(w), static_cast<uint32_t>(h),
                        !withinThresh ? "thresh" : g_lastFailReason);
        return g_real_eglSwapBuffers(dpy, surface);
    }

    GLint prevDrawFbo = 0, prevReadFbo = 0, prevProg = 0, prevVao = 0, prevActTex = 0, prevTex2D = 0;
    GLint prevVp[4]{0, 0, w, h};
    g_gl.glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevDrawFbo);
    g_gl.glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prevReadFbo);
    g_gl.glGetIntegerv(GL_CURRENT_PROGRAM, &prevProg);
    g_gl.glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVao);
    g_gl.glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActTex);
    g_gl.glGetIntegerv(GL_VIEWPORT, prevVp);
    GLboolean enScissor = g_gl.glIsEnabled(GL_SCISSOR_TEST);
    GLboolean enBlend   = g_gl.glIsEnabled(GL_BLEND);
    GLboolean enDepth   = g_gl.glIsEnabled(GL_DEPTH_TEST);
    GLboolean enCull    = g_gl.glIsEnabled(GL_CULL_FACE);
    g_gl.glActiveTexture(GL_TEXTURE0);
    g_gl.glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex2D);

    auto restoreGl = [&]() {
        g_gl.glBindFramebuffer(GL_DRAW_FRAMEBUFFER, prevDrawFbo);
        g_gl.glBindFramebuffer(GL_READ_FRAMEBUFFER, prevReadFbo);
        g_gl.glViewport(prevVp[0], prevVp[1], prevVp[2], prevVp[3]);
        g_gl.glUseProgram(prevProg);
        g_gl.glBindVertexArray(prevVao);
        g_gl.glActiveTexture(GL_TEXTURE0);
        g_gl.glBindTexture(GL_TEXTURE_2D, prevTex2D);
        g_gl.glActiveTexture(prevActTex);
        if (enScissor) g_gl.glEnable(GL_SCISSOR_TEST);
        if (enBlend)   g_gl.glEnable(GL_BLEND);
        if (enDepth)   g_gl.glEnable(GL_DEPTH_TEST);
        if (enCull)    g_gl.glEnable(GL_CULL_FACE);
    };

    auto drawTexToScreen = [&](GLuint tex) {
        g_gl.glBindFramebuffer(GL_FRAMEBUFFER, 0);
        if (g_gl.glInvalidateFramebuffer) {
            const GLenum att = GL_COLOR;
            g_gl.glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &att);
        }
        g_gl.glViewport(0, 0, w, h);
        g_gl.glDisable(GL_BLEND);
        g_gl.glDisable(GL_DEPTH_TEST);
        g_gl.glDisable(GL_CULL_FACE);
        g_gl.glUseProgram(g_glPipe.prog);
        g_gl.glBindVertexArray(g_glPipe.vao);
        g_gl.glActiveTexture(GL_TEXTURE0);
        g_gl.glBindTexture(GL_TEXTURE_2D, tex);
        g_gl.glUniform1i(g_glPipe.uTexLoc, 0);
        g_gl.glDrawArrays(GL_TRIANGLES, 0, 3);
    };

    // 1. Async capture Real(N) -> inFbo[cSlot] (invalidate avoids Mali TBDR tile-load from RAM)
    uint32_t cSlot = g_glPipe.currInSlot;
    uint32_t pSlot = g_glPipe.prevInSlot;
    uint32_t oSlot = g_glPipe.currOutSlot;

    g_gl.glDisable(GL_SCISSOR_TEST);
    g_gl.glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    g_gl.glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g_glPipe.inFbo[cSlot]);
    if (g_gl.glInvalidateFramebuffer) {
        const GLenum att = GL_COLOR_ATTACHMENT0;
        g_gl.glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &att);
    }
    g_gl.glBlitFramebuffer(0, 0, w, h, 0, h, w, 0, GL_COLOR_BUFFER_BIT, GL_NEAREST);

    // Frame 0 warmup: capture Real(0) and present directly from FBO 0
    if (!g_glPipe.hasPrev) {
        if (g_gl.glFlush) g_gl.glFlush();
        restoreGl();
        EGLBoolean ok = g_real_eglSwapBuffers(dpy, surface);
        g_glPipe.prevInSlot = cSlot;
        g_glPipe.currInSlot = (cSlot + 1u) % GlPipeState::kInSlots;
        g_glPipe.hasPrev = true;
        g_glPipe.pendingPresent = false;
        recordTelemetry("OpenGLES", false, 0.0f, static_cast<uint32_t>(w), static_cast<uint32_t>(h), "warmup");
        return ok;
    }

    // Export kernel sync_file FD for the blit (ZERO glFinish() stall on Mali!)
    int blitFenceFd = g_gl.exportNativeFence(dpy);
    if (blitFenceFd < 0 && g_gl.glFinish) {
        g_gl.glFinish();
    }

    // 2. Collect previous async synthesis result (ran in parallel during game's render -> ~0 ms wait)
    bool hadPending = g_glPipe.pendingPresent;
    uint32_t dispRealSlot = g_glPipe.pendingRealSlot;
    uint32_t dispOutSlot  = g_glPipe.pendingOutSlot;
    bool prevOk = false;
    float stepMs = 0.0f;
    if (hadPending) {
        std::unique_lock<std::mutex> wlk(g_glPipe.workerMtx);
        g_glPipe.workerCv.wait(wlk, [&]() { return !g_glPipe.jobPending && !g_glPipe.jobBusy; });
        prevOk = g_glPipe.lastJobOk;
        stepMs = g_glPipe.lastJobMs;
    }

    // 3. Kick background NPU worker for Synth(N-1, N) -> outAhb[oSlot] before presenting N-1
    bool kickedNext = false;
    if (withinThresh && g_npu.isReady()) {
        int outRdFd = g_glPipe.outReadFenceFd[oSlot];
        g_glPipe.outReadFenceFd[oSlot] = -1;
        {
            std::lock_guard<std::mutex> wlk(g_glPipe.workerMtx);
            g_glPipe.job = GlSynthJob{pSlot, cSlot, oSlot, blitFenceFd, outRdFd};
            g_glPipe.jobPending = true;
        }
        g_glPipe.workerCv.notify_one();
        blitFenceFd = -1;
        kickedNext = true;
        g_glPipe.pendingPresent = true;
        g_glPipe.pendingRealSlot = cSlot;
        g_glPipe.pendingOutSlot = oSlot;
        g_glPipe.prevInSlot = cSlot;
        g_glPipe.currInSlot = (cSlot + 1u) % GlPipeState::kInSlots;
        g_glPipe.currOutSlot = oSlot ^ 1u;
    } else {
        if (blitFenceFd >= 0) close(blitFenceFd);
        g_glPipe.pendingPresent = false;
        g_glPipe.hasPrev = false;
    }

    // Frame 1 prime: hold Real(0) once while Synth(0, 1) completes asynchronously
    if (!hadPending) {
        drawTexToScreen(g_glPipe.inTex[pSlot]);
        restoreGl();
        EGLBoolean ok = g_real_eglSwapBuffers(dpy, surface);
        recordTelemetry("OpenGLES", false, 0.0f, static_cast<uint32_t>(w), static_cast<uint32_t>(h), kickedNext ? "prime" : "bypass");
        return ok;
    }

    // 4. Present Synth(N-1.5) + Real(N-1) with optional EGL_ANDROID_presentation_time pacing
    int64_t halfDtNs = std::clamp<int64_t>(g_glPipe.smoothedDtNs / 2LL, 4'000'000LL, 20'000'000LL);
    bool usePresTime = (g_gl.eglPresentationTimeANDROID != nullptr) && (halfDtNs > 9'600'000LL);
    int64_t desiredSynthNs = 0, desiredRealNs = 0;
    if (usePresTime && prevOk) {
        int64_t tPres = monoNowNs();
        int64_t stepNs = std::clamp<int64_t>(halfDtNs, 8'333'333LL, 20'000'000LL);
        int64_t marginNs = 4'166'666LL;
        int64_t synthIdealNs = (g_glPipe.paceAnchorNs > 0) ? (g_glPipe.paceAnchorNs + stepNs) : tPres;
        if (synthIdealNs < tPres || synthIdealNs > tPres + stepNs * 2LL) {
            synthIdealNs = tPres;
        } else if (synthIdealNs > tPres + 8'333'333LL) {
            synthIdealNs = tPres + 8'333'333LL;
        }
        int64_t realIdealNs = synthIdealNs + stepNs;
        g_glPipe.paceAnchorNs = realIdealNs;
        desiredSynthNs = (synthIdealNs - marginNs > tPres) ? (synthIdealNs - marginNs) : 0;
        desiredRealNs  = (realIdealNs  - marginNs > tPres) ? (realIdealNs  - marginNs) : 0;
    } else {
        g_glPipe.paceAnchorNs = 0;
    }

    bool didSynth = false;
    if (prevOk) {
        if (desiredSynthNs > 0) g_gl.eglPresentationTimeANDROID(dpy, surface, desiredSynthNs);
        drawTexToScreen(g_glPipe.outTex[dispOutSlot]);
        int rdFd = g_gl.exportNativeFence(dpy);
        if (g_glPipe.outReadFenceFd[dispOutSlot] >= 0) close(g_glPipe.outReadFenceFd[dispOutSlot]);
        g_glPipe.outReadFenceFd[dispOutSlot] = rdFd;
        g_real_eglSwapBuffers(dpy, surface);
        didSynth = true;
    }

    if (desiredRealNs > 0 && didSynth) g_gl.eglPresentationTimeANDROID(dpy, surface, desiredRealNs);
    drawTexToScreen(g_glPipe.inTex[dispRealSlot]);
    restoreGl();
    EGLBoolean ok = g_real_eglSwapBuffers(dpy, surface);
    recordTelemetry("OpenGLES", didSynth, stepMs, static_cast<uint32_t>(w), static_cast<uint32_t>(h), didSynth ? "ok" : "step_fail");
    return ok;
}

static void* hook_eglGetProcAddress(const char* name) {
    if (!g_real_eglGetProcAddress) {
        void* egl = dlopen("libEGL.so", RTLD_NOW | RTLD_LOCAL);
        if (egl) g_real_eglGetProcAddress = reinterpret_cast<PfnEglGetProcAddress>(dlsym(egl, "eglGetProcAddress"));
    }
    void* fn = g_real_eglGetProcAddress ? g_real_eglGetProcAddress(name) : nullptr;
    if (fn && name && std::strcmp(name, "eglSwapBuffers") == 0) {
        g_real_eglSwapBuffers = reinterpret_cast<PfnEglSwapBuffers>(fn);
        return reinterpret_cast<void*>(hook_eglSwapBuffers);
    }
    return fn;
}

// =========================================================================
// DIRECT GOT PATCHER (libnativeloader + dlopen + dlsym + game .so libs)
// =========================================================================
using DlOpenFn    = void* (*)(const char*, int);
using DlOpenExtFn = void* (*)(const char*, int, const void*);
using DlSymFn     = void* (*)(void*, const char*);

static DlOpenFn    g_orig_dlopen = nullptr;
static DlOpenExtFn g_orig_dlopen_ext = nullptr;
static DlSymFn     g_orig_dlsym = nullptr;

static std::mutex g_patchMtx;
static std::unordered_set<uintptr_t> g_patchedBases;

static void patchAllAppModules();

static void* hook_dlsym(void* handle, const char* symbol) {
    void* real = g_orig_dlsym ? g_orig_dlsym(handle, symbol) : dlsym(handle, symbol);
    if (!real || !symbol) return real;

    if (std::strcmp(symbol, "vkGetInstanceProcAddr") == 0) { g_real_gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(real); return reinterpret_cast<void*>(hook_vkGetInstanceProcAddr); }
    if (std::strcmp(symbol, "vkGetDeviceProcAddr") == 0)   { g_real_gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(real); return reinterpret_cast<void*>(hook_vkGetDeviceProcAddr); }
    if (std::strcmp(symbol, "vkCreateInstance") == 0)      { g_real_createInstance = reinterpret_cast<PFN_vkCreateInstance>(real); return reinterpret_cast<void*>(hook_vkCreateInstance); }
    if (std::strcmp(symbol, "vkCreateDevice") == 0)        { g_real_createDevice = reinterpret_cast<PFN_vkCreateDevice>(real); return reinterpret_cast<void*>(hook_vkCreateDevice); }
    if (std::strcmp(symbol, "vkDestroyDevice") == 0)       { g_real_destroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(real); return reinterpret_cast<void*>(hook_vkDestroyDevice); }
    if (std::strcmp(symbol, "vkGetDeviceQueue") == 0)      { g_real_getDeviceQueue = reinterpret_cast<PFN_vkGetDeviceQueue>(real); return reinterpret_cast<void*>(hook_vkGetDeviceQueue); }
    if (std::strcmp(symbol, "vkGetDeviceQueue2") == 0)     { g_real_getDeviceQueue2 = reinterpret_cast<PFN_vkGetDeviceQueue2>(real); return reinterpret_cast<void*>(hook_vkGetDeviceQueue2); }
    if (std::strcmp(symbol, "vkQueueSubmit") == 0)         { g_real_queueSubmit = reinterpret_cast<PFN_vkQueueSubmit>(real); return reinterpret_cast<void*>(hook_vkQueueSubmit); }
#ifdef VK_VERSION_1_3
    if (std::strcmp(symbol, "vkQueueSubmit2") == 0)        { g_real_queueSubmit2 = reinterpret_cast<PFN_vkQueueSubmit2>(real); return reinterpret_cast<void*>(hook_vkQueueSubmit2); }
#endif
    if (std::strcmp(symbol, "vkQueueWaitIdle") == 0)       { g_real_queueWaitIdle = reinterpret_cast<PFN_vkQueueWaitIdle>(real); return reinterpret_cast<void*>(hook_vkQueueWaitIdle); }
    if (std::strcmp(symbol, "vkCreateSwapchainKHR") == 0)  { g_real_createSwapchain = reinterpret_cast<PFN_vkCreateSwapchainKHR>(real); return reinterpret_cast<void*>(hook_vkCreateSwapchainKHR); }
    if (std::strcmp(symbol, "vkCreateAndroidSurfaceKHR") == 0) { g_real_createAndroidSurface = reinterpret_cast<PFN_vkCreateAndroidSurfaceKHR>(real); return reinterpret_cast<void*>(hook_vkCreateAndroidSurfaceKHR); }
    if (std::strcmp(symbol, "vkDestroySurfaceKHR") == 0)       { g_real_destroySurface = reinterpret_cast<PFN_vkDestroySurfaceKHR>(real); return reinterpret_cast<void*>(hook_vkDestroySurfaceKHR); }
    if (std::strcmp(symbol, "ANativeWindow_setFrameRate") == 0) { g_real_anwSetFrameRate = reinterpret_cast<PfnAnwSetFrameRate>(real); return reinterpret_cast<void*>(hook_ANativeWindow_setFrameRate); }
    if (std::strcmp(symbol, "ANativeWindow_setFrameRateWithChangeStrategy") == 0) { g_real_anwSetFrameRateStrat = reinterpret_cast<PfnAnwSetFrameRateStrat>(real); return reinterpret_cast<void*>(hook_ANativeWindow_setFrameRateWithChangeStrategy); }
    if (std::strcmp(symbol, "vkDestroySwapchainKHR") == 0) { g_real_destroySwapchain = reinterpret_cast<PFN_vkDestroySwapchainKHR>(real); return reinterpret_cast<void*>(hook_vkDestroySwapchainKHR); }
    if (std::strcmp(symbol, "vkQueuePresentKHR") == 0)     { g_real_queuePresent = reinterpret_cast<PFN_vkQueuePresentKHR>(real); return reinterpret_cast<void*>(hook_vkQueuePresentKHR); }
    if (std::strcmp(symbol, "vkAcquireNextImageKHR") == 0) { g_real_acquireNextImage = reinterpret_cast<PFN_vkAcquireNextImageKHR>(real); return reinterpret_cast<void*>(hook_vkAcquireNextImageKHR); }
    if (std::strcmp(symbol, "eglSwapBuffers") == 0)        { g_real_eglSwapBuffers = reinterpret_cast<PfnEglSwapBuffers>(real); return reinterpret_cast<void*>(hook_eglSwapBuffers); }
    if (std::strcmp(symbol, "eglGetProcAddress") == 0)     { g_real_eglGetProcAddress = reinterpret_cast<PfnEglGetProcAddress>(real); return reinterpret_cast<void*>(hook_eglGetProcAddress); }
    return real;
}

static bool isTargetAppLib(const char* path) {
    if (!path || !*path) return false;
    if (std::strstr(path, "arm64-v8a.so") && std::strstr(path, "fgmtk")) return false;
    static const char* const kSkip[] = {
        "libpairip", "libdex", "libjiagu", "libtersafe", "libanogs",
        "libmsaoaid", "libBugly", "libcrashlytics", "libfirebase",
        "libturing", "libsec", "libshield", "libstub",
        "libmojoexec", "libadrenotools", "liblinkernsbypass",
        "libvulkan_panfrost", "libvulkan_freedreno"
    };
    for (const char* s : kSkip) {
        if (std::strstr(path, s)) return false;
    }
    if (std::strstr(path, "/data/app/") || std::strstr(path, "/data/user/") || std::strstr(path, "/data/data/")) return true;
    static const char* const kHints[] = {
        "libunity", "libUnreal", "libUE4", "libminecraft", "libgallium",
        "libzink", "libgl4es", "liblwjgl", "libpojav", "libmojo", "libyuanshen"
    };
    for (const char* h : kHints) {
        if (std::strstr(path, h)) return true;
    }
    return false;
}

static void* hook_dlopen(const char* filename, int flag) {
    void* res = g_orig_dlopen ? g_orig_dlopen(filename, flag) : dlopen(filename, flag);
    if (res && isTargetAppLib(filename)) patchAllAppModules();
    return res;
}

static void* hook_android_dlopen_ext(const char* filename, int flag, const void* ext) {
    void* res = g_orig_dlopen_ext ? g_orig_dlopen_ext(filename, flag, ext) : dlopen(filename, flag);
    if (res && isTargetAppLib(filename)) patchAllAppModules();
    return res;
}

struct GotHook {
    const char* sym;
    void* replacement;
    void** origOut;
};

static int patchElfGot(struct dl_phdr_info* info, GotHook* hooks, size_t hookCount) {
    uintptr_t bias = static_cast<uintptr_t>(info->dlpi_addr);
    size_t pageSz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const Elf64_Dyn* dyn = nullptr;
    uintptr_t relroStart = 0, relroEnd = 0;
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        if (info->dlpi_phdr[i].p_type == PT_DYNAMIC) {
            dyn = reinterpret_cast<const Elf64_Dyn*>(bias + info->dlpi_phdr[i].p_vaddr);
        } else if (info->dlpi_phdr[i].p_type == PT_GNU_RELRO) {
            relroStart = (bias + info->dlpi_phdr[i].p_vaddr) & ~(pageSz - 1);
            relroEnd   = (bias + info->dlpi_phdr[i].p_vaddr + info->dlpi_phdr[i].p_memsz) & ~(pageSz - 1);
        }
    }
    if (!dyn) return 0;

    uintptr_t strtabPtr = 0, symtabPtr = 0, jmprelPtr = 0, relaPtr = 0;
    size_t pltrelSz = 0, relaSz = 0;
    for (const Elf64_Dyn* d = dyn; d->d_tag != DT_NULL; ++d) {
        switch (d->d_tag) {
            case DT_STRTAB:   strtabPtr = d->d_un.d_ptr; break;
            case DT_SYMTAB:   symtabPtr = d->d_un.d_ptr; break;
            case DT_JMPREL:   jmprelPtr = d->d_un.d_ptr; break;
            case DT_PLTRELSZ: pltrelSz  = d->d_un.d_val; break;
            case DT_RELA:     relaPtr   = d->d_un.d_ptr; break;
            case DT_RELASZ:   relaSz    = d->d_un.d_val; break;
            default: break;
        }
    }
    auto fixPtr = [bias](uintptr_t p) -> uintptr_t { return (!p) ? 0 : ((p < bias) ? (bias + p) : p); };
    const char* strtab      = reinterpret_cast<const char*>(fixPtr(strtabPtr));
    const Elf64_Sym* symtab = reinterpret_cast<const Elf64_Sym*>(fixPtr(symtabPtr));
    const Elf64_Rela* jrela = reinterpret_cast<const Elf64_Rela*>(fixPtr(jmprelPtr));
    const Elf64_Rela* drela = reinterpret_cast<const Elf64_Rela*>(fixPtr(relaPtr));
    if (!strtab || !symtab) return 0;

    int patched = 0;
    auto scan = [&](const Elf64_Rela* rela, size_t bytes) {
        if (!rela || !bytes) return;
        size_t n = bytes / sizeof(Elf64_Rela);
        for (size_t i = 0; i < n; ++i) {
            uint32_t type = ELF64_R_TYPE(rela[i].r_info);
            if (type != R_AARCH64_JUMP_SLOT && type != R_AARCH64_GLOB_DAT) continue;
            uint32_t symIdx = ELF64_R_SYM(rela[i].r_info);
            const char* name = strtab + symtab[symIdx].st_name;
            if (!name || !*name) continue;
            for (size_t j = 0; j < hookCount; ++j) {
                if (std::strcmp(name, hooks[j].sym) != 0) continue;
                void** slot = reinterpret_cast<void**>(bias + rela[i].r_offset);
                uintptr_t page = reinterpret_cast<uintptr_t>(slot) & ~(pageSz - 1);
                if (mprotect(reinterpret_cast<void*>(page), pageSz, PROT_READ | PROT_WRITE) == 0) {
                    if (hooks[j].origOut && !*hooks[j].origOut) *hooks[j].origOut = *slot;
                    *slot = hooks[j].replacement;
                    if (relroStart && page >= relroStart && page < relroEnd) {
                        mprotect(reinterpret_cast<void*>(page), pageSz, PROT_READ);
                    }
                    patched++;
                }
            }
        }
    };
    scan(jrela, pltrelSz);
    scan(drela, relaSz);
    return patched;
}

static int patchNativeLoaderCb(struct dl_phdr_info* info, size_t, void* data) {
    if (!info || !info->dlpi_name || !std::strstr(info->dlpi_name, "libnativeloader.so")) return 0;
    GotHook h[] = {
        {"android_dlopen_ext", reinterpret_cast<void*>(hook_android_dlopen_ext), reinterpret_cast<void**>(&g_orig_dlopen_ext)},
    };
    *static_cast<int*>(data) += patchElfGot(info, h, 1);
    return 1;
}

static int patchAppModulesCb(struct dl_phdr_info* info, size_t, void*) {
    if (!info || !info->dlpi_name || !isTargetAppLib(info->dlpi_name)) return 0;
    uintptr_t base = static_cast<uintptr_t>(info->dlpi_addr);
    if (g_patchedBases.count(base)) return 0;
    g_patchedBases.insert(base);

    GotHook hooks[] = {
        {"dlopen",                reinterpret_cast<void*>(hook_dlopen),               reinterpret_cast<void**>(&g_orig_dlopen)},
        {"android_dlopen_ext",    reinterpret_cast<void*>(hook_android_dlopen_ext),   reinterpret_cast<void**>(&g_orig_dlopen_ext)},
        {"dlsym",                 reinterpret_cast<void*>(hook_dlsym),                reinterpret_cast<void**>(&g_orig_dlsym)},
        {"vkGetInstanceProcAddr", reinterpret_cast<void*>(hook_vkGetInstanceProcAddr),reinterpret_cast<void**>(&g_real_gipa)},
        {"vkGetDeviceProcAddr",   reinterpret_cast<void*>(hook_vkGetDeviceProcAddr),  reinterpret_cast<void**>(&g_real_gdpa)},
        {"vkCreateInstance",      reinterpret_cast<void*>(hook_vkCreateInstance),     reinterpret_cast<void**>(&g_real_createInstance)},
        {"vkCreateDevice",        reinterpret_cast<void*>(hook_vkCreateDevice),       reinterpret_cast<void**>(&g_real_createDevice)},
        {"vkDestroyDevice",       reinterpret_cast<void*>(hook_vkDestroyDevice),      reinterpret_cast<void**>(&g_real_destroyDevice)},
        {"vkGetDeviceQueue",      reinterpret_cast<void*>(hook_vkGetDeviceQueue),     reinterpret_cast<void**>(&g_real_getDeviceQueue)},
        {"vkGetDeviceQueue2",     reinterpret_cast<void*>(hook_vkGetDeviceQueue2),    reinterpret_cast<void**>(&g_real_getDeviceQueue2)},
        {"vkQueueSubmit",         reinterpret_cast<void*>(hook_vkQueueSubmit),        reinterpret_cast<void**>(&g_real_queueSubmit)},
#ifdef VK_VERSION_1_3
        {"vkQueueSubmit2",        reinterpret_cast<void*>(hook_vkQueueSubmit2),       reinterpret_cast<void**>(&g_real_queueSubmit2)},
#endif
        {"vkQueueWaitIdle",       reinterpret_cast<void*>(hook_vkQueueWaitIdle),      reinterpret_cast<void**>(&g_real_queueWaitIdle)},
        {"vkCreateSwapchainKHR",  reinterpret_cast<void*>(hook_vkCreateSwapchainKHR), reinterpret_cast<void**>(&g_real_createSwapchain)},
        {"vkCreateAndroidSurfaceKHR", reinterpret_cast<void*>(hook_vkCreateAndroidSurfaceKHR), reinterpret_cast<void**>(&g_real_createAndroidSurface)},
        {"vkDestroySurfaceKHR",       reinterpret_cast<void*>(hook_vkDestroySurfaceKHR),       reinterpret_cast<void**>(&g_real_destroySurface)},
        {"ANativeWindow_setFrameRate", reinterpret_cast<void*>(hook_ANativeWindow_setFrameRate), reinterpret_cast<void**>(&g_real_anwSetFrameRate)},
        {"ANativeWindow_setFrameRateWithChangeStrategy", reinterpret_cast<void*>(hook_ANativeWindow_setFrameRateWithChangeStrategy), reinterpret_cast<void**>(&g_real_anwSetFrameRateStrat)},
        {"vkDestroySwapchainKHR", reinterpret_cast<void*>(hook_vkDestroySwapchainKHR),reinterpret_cast<void**>(&g_real_destroySwapchain)},
        {"vkQueuePresentKHR",     reinterpret_cast<void*>(hook_vkQueuePresentKHR),    reinterpret_cast<void**>(&g_real_queuePresent)},
        {"vkAcquireNextImageKHR", reinterpret_cast<void*>(hook_vkAcquireNextImageKHR), reinterpret_cast<void**>(&g_real_acquireNextImage)},
        {"eglSwapBuffers",        reinterpret_cast<void*>(hook_eglSwapBuffers),       reinterpret_cast<void**>(&g_real_eglSwapBuffers)},
        {"eglGetProcAddress",     reinterpret_cast<void*>(hook_eglGetProcAddress),    reinterpret_cast<void**>(&g_real_eglGetProcAddress)},
    };
    int n = patchElfGot(info, hooks, sizeof(hooks) / sizeof(hooks[0]));
    if (n > 0) LOGI("Patched %d GOT slots in %s", n, info->dlpi_name);
    return 0;
}

static void patchAllAppModules() {
    std::lock_guard<std::mutex> lk(g_patchMtx);
    dl_iterate_phdr(patchAppModulesCb, nullptr);
}

// =========================================================================
// ROOT COMPANION (Config lookup + Unrestricted /data/local/tmp fgmtkd Spawn)
// =========================================================================
static bool writeFull(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n <= 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

static bool readFull(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = read(fd, p, len);
        if (n <= 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

static bool isGlobalDeniedPackage(const std::string& pkg) {
    static const char* const kDenied[] = {
        "android", "com.android.", "com.google.android.", "com.miui.",
        "com.xiaomi.", "com.mediatek.", "com.qualcomm.", "com.fgmtk.",
        "com.termux", "me.weishu.", "com.rifsxd.", "org.lineageos.",
        "com.topjohnwu.", "io.github.vvb2060."
    };
    for (const char* p : kDenied) {
        if (pkg.compare(0, std::strlen(p), p) == 0) return true;
    }
    return false;
}

static bool ensureTmpDaemon(const char* dstPath) {
    struct stat srcSt{}, dstSt{};
    if (stat(kDaemonBin, &srcSt) != 0) return false;
    if (stat(dstPath, &dstSt) == 0 && dstSt.st_size == srcSt.st_size && dstSt.st_mtime >= srcSt.st_mtime) {
        chmod(dstPath, 0755);
        return true;
    }
    std::string tmpPath = std::string(dstPath) + ".tmp";
    int inFd = open(kDaemonBin, O_RDONLY);
    if (inFd < 0) return false;
    int outFd = open(tmpPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0755);
    if (outFd < 0) { close(inFd); return false; }
    char buf[65536];
    ssize_t n;
    bool ok = true;
    while ((n = read(inFd, buf, sizeof(buf))) > 0) {
        const char* p = buf;
        ssize_t rem = n;
        while (rem > 0) {
            ssize_t w = write(outFd, p, static_cast<size_t>(rem));
            if (w <= 0) { ok = false; break; }
            p += w;
            rem -= w;
        }
        if (!ok) break;
    }
    close(inFd);
    close(outFd);
    if (!ok || chmod(tmpPath.c_str(), 0755) != 0 || rename(tmpPath.c_str(), dstPath) != 0) {
        unlink(tmpPath.c_str());
        return false;
    }
    return true;
}

static void spawnFgmtkdDetached(const std::string& sockName) {
    constexpr const char* kTmpBin = "/data/local/tmp/fgmtkd_z";
    const char* runBin = ensureTmpDaemon(kTmpBin) ? kTmpBin : kDaemonBin;
    if (access(runBin, X_OK) != 0) {
        LOGW("Companion: fgmtkd missing or not executable at %s", runBin);
        return;
    }
    LOGI("Companion: spawning %s --connect %s", runBin, sockName.c_str());
    pid_t pid = fork();
    if (pid == 0) {
        setsid();
        pid_t pid2 = fork();
        if (pid2 == 0) {
            unsetenv("LD_LIBRARY_PATH");
            int dn = open("/dev/null", O_RDONLY);
            if (dn >= 0) { dup2(dn, 0); if (dn > 2) close(dn); }
            int lg = open("/data/local/tmp/fgmtkd_zygisk.log", O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (lg >= 0) { dup2(lg, 1); dup2(lg, 2); if (lg > 2) close(lg); }
            execl(runBin, "fgmtkd_z", "--connect", sockName.c_str(), kModelPath, nullptr);
            _exit(127);
        }
        _exit(0);
    } else if (pid > 0) {
        waitpid(pid, nullptr, 0);
    }
}

static void companionHandler(int fd) {
    uint8_t op = 0;
    if (!readFull(fd, &op, sizeof(op))) return;

    if (op == 1) {
        uint32_t appPid = 0;
        uint32_t pkgLen = 0;
        if (!readFull(fd, &appPid, sizeof(appPid)) || !readFull(fd, &pkgLen, sizeof(pkgLen)) || pkgLen == 0 || pkgLen > 256) return;
        std::string pkg(pkgLen, '\0');
        if (!readFull(fd, pkg.data(), pkgLen)) return;

        bool foundExact = false, foundGlobal = false;
        uint8_t exactEn = 0, globalEn = 0;
        std::string exactCfg, globalCfg;

        std::ifstream in(kConfigPath);
        std::string line;
        while (std::getline(in, line)) {
            auto pos = line.find_first_not_of(" \t\r\n");
            if (pos == std::string::npos || line[pos] == '#') continue;
            std::istringstream iss(line.substr(pos));
            std::string tok;
            iss >> tok;
            std::string rest;
            std::getline(iss, rest);
            bool en = (rest.find("enabled=0") == std::string::npos);
            if (tok == pkg) { foundExact = true; exactEn = en ? 1 : 0; exactCfg = rest; }
            else if (tok == "*") { foundGlobal = true; globalEn = en ? 1 : 0; globalCfg = rest; }
        }

        uint8_t enabled = 0;
        std::string cfgLine;
        if (foundExact) { enabled = exactEn; cfgLine = exactCfg; }
        else if (foundGlobal && globalEn && !isGlobalDeniedPackage(pkg)) { enabled = 1; cfgLine = globalCfg; }

        if (enabled && appPid > 0) {
            spawnFgmtkdDetached("fgmtk_z_" + std::to_string(appPid));
        }
        writeFull(fd, &enabled, sizeof(enabled));
        uint32_t cfgLen = static_cast<uint32_t>(cfgLine.size());
        writeFull(fd, &cfgLen, sizeof(cfgLen));
        if (cfgLen > 0) writeFull(fd, cfgLine.data(), cfgLen);
    }
}

static int bindAbstractListener(const std::string& name) {
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path + 1, name.c_str(), sizeof(addr.sun_path) - 2);
    socklen_t len = offsetof(sockaddr_un, sun_path) + 1 + name.size();
    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), len) < 0 || listen(fd, 2) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

class FgmtkZygiskModule : public zygisk::ModuleBase {
public:
    void onLoad(zygisk::Api* api, JNIEnv* env) override {
        api_ = api;
        env_ = env;
    }

    void preAppSpecialize(zygisk::AppSpecializeArgs* args) override {
        if (!args || !args->nice_name || args->uid < 10000) {
            api_->setOption(zygisk::Option::DLCLOSE_MODULE_LIBRARY);
            return;
        }
        const char* raw = env_->GetStringUTFChars(args->nice_name, nullptr);
        if (raw) {
            pkg_ = raw;
            env_->ReleaseStringUTFChars(args->nice_name, raw);
        }
        if (pkg_.empty()) {
            api_->setOption(zygisk::Option::DLCLOSE_MODULE_LIBRARY);
            return;
        }

        std::string queryPkg = pkg_;
        size_t colon = pkg_.find(':');
        if (colon != std::string::npos) {
            std::string suffix = pkg_.substr(colon + 1);
            for (char& c : suffix) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            }
            bool allowSub = (suffix == "game" || suffix == "render" || suffix == "engine" ||
                             suffix == "main" || suffix == "play" || suffix == "unity" ||
                             suffix == "unreal" || suffix == "jvm" || suffix == "gl" ||
                             suffix == "vulkan" || suffix.find("game") != std::string::npos ||
                             suffix.find("render") != std::string::npos);
            if (!allowSub) {
                api_->setOption(zygisk::Option::DLCLOSE_MODULE_LIBRARY);
                return;
            }
            queryPkg = pkg_.substr(0, colon);
        }

        int cfd = api_->connectCompanion();
        if (cfd >= 0) {
            uint8_t op = 1;
            uint32_t appPid = static_cast<uint32_t>(getpid());
            uint32_t len = static_cast<uint32_t>(queryPkg.size());
            if (writeFull(cfd, &op, sizeof(op)) && writeFull(cfd, &appPid, sizeof(appPid)) &&
                writeFull(cfd, &len, sizeof(len)) && writeFull(cfd, queryPkg.data(), len)) {
                uint8_t en = 0;
                uint32_t cfgLen = 0;
                if (readFull(cfd, &en, sizeof(en)) && readFull(cfd, &cfgLen, sizeof(cfgLen))) {
                    enabled_ = (en != 0);
                    if (cfgLen > 0 && cfgLen <= 1024) {
                        cfgStr_.resize(cfgLen);
                        readFull(cfd, cfgStr_.data(), cfgLen);
                    }
                }
            }
            close(cfd);
        }

        if (!enabled_) {
            api_->setOption(zygisk::Option::DLCLOSE_MODULE_LIBRARY);
        }
    }

    void postAppSpecialize(const zygisk::AppSpecializeArgs*) override {
        if (!enabled_) return;

        g_pkg = pkg_;
        parseConfigString(cfgStr_, g_cfg);

        std::string sockName = "fgmtk_z_" + std::to_string(getpid());
        g_listenFd = bindAbstractListener(sockName);

        int nlPatched = 0;
        dl_iterate_phdr(patchNativeLoaderCb, &nlPatched);
        patchAllAppModules();

        LOGI("Armed async %s hook (%s) for %s (nativeloader=%d sock=@%s listenFd=%d cfg:%s)",
             g_cfg.api.c_str(), g_cfg.backend.c_str(), pkg_.c_str(), nlPatched, sockName.c_str(), g_listenFd, cfgStr_.c_str());
    }

    void preServerSpecialize(zygisk::ServerSpecializeArgs*) override {
        api_->setOption(zygisk::Option::DLCLOSE_MODULE_LIBRARY);
    }

private:
    zygisk::Api* api_ = nullptr;
    JNIEnv* env_ = nullptr;
    std::string pkg_;
    std::string cfgStr_;
    bool enabled_ = false;
};

} // namespace

REGISTER_ZYGISK_MODULE(FgmtkZygiskModule)
REGISTER_ZYGISK_COMPANION(companionHandler)
