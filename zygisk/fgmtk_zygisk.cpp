#include <android/log.h>
#include <dlfcn.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include "zygisk.hpp"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  "FGMTK_ZYGISK", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN,  "FGMTK_ZYGISK", __VA_ARGS__)

namespace {

constexpr const char* kConfigPath  = "/data/adb/fgmtk/targets.conf";
constexpr const char* kLayerDir    = "/system/lib64/fgmtk";
constexpr const char* kLayerName   = "VK_LAYER_FGMTK_fsr3";
constexpr const char* kLayerSoName = "libVkLayer_FGMTK_fsr3.so";

constexpr uint64_t kAndroidDlextUseNamespace = 0x200ULL;

struct BionicDlExtInfo {
    uint64_t flags;
    void*    reserved_addr;
    size_t   reserved_size;
    int      relro_fd;
    int      library_fd;
    int64_t  library_fd_offset;
    void*    library_namespace;
};

static void* const kFakeNs = reinterpret_cast<void*>(static_cast<uintptr_t>(1));

alignas(16) static uint8_t g_layerPathsBuf[64]{};
alignas(16) static uint8_t g_debugLayersBuf[64]{};
static bool g_stringsReady = false;

using StrAssignFn   = void* (*)(void*, const char*);
using IsDbgFn       = bool (*)(void*);
using GetStrFn      = const void* (*)(void*);
using GetNsFn       = void* (*)(void*);
using DlOpenExtFn   = void* (*)(const char*, int, const BionicDlExtInfo*);

static IsDbgFn     orig_isDebuggable     = nullptr;
static GetStrFn    orig_getLayerPaths    = nullptr;
static GetStrFn    orig_getDebugLayers   = nullptr;
static GetNsFn     orig_getAppNamespace  = nullptr;
static DlOpenExtFn orig_android_dlopen   = nullptr;

static void initSystemStrings() {
    if (g_stringsReady) return;
    auto assignFn = reinterpret_cast<StrAssignFn>(
        dlsym(RTLD_DEFAULT, "_ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKc"));
    if (assignFn) {
        assignFn(g_layerPathsBuf, kLayerDir);
        assignFn(g_debugLayersBuf, kLayerName);
    } else {
        // Fallback: libc++ ABI v1 little-endian SSO layout (both strings are 19 chars <= 22)
        g_layerPathsBuf[0] = static_cast<uint8_t>(std::strlen(kLayerDir) << 1);
        std::memcpy(g_layerPathsBuf + 1, kLayerDir, std::strlen(kLayerDir) + 1);
        g_debugLayersBuf[0] = static_cast<uint8_t>(std::strlen(kLayerName) << 1);
        std::memcpy(g_debugLayersBuf + 1, kLayerName, std::strlen(kLayerName) + 1);
    }
    g_stringsReady = true;
}

static bool hook_isDebuggable(void*) {
    return true;
}

static const void* hook_getLayerPaths(void*) {
    initSystemStrings();
    return g_layerPathsBuf;
}

static const void* hook_getDebugLayers(void*) {
    initSystemStrings();
    return g_debugLayersBuf;
}

static void* hook_getAppNamespace(void* self) {
    void* ns = orig_getAppNamespace ? orig_getAppNamespace(self) : nullptr;
    return ns ? ns : kFakeNs;
}

static void* hook_android_dlopen_ext(const char* filename, int flag, const BionicDlExtInfo* ext) {
    const bool isOurs = (filename && std::strstr(filename, kLayerSoName) != nullptr);
    const bool isFake = (ext && (ext->flags & kAndroidDlextUseNamespace) && ext->library_namespace == kFakeNs);
    if (isOurs || isFake) {
        void* handle = dlopen(filename, flag);
        LOGI("dlopen bypass for %s -> %p (%s)", filename ? filename : "null", handle, handle ? "ok" : dlerror());
        return handle;
    }
    return orig_android_dlopen ? orig_android_dlopen(filename, flag, ext) : dlopen(filename, flag);
}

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

static bool findLibMap(const char* suffix, dev_t& outDev, ino_t& outIno) {
    std::ifstream f("/proc/self/maps");
    std::string line;
    while (std::getline(f, line)) {
        if (line.find(suffix) == std::string::npos) continue;
        unsigned long long start = 0, end = 0, offset = 0, ino = 0;
        unsigned int maj = 0, min = 0;
        char perms[8]{};
        if (std::sscanf(line.c_str(), "%llx-%llx %7s %llx %x:%x %llu",
                        &start, &end, perms, &offset, &maj, &min, &ino) == 7 && ino != 0) {
            outDev = makedev(maj, min);
            outIno = static_cast<ino_t>(ino);
            return true;
        }
    }
    return false;
}

// Root companion: reads /data/adb/fgmtk/targets.conf without untrusted_app SELinux issues
static void companionHandler(int fd) {
    uint32_t pkgLen = 0;
    if (!readFull(fd, &pkgLen, sizeof(pkgLen)) || pkgLen == 0 || pkgLen > 256) return;
    std::string pkg(pkgLen, '\0');
    if (!readFull(fd, pkg.data(), pkgLen)) return;

    uint8_t enabled = 0;
    std::string cfgLine;
    std::ifstream in(kConfigPath);
    std::string line;
    while (std::getline(in, line)) {
        auto pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos || line[pos] == '#') continue;
        std::istringstream iss(line.substr(pos));
        std::string firstTok;
        iss >> firstTok;
        if (firstTok == pkg) {
            std::string rest;
            std::getline(iss, rest);
            if (rest.find("enabled=0") == std::string::npos) {
                enabled = 1;
                cfgLine = rest;
            }
            break;
        }
    }

    writeFull(fd, &enabled, sizeof(enabled));
    uint32_t cfgLen = static_cast<uint32_t>(cfgLine.size());
    writeFull(fd, &cfgLen, sizeof(cfgLen));
    if (cfgLen > 0) writeFull(fd, cfgLine.data(), cfgLen);
}

class FgmtkZygiskModule : public zygisk::ModuleBase {
public:
    void onLoad(zygisk::Api* api, JNIEnv* env) override {
        api_ = api;
        env_ = env;
    }

    void preAppSpecialize(zygisk::AppSpecializeArgs* args) override {
        if (!args || !args->nice_name) {
            api_->setOption(zygisk::Option::DLCLOSE_MODULE_LIBRARY);
            return;
        }
        const char* raw = env_->GetStringUTFChars(args->nice_name, nullptr);
        if (raw) {
            pkg_ = raw;
            env_->ReleaseStringUTFChars(args->nice_name, raw);
            auto colon = pkg_.find(':');
            if (colon != std::string::npos) pkg_.resize(colon);
        }
        if (pkg_.empty()) {
            api_->setOption(zygisk::Option::DLCLOSE_MODULE_LIBRARY);
            return;
        }

        int cfd = api_->connectCompanion();
        if (cfd >= 0) {
            uint32_t len = static_cast<uint32_t>(pkg_.size());
            if (writeFull(cfd, &len, sizeof(len)) && writeFull(cfd, pkg_.data(), len)) {
                uint8_t en = 0;
                uint32_t cfgLen = 0;
                if (readFull(cfd, &en, sizeof(en)) && readFull(cfd, &cfgLen, sizeof(cfgLen))) {
                    enabled_ = (en != 0);
                    if (cfgLen > 0 && cfgLen <= 1024) {
                        cfg_.resize(cfgLen);
                        readFull(cfd, cfg_.data(), cfgLen);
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

        setenv("FGMTK_CFG", cfg_.empty() ? "enabled=1 preset=60to120 present=fifo backend=gpu" : cfg_.c_str(), 1);
        initSystemStrings();

        if (!dlopen("libvulkan.so", RTLD_NOW | RTLD_NOLOAD)) {
            dlopen("libvulkan.so", RTLD_NOW);
        }

        dev_t vkDev = 0;
        ino_t vkIno = 0;
        if (!findLibMap("/libvulkan.so", vkDev, vkIno)) {
            LOGW("libvulkan.so not mapped for %s", pkg_.c_str());
            return;
        }

        api_->pltHookRegister(vkDev, vkIno, "_ZN7android11GraphicsEnv12isDebuggableEv",
                              reinterpret_cast<void*>(hook_isDebuggable), reinterpret_cast<void**>(&orig_isDebuggable));
        api_->pltHookRegister(vkDev, vkIno, "_ZN7android11GraphicsEnv13getLayerPathsEv",
                              reinterpret_cast<void*>(hook_getLayerPaths), reinterpret_cast<void**>(&orig_getLayerPaths));
        api_->pltHookRegister(vkDev, vkIno, "_ZN7android11GraphicsEnv14getDebugLayersEv",
                              reinterpret_cast<void*>(hook_getDebugLayers), reinterpret_cast<void**>(&orig_getDebugLayers));
        api_->pltHookRegister(vkDev, vkIno, "_ZN7android11GraphicsEnv15getAppNamespaceEv",
                              reinterpret_cast<void*>(hook_getAppNamespace), reinterpret_cast<void**>(&orig_getAppNamespace));
        api_->pltHookRegister(vkDev, vkIno, "android_dlopen_ext",
                              reinterpret_cast<void*>(hook_android_dlopen_ext), reinterpret_cast<void**>(&orig_android_dlopen));

        if (api_->pltHookCommit()) {
            LOGI("Armed VK_LAYER_FGMTK_fsr3 for %s (cfg:%s)", pkg_.c_str(), cfg_.c_str());
        } else {
            LOGW("pltHookCommit failed for %s", pkg_.c_str());
        }
    }

    void preServerSpecialize(zygisk::ServerSpecializeArgs*) override {
        api_->setOption(zygisk::Option::DLCLOSE_MODULE_LIBRARY);
    }

private:
    zygisk::Api* api_ = nullptr;
    JNIEnv*      env_ = nullptr;
    std::string  pkg_;
    std::string  cfg_;
    bool         enabled_ = false;
};

} // namespace

REGISTER_ZYGISK_MODULE(FgmtkZygiskModule)
REGISTER_ZYGISK_COMPANION(companionHandler)
