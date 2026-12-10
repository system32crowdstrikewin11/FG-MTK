#include <android/log.h>
#include <dlfcn.h>
#include <elf.h>
#include <link.h>
#include <sys/mman.h>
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

using StrAssignFn = void* (*)(void*, const char*);
using IsDbgFn     = bool (*)(void*);
using GetStrFn    = const void* (*)(void*);
using GetNsFn     = void* (*)(void*);
using DlOpenExtFn = void* (*)(const char*, int, const BionicDlExtInfo*);

static StrAssignFn g_strAssign         = nullptr;
static bool        g_strLayoutProbed   = false;
static bool        g_strAltLayout      = false;
static int         g_strLongPtrWordIdx = 2;

static IsDbgFn     orig_isDebuggable    = nullptr;
static GetStrFn    orig_getLayerPaths   = nullptr;
static GetStrFn    orig_getDebugLayers  = nullptr;
static GetNsFn     orig_getAppNamespace = nullptr;
static DlOpenExtFn orig_android_dlopen  = nullptr;

static bool g_loggedLayerPaths  = false;
static bool g_loggedDebugLayers = false;

static void probeSystemLibcxxLayout() {
    if (g_strLayoutProbed) return;
    g_strLayoutProbed = true;
    g_strAssign = reinterpret_cast<StrAssignFn>(
        dlsym(RTLD_DEFAULT, "_ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKc"));
    if (!g_strAssign) return;

    alignas(16) uint8_t shortProbe[64]{};
    g_strAssign(shortProbe, "fgmtk");
    if (std::memcmp(shortProbe, "fgmtk", 5) == 0) {
        g_strAltLayout = true;
    } else {
        g_strAltLayout = false;
    }

    alignas(16) uint8_t longProbe[64]{};
    const char* longLit = "0123456789012345678901234567890123456789";
    g_strAssign(longProbe, longLit);
    const auto* words = reinterpret_cast<const uintptr_t*>(longProbe);
    for (int i = 0; i < 3; ++i) {
        if (words[i] > 0x10000ULL) {
            const char* p = reinterpret_cast<const char*>(words[i]);
            if (p[0] == '0' && p[1] == '1' && p[2] == '2' && p[3] == '3') {
                g_strLongPtrWordIdx = i;
                break;
            }
        }
    }
    LOGI("Probed libc++ std::string layout: alt=%d longPtrWord=%d", g_strAltLayout ? 1 : 0, g_strLongPtrWordIdx);
}

static std::string readSystemString(const void* strObj) {
    if (!strObj) return {};
    probeSystemLibcxxLayout();
    const auto* b = static_cast<const uint8_t*>(strObj);
    const auto* words = static_cast<const uintptr_t*>(strObj);
    bool isLong = g_strAltLayout ? ((b[23] & 0x80u) != 0u) : ((b[0] & 0x01u) != 0u);
    if (!isLong) {
        const char* p = reinterpret_cast<const char*>(g_strAltLayout ? b : (b + 1));
        return std::string(p, strnlen(p, 22));
    }
    const char* p = reinterpret_cast<const char*>(words[g_strLongPtrWordIdx]);
    return p ? std::string(p) : std::string();
}

static void writeSystemString(uint8_t* dstBuf, const std::string& val) {
    probeSystemLibcxxLayout();
    if (g_strAssign) {
        g_strAssign(dstBuf, val.c_str());
    } else {
        size_t n = val.size() > 22 ? 22 : val.size();
        dstBuf[0] = static_cast<uint8_t>(n << 1);
        std::memcpy(dstBuf + 1, val.data(), n);
        dstBuf[1 + n] = '\0';
    }
}

static bool hook_isDebuggable(void*) {
    return true;
}

static const void* hook_getLayerPaths(void* self) {
    std::string orig = orig_getLayerPaths ? readSystemString(orig_getLayerPaths(self)) : std::string();
    std::string merged;
    if (orig.find(kLayerDir) == std::string::npos) {
        merged = std::string(kLayerDir) + ":" + orig;
    } else {
        merged = orig;
    }
    if (!merged.empty() && merged.back() != ':') {
        merged.push_back(':');
    }
    writeSystemString(g_layerPathsBuf, merged);
    if (!g_loggedLayerPaths) {
        g_loggedLayerPaths = true;
        LOGI("hook_getLayerPaths -> %s", merged.c_str());
    }
    return g_layerPathsBuf;
}

static const void* hook_getDebugLayers(void* self) {
    std::string orig = orig_getDebugLayers ? readSystemString(orig_getDebugLayers(self)) : std::string();
    std::string merged = orig;
    if (merged.find(kLayerName) == std::string::npos) {
        if (!merged.empty() && merged.back() != ':') merged.push_back(':');
        merged += kLayerName;
    }
    writeSystemString(g_debugLayersBuf, merged);
    if (!g_loggedDebugLayers) {
        g_loggedDebugLayers = true;
        LOGI("hook_getDebugLayers -> %s", merged.c_str());
    }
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

struct GotHookEntry {
    const char* sym;
    void*       replacement;
    void**      origOut;
    bool        patched;
};

struct GotPatchCtx {
    GotHookEntry* hooks;
    size_t        count;
    int           patchedCount;
};

static void scanRelaTable(uintptr_t bias, const Elf64_Rela* rela, size_t relaBytes,
                          const Elf64_Sym* symtab, const char* strtab,
                          size_t pageSize, GotPatchCtx* ctx) {
    if (!rela || !relaBytes || !symtab || !strtab) return;
    size_t n = relaBytes / sizeof(Elf64_Rela);
    for (size_t i = 0; i < n; ++i) {
        uint32_t type = ELF64_R_TYPE(rela[i].r_info);
        if (type != R_AARCH64_JUMP_SLOT && type != R_AARCH64_GLOB_DAT) continue;
        uint32_t symIdx = ELF64_R_SYM(rela[i].r_info);
        const char* name = strtab + symtab[symIdx].st_name;
        if (!name || !*name) continue;
        for (size_t j = 0; j < ctx->count; ++j) {
            auto& h = ctx->hooks[j];
            if (std::strcmp(name, h.sym) != 0) continue;
            void** slot = reinterpret_cast<void**>(bias + rela[i].r_offset);
            uintptr_t page = reinterpret_cast<uintptr_t>(slot) & ~(pageSize - 1);
            if (mprotect(reinterpret_cast<void*>(page), pageSize, PROT_READ | PROT_WRITE) == 0) {
                if (h.origOut && !*h.origOut) *h.origOut = *slot;
                *slot = h.replacement;
                h.patched = true;
                ctx->patchedCount++;
                LOGI("GOT patched %s @ %p (orig=%p)", h.sym, slot, h.origOut ? *h.origOut : nullptr);
            } else {
                LOGW("mprotect failed for %s @ %p", h.sym, slot);
            }
        }
    }
}

static int patchLibVulkanCb(struct dl_phdr_info* info, size_t, void* data) {
    if (!info || !info->dlpi_name || !std::strstr(info->dlpi_name, "/libvulkan.so")) return 0;
    auto* ctx = static_cast<GotPatchCtx*>(data);
    uintptr_t bias = static_cast<uintptr_t>(info->dlpi_addr);

    const Elf64_Dyn* dyn = nullptr;
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        if (info->dlpi_phdr[i].p_type == PT_DYNAMIC) {
            dyn = reinterpret_cast<const Elf64_Dyn*>(bias + info->dlpi_phdr[i].p_vaddr);
            break;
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
    auto fixPtr = [bias](uintptr_t p) -> uintptr_t {
        if (!p) return 0;
        return (p < bias) ? (bias + p) : p;
    };
    const char* strtab      = reinterpret_cast<const char*>(fixPtr(strtabPtr));
    const Elf64_Sym* symtab = reinterpret_cast<const Elf64_Sym*>(fixPtr(symtabPtr));
    const Elf64_Rela* jrela = reinterpret_cast<const Elf64_Rela*>(fixPtr(jmprelPtr));
    const Elf64_Rela* drela = reinterpret_cast<const Elf64_Rela*>(fixPtr(relaPtr));

    size_t pageSize = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    scanRelaTable(bias, jrela, pltrelSz, symtab, strtab, pageSize, ctx);
    scanRelaTable(bias, drela, relaSz,   symtab, strtab, pageSize, ctx);
    return 1;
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

static bool isGlobalDeniedPackage(const std::string& pkg) {
    static const char* const kDeniedPrefixes[] = {
        "android", "com.android.", "com.google.android.", "com.miui.",
        "com.xiaomi.", "com.mediatek.", "com.qualcomm.", "com.fgmtk.",
        "com.termux", "me.weishu.", "com.rifsxd.", "org.lineageos.",
        "com.topjohnwu.", "io.github.vvb2060."
    };
    for (const char* pfx : kDeniedPrefixes) {
        size_t len = std::strlen(pfx);
        if (pkg.compare(0, len, pfx) == 0) return true;
    }
    return false;
}

// Root companion: reads /data/adb/fgmtk/targets.conf (supports per-app rules + global '*' fallback)
static void companionHandler(int fd) {
    uint32_t pkgLen = 0;
    if (!readFull(fd, &pkgLen, sizeof(pkgLen)) || pkgLen == 0 || pkgLen > 256) return;
    std::string pkg(pkgLen, '\0');
    if (!readFull(fd, pkg.data(), pkgLen)) return;

    bool foundExact = false;
    uint8_t exactEnabled = 0;
    std::string exactCfg;

    bool foundGlobal = false;
    uint8_t globalEnabled = 0;
    std::string globalCfg;

    std::ifstream in(kConfigPath);
    std::string line;
    while (std::getline(in, line)) {
        auto pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos || line[pos] == '#') continue;
        std::istringstream iss(line.substr(pos));
        std::string firstTok;
        iss >> firstTok;
        std::string rest;
        std::getline(iss, rest);
        bool en = (rest.find("enabled=0") == std::string::npos);

        if (firstTok == pkg) {
            foundExact = true;
            exactEnabled = en ? 1 : 0;
            exactCfg = rest;
        } else if (firstTok == "*") {
            foundGlobal = true;
            globalEnabled = en ? 1 : 0;
            globalCfg = rest;
        }
    }

    uint8_t enabled = 0;
    std::string cfgLine;
    if (foundExact) {
        enabled = exactEnabled;
        cfgLine = exactCfg;
    } else if (foundGlobal && globalEnabled && !isGlobalDeniedPackage(pkg)) {
        enabled = 1;
        cfgLine = globalCfg;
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
        if (!args || !args->nice_name || args->uid < 10000) {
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
        setenv("FGMTK_PKG", pkg_.c_str(), 1);
        probeSystemLibcxxLayout();

        if (!dlopen("libvulkan.so", RTLD_NOW | RTLD_NOLOAD)) {
            dlopen("libvulkan.so", RTLD_NOW);
        }

        GotHookEntry hooks[] = {
            {"_ZN7android11GraphicsEnv12isDebuggableEv",    reinterpret_cast<void*>(hook_isDebuggable),    reinterpret_cast<void**>(&orig_isDebuggable),    false},
            {"_ZN7android11GraphicsEnv13getLayerPathsEv",   reinterpret_cast<void*>(hook_getLayerPaths),   reinterpret_cast<void**>(&orig_getLayerPaths),   false},
            {"_ZN7android11GraphicsEnv14getDebugLayersEv",  reinterpret_cast<void*>(hook_getDebugLayers),  reinterpret_cast<void**>(&orig_getDebugLayers),  false},
            {"_ZN7android11GraphicsEnv15getAppNamespaceEv", reinterpret_cast<void*>(hook_getAppNamespace), reinterpret_cast<void**>(&orig_getAppNamespace), false},
            {"android_dlopen_ext",                          reinterpret_cast<void*>(hook_android_dlopen_ext), reinterpret_cast<void**>(&orig_android_dlopen), false},
        };
        GotPatchCtx ctx{hooks, sizeof(hooks) / sizeof(hooks[0]), 0};
        dl_iterate_phdr(patchLibVulkanCb, &ctx);

        LOGI("Armed VK_LAYER_FGMTK_fsr3 for %s (patched=%d/5 cfg:%s)",
             pkg_.c_str(), ctx.patchedCount, cfg_.c_str());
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
