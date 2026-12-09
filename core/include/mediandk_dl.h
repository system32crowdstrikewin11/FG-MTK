#pragma once
#include <android/hardware_buffer.h>
#include <android/native_window.h>
#include <dlfcn.h>
#include <cstdint>

struct AImage;
struct AImageReader;
typedef int32_t media_status_t;

enum {
    AMEDIA_OK = 0,
    AIMAGE_FORMAT_RGBA_8888 = 0x1,
};

struct MediaNdkAPI {
    media_status_t (*AImageReader_newWithUsage)(int32_t width, int32_t height, int32_t format,
                                                uint64_t usage, int32_t maxImages, AImageReader** reader);
    void (*AImageReader_delete)(AImageReader* reader);
    media_status_t (*AImageReader_getWindow)(AImageReader* reader, ANativeWindow** window);
    media_status_t (*AImageReader_acquireLatestImage)(AImageReader* reader, AImage** image);
    media_status_t (*AImage_getHardwareBuffer)(const AImage* image, AHardwareBuffer** buffer);
    void (*AImage_delete)(AImage* image);
};

static inline bool loadMediaNdk(MediaNdkAPI& api) {
    static void* lib = dlopen("libmediandk.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return false;
    #define MSYM(name) do { *(void**)(&api.name) = dlsym(lib, #name); if (!api.name) return false; } while (0)
    MSYM(AImageReader_newWithUsage);
    MSYM(AImageReader_delete);
    MSYM(AImageReader_getWindow);
    MSYM(AImageReader_acquireLatestImage);
    MSYM(AImage_getHardwareBuffer);
    MSYM(AImage_delete);
    #undef MSYM
    return true;
}
