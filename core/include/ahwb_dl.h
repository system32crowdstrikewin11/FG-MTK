#pragma once
#include <android/hardware_buffer.h>
#include <dlfcn.h>

static inline void* ahwb_lib() {
    static void* lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    return lib;
}
static inline int dl_AHardwareBuffer_allocate(const AHardwareBuffer_Desc* d, AHardwareBuffer** out) {
    static auto fn = ahwb_lib() ? reinterpret_cast<int(*)(const AHardwareBuffer_Desc*, AHardwareBuffer**)>(
        dlsym(ahwb_lib(), "AHardwareBuffer_allocate")) : nullptr;
    return fn ? fn(d, out) : -1;
}
static inline void dl_AHardwareBuffer_release(AHardwareBuffer* buf) {
    static auto fn = ahwb_lib() ? reinterpret_cast<void(*)(AHardwareBuffer*)>(
        dlsym(ahwb_lib(), "AHardwareBuffer_release")) : nullptr;
    if (fn) fn(buf);
}
#define AHardwareBuffer_allocate dl_AHardwareBuffer_allocate
#define AHardwareBuffer_release  dl_AHardwareBuffer_release
