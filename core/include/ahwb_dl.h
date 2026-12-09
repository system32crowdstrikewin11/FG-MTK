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
static inline int dl_AHardwareBuffer_sendHandleToUnixSocket(const AHardwareBuffer* buf, int socketFd) {
    static auto fn = ahwb_lib() ? reinterpret_cast<int(*)(const AHardwareBuffer*, int)>(
        dlsym(ahwb_lib(), "AHardwareBuffer_sendHandleToUnixSocket")) : nullptr;
    return fn ? fn(buf, socketFd) : -1;
}
static inline int dl_AHardwareBuffer_recvHandleFromUnixSocket(int socketFd, AHardwareBuffer** outBuf) {
    static auto fn = ahwb_lib() ? reinterpret_cast<int(*)(int, AHardwareBuffer**)>(
        dlsym(ahwb_lib(), "AHardwareBuffer_recvHandleFromUnixSocket")) : nullptr;
    return fn ? fn(socketFd, outBuf) : -1;
}

#define AHardwareBuffer_allocate                 dl_AHardwareBuffer_allocate
#define AHardwareBuffer_release                  dl_AHardwareBuffer_release
#define AHardwareBuffer_sendHandleToUnixSocket   dl_AHardwareBuffer_sendHandleToUnixSocket
#define AHardwareBuffer_recvHandleFromUnixSocket dl_AHardwareBuffer_recvHandleFromUnixSocket
