#pragma once
#include <cerrno>
#include <cstdint>
#include <sys/socket.h>
#include <unistd.h>

constexpr const char* FGMTK_SOCKET_NAME = "fgmtk_ctl";
constexpr uint32_t FGMTK_IPC_MAGIC = 0x4B544D46; // "FMTK"
constexpr uint32_t FGMTK_MAX_SLOTS = 16;

enum FgIpcOp : uint32_t {
    FG_OP_INIT         = 1,
    FG_OP_REG_BUF      = 2, // Followed by AHardwareBuffer_sendHandleToUnixSocket
    FG_OP_STEP         = 3,
    FG_OP_STOP         = 4,
    FG_OP_INIT_NPU     = 5, // Pure MDLA 5.0 NPU session (zero Vulkan device in fgmtkd)
    FG_OP_REG_NPU_SLOT = 6, // Followed by 2 AHardwareBuffers (lowTensor, flowTensor)
    FG_OP_RUN_NPU      = 7, // Execute MDLA 5.0 NPU on slot (0% GPU usage in fgmtkd)
    FG_OP_INIT_FSR4    = 8, // Init FSR 4.1.2 Lite S8 MDLA 5.0 session
    FG_OP_REG_FSR4_SLOT= 9, // Followed by 1 AHardwareBuffer (25MB zero-copy scratch)
    FG_OP_RUN_FSR4     = 10,// Execute FSR 4.1.2 Lite S8 on MDLA 5.0 slot
};

enum FgSlotKind : uint32_t {
    FG_SLOT_INPUT  = 0,
    FG_SLOT_OUTPUT = 1,
};

#pragma pack(push, 1)
struct FgIpcHdr {
    uint32_t magic;
    uint32_t op;
    uint32_t payloadBytes;
};

struct FgInitReq {
    uint32_t inW;
    uint32_t inH;
    uint32_t outW;
    uint32_t outH;
};

struct FgInitResp {
    int32_t status;       // 0 = OK
    float compileMs;
    uint32_t hwFences;    // 1 = active
};

struct FgRegBufReq {
    uint32_t kind;        // FG_SLOT_INPUT or FG_SLOT_OUTPUT
    uint32_t slotIdx;     // 0 .. FGMTK_MAX_SLOTS - 1
    uint32_t width;
    uint32_t height;
};

struct FgStepReq {
    uint32_t t0Slot;
    uint32_t t1Slot;
    uint32_t outSlot;
    float sharpness;
    uint32_t sceneCut;
};

struct FgStepResp {
    int32_t status;       // 0 = OK
    float frameMs;
    uint32_t usedFences;
};

struct FgInitNpuResp {
    int32_t  status;         // 0 = OK
    float    compileMs;
    uint32_t lowW;
    uint32_t lowH;
    uint32_t flowW;
    uint32_t flowH;
    uint32_t lowAllocBytes;
    uint32_t flowAllocBytes;
};

struct FgRegNpuSlotReq {
    uint32_t slotIdx;        // 0 .. FGMTK_MAX_SLOTS - 1
};

struct FgRunNpuReq {
    uint32_t slotIdx;        // 0 .. FGMTK_MAX_SLOTS - 1
};

struct FgRunNpuResp {
    int32_t status;          // 0 = OK
    float   npuMs;
};

struct FgInitFsr4Resp {
    int32_t  status;         // 0 = OK
    float    compileMs;
    uint32_t inW;
    uint32_t inH;
    uint32_t inAllocBytes;
    uint32_t outAllocBytes;
    uint32_t outOffset;
    uint32_t slotBytes;
};

struct FgRegFsr4SlotReq {
    uint32_t slotIdx;        // 0 .. 3
    uint32_t inOffset;
    uint32_t outOffset;
};
#pragma pack(pop)

static inline bool fgSendAll(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += n;
        len -= size_t(n);
    }
    return true;
}

static inline bool fgRecvAll(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += n;
        len -= size_t(n);
    }
    return true;
}
