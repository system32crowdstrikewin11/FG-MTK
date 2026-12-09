#include <android/hardware_buffer.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <numeric>
#include <string>
#include <vector>

// Minimal Neuron Adapter C ABI (matches MediaTek NeuroPilot 7)
struct NeuronModel;
struct NeuronCompilation;
struct NeuronExecution;
struct NeuronMemory;
struct NeuronDevice;

struct NeuronRuntimeVersion {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
    uint8_t reserved[13];
};

struct NeuronOperandType {
    int32_t type;
    uint32_t dimensionCount;
    const uint32_t* dimensions;
    float scale;
    int32_t zeroPoint;
};

enum {
    NEURON_NO_ERROR = 0,
    NEURON_INT32 = 1,
    NEURON_TENSOR_FLOAT16 = 8,
    NEURON_CONV_2D = 3,
    NEURON_FUSED_NONE = 0,
    NEURON_FUSED_RELU = 1,
    NEURON_PADDING_SAME = 1,
    NEURON_PREFER_SUSTAINED_SPEED = 2,
    NEURON_PRIORITY_HIGH = 110,
};

struct NeuronAPI {
    int (*getVersion)(NeuronRuntimeVersion*);
    int (*getDeviceCount)(uint32_t*);
    int (*getDevice)(uint32_t, NeuronDevice**);
    int (*deviceGetName)(const NeuronDevice*, const char**);
    int (*deviceGetDescription)(const NeuronDevice*, const char**);

    int (*modelCreate)(NeuronModel**);
    void (*modelFree)(NeuronModel*);
    int (*modelAddOperand)(NeuronModel*, const NeuronOperandType*);
    int (*modelSetOperandValue)(NeuronModel*, int32_t, const void*, size_t);
    int (*modelAddOperation)(NeuronModel*, int32_t, uint32_t, const uint32_t*, uint32_t, const uint32_t*);
    int (*modelIdentifyInputsAndOutputs)(NeuronModel*, uint32_t, const uint32_t*, uint32_t, const uint32_t*);
    int (*modelFinish)(NeuronModel*);
    int (*modelGetSupportedOpsForDevices)(const NeuronModel*, const NeuronDevice* const*, uint32_t, bool*);

    int (*compCreateForDevices)(const NeuronModel*, const NeuronDevice* const*, uint32_t, NeuronCompilation**);
    void (*compFree)(NeuronCompilation*);
    int (*compSetPreference)(NeuronCompilation*, int32_t);
    int (*compSetPriority)(NeuronCompilation*, int32_t);
    int (*compFinish)(NeuronCompilation*);
    int (*compGetInputPaddedSize)(NeuronCompilation*, int32_t, size_t*);
    int (*compGetOutputPaddedSize)(NeuronCompilation*, int32_t, size_t*);

    int (*execCreate)(NeuronCompilation*, NeuronExecution**);
    void (*execFree)(NeuronExecution*);
    int (*execSetBoostHint)(NeuronExecution*, uint8_t);
    int (*execSetInput)(NeuronExecution*, int32_t, const NeuronOperandType*, const void*, size_t);
    int (*execSetOutput)(NeuronExecution*, int32_t, const NeuronOperandType*, void*, size_t);
    int (*execSetInputFromMemory)(NeuronExecution*, int32_t, const NeuronOperandType*, const NeuronMemory*, size_t, size_t);
    int (*execSetOutputFromMemory)(NeuronExecution*, int32_t, const NeuronOperandType*, const NeuronMemory*, size_t, size_t);
    int (*execCompute)(NeuronExecution*);

    int (*memCreateFromAHWB)(const AHardwareBuffer*, NeuronMemory**);
    void (*memFree)(NeuronMemory*);
};

#define LOAD_SYM(handle, dst, name)                                     \
    do {                                                                \
        *(void**)(&(dst)) = dlsym(handle, name);                        \
        if (!(dst)) {                                                   \
            std::fprintf(stderr, "Missing symbol: %s\n", name);         \
            return false;                                               \
        }                                                               \
    } while (0)

bool loadNeuron(void* lib, NeuronAPI& api) {
    LOAD_SYM(lib, api.getVersion, "Neuron_getVersion");
    LOAD_SYM(lib, api.getDeviceCount, "Neuron_getDeviceCount");
    LOAD_SYM(lib, api.getDevice, "Neuron_getDevice");
    LOAD_SYM(lib, api.deviceGetName, "NeuronDevice_getName");
    LOAD_SYM(lib, api.deviceGetDescription, "NeuronDevice_getDescription");

    LOAD_SYM(lib, api.modelCreate, "NeuronModel_create");
    LOAD_SYM(lib, api.modelFree, "NeuronModel_free");
    LOAD_SYM(lib, api.modelAddOperand, "NeuronModel_addOperand");
    LOAD_SYM(lib, api.modelSetOperandValue, "NeuronModel_setOperandValue");
    LOAD_SYM(lib, api.modelAddOperation, "NeuronModel_addOperation");
    LOAD_SYM(lib, api.modelIdentifyInputsAndOutputs, "NeuronModel_identifyInputsAndOutputs");
    LOAD_SYM(lib, api.modelFinish, "NeuronModel_finish");
    LOAD_SYM(lib, api.modelGetSupportedOpsForDevices, "NeuronModel_getSupportedOperationsForDevices");

    LOAD_SYM(lib, api.compCreateForDevices, "NeuronCompilation_createForDevices");
    LOAD_SYM(lib, api.compFree, "NeuronCompilation_free");
    LOAD_SYM(lib, api.compSetPreference, "NeuronCompilation_setPreference");
    LOAD_SYM(lib, api.compSetPriority, "NeuronCompilation_setPriority");
    LOAD_SYM(lib, api.compFinish, "NeuronCompilation_finish");
    LOAD_SYM(lib, api.compGetInputPaddedSize, "NeuronCompilation_getInputPaddedSize");
    LOAD_SYM(lib, api.compGetOutputPaddedSize, "NeuronCompilation_getOutputPaddedSize");

    LOAD_SYM(lib, api.execCreate, "NeuronExecution_create");
    *(void**)(&api.execFree) = dlsym(lib, "NeuronExecution_free");
    LOAD_SYM(lib, api.execSetBoostHint, "NeuronExecution_setBoostHint");
    LOAD_SYM(lib, api.execSetInput, "NeuronExecution_setInput");
    LOAD_SYM(lib, api.execSetOutput, "NeuronExecution_setOutput");
    LOAD_SYM(lib, api.execSetInputFromMemory, "NeuronExecution_setInputFromMemory");
    LOAD_SYM(lib, api.execSetOutputFromMemory, "NeuronExecution_setOutputFromMemory");
    LOAD_SYM(lib, api.execCompute, "NeuronExecution_compute");

    LOAD_SYM(lib, api.memCreateFromAHWB, "NeuronMemory_createFromAHardwareBuffer");
    *(void**)(&api.memFree) = dlsym(lib, "NeuronMemory_free");
    return true;
}

struct GraphBuilder {
    NeuronAPI& api;
    NeuronModel* model;
    uint32_t nextIdx = 0;
    uint32_t opCount = 0;
    std::vector<std::vector<uint16_t>> weightStorage;

    uint32_t addTensorFP16(uint32_t h, uint32_t w, uint32_t c) {
        uint32_t dims[4] = {1, h, w, c};
        NeuronOperandType t{NEURON_TENSOR_FLOAT16, 4, dims, 0.0f, 0};
        api.modelAddOperand(model, &t);
        return nextIdx++;
    }

    uint32_t addScalarInt32(int32_t val) {
        NeuronOperandType t{NEURON_INT32, 0, nullptr, 0.0f, 0};
        api.modelAddOperand(model, &t);
        uint32_t idx = nextIdx++;
        api.modelSetOperandValue(model, idx, &val, sizeof(val));
        return idx;
    }

    uint32_t addConv2D(uint32_t inIdx, uint32_t hIn, uint32_t wIn,
                       uint32_t cIn, uint32_t cOut, uint32_t k,
                       uint32_t stride, int32_t fuse,
                       uint32_t& hOut, uint32_t& wOut) {
        // Filter: [cOut, k, k, cIn] in FP16 (0x2800 = 0.03125, safe non-overflowing normal)
        uint32_t fDims[4] = {cOut, k, k, cIn};
        NeuronOperandType ft{NEURON_TENSOR_FLOAT16, 4, fDims, 0.0f, 0};
        api.modelAddOperand(model, &ft);
        uint32_t fIdx = nextIdx++;
        weightStorage.emplace_back(size_t(cOut) * k * k * cIn, 0x2800);
        api.modelSetOperandValue(model, fIdx, weightStorage.back().data(),
                                 weightStorage.back().size() * sizeof(uint16_t));

        // Bias: [cOut]
        uint32_t bDims[1] = {cOut};
        NeuronOperandType bt{NEURON_TENSOR_FLOAT16, 1, bDims, 0.0f, 0};
        api.modelAddOperand(model, &bt);
        uint32_t bIdx = nextIdx++;
        weightStorage.emplace_back(cOut, 0x0000);
        api.modelSetOperandValue(model, bIdx, weightStorage.back().data(),
                                 weightStorage.back().size() * sizeof(uint16_t));

        uint32_t padIdx = addScalarInt32(NEURON_PADDING_SAME);
        uint32_t swIdx  = addScalarInt32(stride);
        uint32_t shIdx  = addScalarInt32(stride);
        uint32_t fzIdx  = addScalarInt32(fuse);

        hOut = (hIn + stride - 1) / stride;
        wOut = (wIn + stride - 1) / stride;
        uint32_t outIdx = addTensorFP16(hOut, wOut, cOut);

        uint32_t inputs[7] = {inIdx, fIdx, bIdx, padIdx, swIdx, shIdx, fzIdx};
        api.modelAddOperation(model, NEURON_CONV_2D, 7, inputs, 1, &outIdx);
        opCount++;
        return outIdx;
    }
};

static void printStats(const char* label, std::vector<double>& ms) {
    std::sort(ms.begin(), ms.end());
    double sum = std::accumulate(ms.begin(), ms.end(), 0.0);
    double avg = sum / ms.size();
    double p95 = ms[size_t(ms.size() * 0.95)];
    std::printf("[%s] avg: %.3f ms | min: %.3f ms | p95: %.3f ms | max: %.3f ms | max FPS: %.1f\n",
                label, avg, ms.front(), p95, ms.back(), 1000.0 / avg);
}

int main(int argc, char** argv) {
    uint32_t W = (argc > 1) ? std::atoi(argv[1]) : 320;
    uint32_t H = (argc > 2) ? std::atoi(argv[2]) : 180;
    int iters  = (argc > 3) ? std::atoi(argv[3]) : 100;

    void* lib = dlopen("/vendor/lib64/mt6897/libneuron_adapter_mgvi.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }

    NeuronAPI api{};
    if (!loadNeuron(lib, api)) return 1;

    NeuronRuntimeVersion ver{};
    api.getVersion(&ver);
    std::printf("Neuron Adapter v%u.%u.%u | Target input: %ux%ux8 (FP16)\n",
                ver.major, ver.minor, ver.patch, W, H);

    uint32_t devCount = 0;
    api.getDeviceCount(&devCount);
    std::vector<NeuronDevice*> devs(devCount);
    for (uint32_t i = 0; i < devCount; ++i) {
        api.getDevice(i, &devs[i]);
        const char* name = "";
        const char* desc = "";
        api.deviceGetName(devs[i], &name);
        api.deviceGetDescription(devs[i], &desc);
        std::printf("  Device[%u]: %s (%s)\n", i, name ? name : "?", desc ? desc : "?");
    }
    if (devs.empty()) {
        std::fprintf(stderr, "No Neuron devices found!\n");
        return 1;
    }

    // Build 6-layer lightweight optical-flow CNN proxy
    NeuronModel* model = nullptr;
    api.modelCreate(&model);
    GraphBuilder gb{api, model};

    uint32_t inIdx = gb.addTensorFP16(H, W, 8); // Frame T0 RGBA + Frame T1 RGBA
    uint32_t h1, w1, h2, w2, h3, w3, h4, w4, h5, w5, hOut, wOut;

    uint32_t x = gb.addConv2D(inIdx, H, W, 8, 24, 3, 2, NEURON_FUSED_RELU, h1, w1);
    x = gb.addConv2D(x, h1, w1, 24, 48, 3, 2, NEURON_FUSED_RELU, h2, w2);
    x = gb.addConv2D(x, h2, w2, 48, 48, 3, 1, NEURON_FUSED_RELU, h3, w3);
    x = gb.addConv2D(x, h3, w3, 48, 48, 3, 1, NEURON_FUSED_RELU, h4, w4);
    x = gb.addConv2D(x, h4, w4, 48, 24, 3, 1, NEURON_FUSED_RELU, h5, w5);
    uint32_t outIdx = gb.addConv2D(x, h5, w5, 24, 4, 3, 1, NEURON_FUSED_NONE, hOut, wOut);

    api.modelIdentifyInputsAndOutputs(model, 1, &inIdx, 1, &outIdx);
    int rc = api.modelFinish(model);
    if (rc != NEURON_NO_ERROR) {
        std::fprintf(stderr, "modelFinish failed: %d\n", rc);
        return 1;
    }

    // Verify 100% of ops map to APU
    std::vector<uint8_t> supported(gb.opCount, 0);
    api.modelGetSupportedOpsForDevices(model, devs.data(), devs.size(),
                                       reinterpret_cast<bool*>(supported.data()));
    uint32_t supCount = 0;
    for (auto s : supported) supCount += (s != 0);
    std::printf("Supported ops on APU: %u / %u | Output flow: %ux%ux4 (FP16)\n",
                supCount, gb.opCount, wOut, hOut);

    // Compile graph onto APU 780
    NeuronCompilation* comp = nullptr;
    api.compCreateForDevices(model, devs.data(), devs.size(), &comp);
    api.compSetPreference(comp, NEURON_PREFER_SUSTAINED_SPEED);
    api.compSetPriority(comp, NEURON_PRIORITY_HIGH);

    auto t0 = std::chrono::steady_clock::now();
    rc = api.compFinish(comp);
    auto t1 = std::chrono::steady_clock::now();
    if (rc != NEURON_NO_ERROR) {
        std::fprintf(stderr, "compFinish failed: %d\n", rc);
        return 1;
    }
    double compileMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    size_t inBytes = size_t(H) * W * 8 * sizeof(uint16_t);
    size_t outBytes = size_t(hOut) * wOut * 4 * sizeof(uint16_t);
    size_t inPadded = 0, outPadded = 0;
    api.compGetInputPaddedSize(comp, 0, &inPadded);
    api.compGetOutputPaddedSize(comp, 0, &outPadded);
    std::printf("On-device compile: %.1f ms | In bytes: %zu (padded %zu) | Out bytes: %zu (padded %zu)\n",
                compileMs, inBytes, inPadded, outBytes, outPadded);

    // --- Test 1: Standard Host Buffers ---
    std::vector<uint16_t> inBuf(inBytes / 2, 0x3800); // 0.5 in FP16
    std::vector<uint16_t> outBuf(outBytes / 2, 0);

    NeuronExecution* exec = nullptr;
    api.execCreate(comp, &exec);
    api.execSetBoostHint(exec, 100);
    api.execSetInput(exec, 0, nullptr, inBuf.data(), inBytes);
    api.execSetOutput(exec, 0, nullptr, outBuf.data(), outBytes);

    for (int i = 0; i < 10; ++i) api.execCompute(exec); // Warmup
    std::vector<double> hostTimes;
    hostTimes.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto s = std::chrono::steady_clock::now();
        rc = api.execCompute(exec);
        auto e = std::chrono::steady_clock::now();
        if (rc != NEURON_NO_ERROR) {
            std::fprintf(stderr, "Host execCompute failed: %d\n", rc);
            return 1;
        }
        hostTimes.push_back(std::chrono::duration<double, std::milli>(e - s).count());
    }
    printStats("Host Buffer", hostTimes);
    if (api.execFree) api.execFree(exec);

    // --- Test 2: Zero-Copy AHardwareBuffer ---
    auto allocAHWB = [](size_t bytes) -> AHardwareBuffer* {
        AHardwareBuffer_Desc d{};
        d.width = static_cast<uint32_t>(bytes);
        d.height = 1;
        d.layers = 1;
        d.format = AHARDWAREBUFFER_FORMAT_BLOB;
        d.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                  AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                  AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
        AHardwareBuffer* buf = nullptr;
        AHardwareBuffer_allocate(&d, &buf);
        return buf;
    };

    AHardwareBuffer* inAHWB = allocAHWB(std::max(inBytes, inPadded));
    AHardwareBuffer* outAHWB = allocAHWB(std::max(outBytes, outPadded));
    NeuronMemory *inMem = nullptr, *outMem = nullptr;

    if (inAHWB && outAHWB &&
        api.memCreateFromAHWB(inAHWB, &inMem) == NEURON_NO_ERROR &&
        api.memCreateFromAHWB(outAHWB, &outMem) == NEURON_NO_ERROR) {

        NeuronExecution* zcExec = nullptr;
        api.execCreate(comp, &zcExec);
        api.execSetBoostHint(zcExec, 100);
        int r1 = api.execSetInputFromMemory(zcExec, 0, nullptr, inMem, 0, inBytes);
        int r2 = api.execSetOutputFromMemory(zcExec, 0, nullptr, outMem, 0, outBytes);

        if (r1 == NEURON_NO_ERROR && r2 == NEURON_NO_ERROR) {
            for (int i = 0; i < 10; ++i) api.execCompute(zcExec);
            std::vector<double> zcTimes;
            zcTimes.reserve(iters);
            for (int i = 0; i < iters; ++i) {
                auto s = std::chrono::steady_clock::now();
                rc = api.execCompute(zcExec);
                auto e = std::chrono::steady_clock::now();
                if (rc != NEURON_NO_ERROR) {
                    std::fprintf(stderr, "AHWB execCompute failed: %d\n", rc);
                    break;
                }
                zcTimes.push_back(std::chrono::duration<double, std::milli>(e - s).count());
            }
            if (!zcTimes.empty()) printStats("AHardwareBuffer Zero-Copy", zcTimes);
        } else {
            std::fprintf(stderr, "setInput/OutputFromMemory failed: in=%d out=%d\n", r1, r2);
        }
        if (api.execFree) api.execFree(zcExec);
    } else {
        std::fprintf(stderr, "AHardwareBuffer / NeuronMemory creation failed\n");
    }

    if (inMem && api.memFree) api.memFree(inMem);
    if (outMem && api.memFree) api.memFree(outMem);
    if (inAHWB) AHardwareBuffer_release(inAHWB);
    if (outAHWB) AHardwareBuffer_release(outAHWB);
    api.compFree(comp);
    api.modelFree(model);
    dlclose(lib);
    return 0;
}
