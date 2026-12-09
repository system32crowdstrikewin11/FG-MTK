#include <android/hardware_buffer.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <numeric>
#include <vector>

#include "downscale.spv.h"
#include "warp.spv.h"

// Android external memory Vulkan structs (avoids platform header macro issues)
#ifndef VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME
#define VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME "VK_ANDROID_external_memory_android_hardware_buffer"
#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID 0x00000400
#define VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID ((VkStructureType)1000129001)
#define VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID ((VkStructureType)1000129003)

struct VkAndroidHardwareBufferPropertiesANDROID {
    VkStructureType sType;
    void* pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeBits;
};

struct VkImportAndroidHardwareBufferInfoANDROID {
    VkStructureType sType;
    const void* pNext;
    struct AHardwareBuffer* buffer;
};

typedef VkResult (VKAPI_PTR *PFN_vkGetAndroidHardwareBufferPropertiesANDROID)(
    VkDevice device, const struct AHardwareBuffer* buffer,
    VkAndroidHardwareBufferPropertiesANDROID* pProperties);
#endif

// Neuron Adapter C ABI
struct NeuronModel;
struct NeuronCompilation;
struct NeuronExecution;
struct NeuronMemory;
struct NeuronDevice;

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
    int (*execSetCacheFlushHint)(NeuronExecution*, uint8_t);
    int (*execSetInputFromMemory)(NeuronExecution*, int32_t, const NeuronOperandType*, const NeuronMemory*, size_t, size_t);
    int (*execSetOutputFromMemory)(NeuronExecution*, int32_t, const NeuronOperandType*, const NeuronMemory*, size_t, size_t);
    int (*execCompute)(NeuronExecution*);

    int (*memCreateFromAHWB)(const AHardwareBuffer*, NeuronMemory**);
    void (*memFree)(NeuronMemory*);
};

#define LOAD_SYM(lib, dst, name)                                        \
    do {                                                                \
        *(void**)(&(dst)) = dlsym(lib, name);                           \
        if (!(dst)) { std::fprintf(stderr, "Missing: %s\n", name); return false; } \
    } while (0)

static bool loadNeuron(void* lib, NeuronAPI& api) {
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
    *(void**)(&api.execSetCacheFlushHint) = dlsym(lib, "NeuronExecution_setCacheFlushHint");
    LOAD_SYM(lib, api.execSetInputFromMemory, "NeuronExecution_setInputFromMemory");
    LOAD_SYM(lib, api.execSetOutputFromMemory, "NeuronExecution_setOutputFromMemory");
    LOAD_SYM(lib, api.execCompute, "NeuronExecution_compute");
    LOAD_SYM(lib, api.memCreateFromAHWB, "NeuronMemory_createFromAHardwareBuffer");
    *(void**)(&api.memFree) = dlsym(lib, "NeuronMemory_free");
    return true;
}

#define VK_CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    std::fprintf(stderr, "Vulkan error %d at line %d\n", r_, __LINE__); std::exit(1); } } while (0)

struct SharedBuffer {
    AHardwareBuffer* ahwb = nullptr;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    NeuronMemory* nmem = nullptr;
    size_t bytes = 0;
};

struct HostBuffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
};

struct PushParams {
    uint32_t a, b, c, d;
};

static uint32_t findMemType(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) return i;
    }
    return UINT32_MAX;
}

static void printStats(const char* name, std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    double avg = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    double p95 = v[size_t(v.size() * 0.95)];
    std::printf("  %-26s avg: %.3f ms | min: %.3f ms | p95: %.3f ms\n", name, avg, v.front(), p95);
}

int main(int argc, char** argv) {
    uint32_t fullW = (argc > 1) ? std::atoi(argv[1]) : 1920;
    uint32_t fullH = (argc > 2) ? std::atoi(argv[2]) : 1080;
    uint32_t lowW  = (argc > 3) ? std::atoi(argv[3]) : 640;
    uint32_t lowH  = (argc > 4) ? std::atoi(argv[4]) : 360;
    int iters      = (argc > 5) ? std::atoi(argv[5]) : 100;

    // 1. Load Neuron Adapter and pin strictly to mtk-mdla (MDLA_5_0)
    void* nlib = dlopen("/vendor/lib64/mt6897/libneuron_adapter_mgvi.so", RTLD_NOW | RTLD_LOCAL);
    if (!nlib) { std::fprintf(stderr, "Neuron dlopen failed: %s\n", dlerror()); return 1; }
    NeuronAPI napi{};
    if (!loadNeuron(nlib, napi)) return 1;

    uint32_t devCount = 0;
    napi.getDeviceCount(&devCount);
    NeuronDevice* mdlaDev = nullptr;
    for (uint32_t i = 0; i < devCount; ++i) {
        NeuronDevice* d = nullptr;
        const char* name = "";
        const char* desc = "";
        napi.getDevice(i, &d);
        napi.deviceGetName(d, &name);
        napi.deviceGetDescription(d, &desc);
        if (name && std::strcmp(name, "mtk-mdla") == 0) {
            mdlaDev = d;
            std::printf("Pinned NPU Device: %s (%s)\n", name, desc ? desc : "");
        }
    }
    if (!mdlaDev) { std::fprintf(stderr, "mtk-mdla device not found!\n"); return 1; }

    // Build 6-layer FP16 flow network pinned ONLY to mdlaDev
    NeuronModel* model = nullptr;
    napi.modelCreate(&model);
    uint32_t nextIdx = 0, opCount = 0;
    std::vector<std::vector<uint16_t>> weights;

    auto addTensor = [&](uint32_t h, uint32_t w, uint32_t c) {
        uint32_t dims[4] = {1, h, w, c};
        NeuronOperandType t{NEURON_TENSOR_FLOAT16, 4, dims, 0.0f, 0};
        napi.modelAddOperand(model, &t);
        return nextIdx++;
    };
    auto addScalar = [&](int32_t v) {
        NeuronOperandType t{NEURON_INT32, 0, nullptr, 0.0f, 0};
        napi.modelAddOperand(model, &t);
        uint32_t idx = nextIdx++;
        napi.modelSetOperandValue(model, idx, &v, sizeof(v));
        return idx;
    };
    auto addConv = [&](uint32_t inIdx, uint32_t hIn, uint32_t wIn, uint32_t cIn, uint32_t cOut,
                       uint32_t stride, int32_t fuse, uint32_t& hOut, uint32_t& wOut) {
        uint32_t fd[4] = {cOut, 3, 3, cIn};
        NeuronOperandType ft{NEURON_TENSOR_FLOAT16, 4, fd, 0.0f, 0};
        napi.modelAddOperand(model, &ft);
        uint32_t fi = nextIdx++;
        weights.emplace_back(size_t(cOut) * 9 * cIn, 0x2800);
        napi.modelSetOperandValue(model, fi, weights.back().data(), weights.back().size() * 2);

        uint32_t bd[1] = {cOut};
        NeuronOperandType bt{NEURON_TENSOR_FLOAT16, 1, bd, 0.0f, 0};
        napi.modelAddOperand(model, &bt);
        uint32_t bi = nextIdx++;
        weights.emplace_back(cOut, 0x0000);
        napi.modelSetOperandValue(model, bi, weights.back().data(), weights.back().size() * 2);

        uint32_t p = addScalar(NEURON_PADDING_SAME), sw = addScalar(stride), sh = addScalar(stride), fz = addScalar(fuse);
        hOut = (hIn + stride - 1) / stride;
        wOut = (wIn + stride - 1) / stride;
        uint32_t outIdx = addTensor(hOut, wOut, cOut);
        uint32_t ins[7] = {inIdx, fi, bi, p, sw, sh, fz};
        napi.modelAddOperation(model, NEURON_CONV_2D, 7, ins, 1, &outIdx);
        opCount++;
        return outIdx;
    };

    uint32_t inIdx = addTensor(lowH, lowW, 8);
    uint32_t h1, w1, h2, w2, h3, w3, h4, w4, h5, w5, flowH, flowW;
    uint32_t x = addConv(inIdx, lowH, lowW, 8, 24, 2, NEURON_FUSED_RELU, h1, w1);
    x = addConv(x, h1, w1, 24, 48, 2, NEURON_FUSED_RELU, h2, w2);
    x = addConv(x, h2, w2, 48, 48, 1, NEURON_FUSED_RELU, h3, w3);
    x = addConv(x, h3, w3, 48, 48, 1, NEURON_FUSED_RELU, h4, w4);
    x = addConv(x, h4, w4, 48, 24, 1, NEURON_FUSED_RELU, h5, w5);
    uint32_t outIdx = addConv(x, h5, w5, 24, 4, 1, NEURON_FUSED_NONE, flowH, flowW);

    napi.modelIdentifyInputsAndOutputs(model, 1, &inIdx, 1, &outIdx);
    if (napi.modelFinish(model) != NEURON_NO_ERROR) { std::fprintf(stderr, "modelFinish failed\n"); return 1; }

    std::vector<uint8_t> sup(opCount, 0);
    napi.modelGetSupportedOpsForDevices(model, &mdlaDev, 1, reinterpret_cast<bool*>(sup.data()));
    uint32_t supCnt = 0;
    for (auto b : sup) supCnt += (b != 0);
    std::printf("MDLA-only supported ops: %u / %u (zero GPU fallback)\n", supCnt, opCount);

    NeuronCompilation* comp = nullptr;
    napi.compCreateForDevices(model, &mdlaDev, 1, &comp);
    napi.compSetPreference(comp, NEURON_PREFER_SUSTAINED_SPEED);
    napi.compSetPriority(comp, NEURON_PRIORITY_HIGH);
    if (napi.compFinish(comp) != NEURON_NO_ERROR) { std::fprintf(stderr, "compFinish failed\n"); return 1; }

    size_t lowBytes = size_t(lowH) * lowW * 8 * sizeof(uint16_t);
    size_t flowBytes = size_t(flowH) * flowW * 4 * sizeof(uint16_t);
    size_t lowPad = 0, flowPad = 0;
    napi.compGetInputPaddedSize(comp, 0, &lowPad);
    napi.compGetOutputPaddedSize(comp, 0, &flowPad);

    // 2. Initialize Headless Vulkan 1.1+ via dlopen
    void* vkLib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!vkLib) { std::fprintf(stderr, "libvulkan.so dlopen failed\n"); return 1; }
    auto vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(vkLib, "vkGetInstanceProcAddr"));
    auto vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));

    const char* instExts[] = {
        "VK_KHR_get_physical_device_properties2",
        "VK_KHR_external_memory_capabilities"
    };
    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "FGMTK", 1, "FGMTK", 1, VK_API_VERSION_1_1};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &appInfo, 0, nullptr, 2, instExts};
    VkInstance instance = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    #define VK_INST(fn) auto fn = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr(instance, #fn))
    VK_INST(vkEnumeratePhysicalDevices);
    VK_INST(vkGetPhysicalDeviceProperties);
    VK_INST(vkGetPhysicalDeviceQueueFamilyProperties);
    VK_INST(vkGetPhysicalDeviceMemoryProperties);
    VK_INST(vkCreateDevice);
    VK_INST(vkGetDeviceProcAddr);
    VK_INST(vkDestroyInstance);

    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(instance, &gpuCount, nullptr);
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    vkEnumeratePhysicalDevices(instance, &gpuCount, gpus.data());
    VkPhysicalDevice phys = gpus[0];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    std::printf("Vulkan GPU: %s | Pipeline: %ux%u -> %ux%u (MDLA) -> %ux%u\n",
                props.deviceName, fullW, fullH, lowW, lowH, fullW, fullH);

    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, qfs.data());
    uint32_t compQF = 0;
    for (uint32_t i = 0; i < qfCount; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { compQF = i; break; }
    }

    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, compQF, 1, &qPrio};
    const char* devExts[] = {
        "VK_KHR_external_memory",
        "VK_KHR_dedicated_allocation",
        "VK_KHR_get_memory_requirements2",
        VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME
    };
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 4, devExts, nullptr};
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));

    #define VK_DEV(fn) auto fn = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr(dev, #fn))
    VK_DEV(vkGetDeviceQueue);
    VK_DEV(vkCreateBuffer);
    VK_DEV(vkGetBufferMemoryRequirements);
    VK_DEV(vkAllocateMemory);
    VK_DEV(vkBindBufferMemory);
    VK_DEV(vkMapMemory);
    VK_DEV(vkCreateShaderModule);
    VK_DEV(vkCreateDescriptorSetLayout);
    VK_DEV(vkCreatePipelineLayout);
    VK_DEV(vkCreateComputePipelines);
    VK_DEV(vkCreateDescriptorPool);
    VK_DEV(vkAllocateDescriptorSets);
    VK_DEV(vkUpdateDescriptorSets);
    VK_DEV(vkCreateCommandPool);
    VK_DEV(vkAllocateCommandBuffers);
    VK_DEV(vkBeginCommandBuffer);
    VK_DEV(vkEndCommandBuffer);
    VK_DEV(vkCmdBindPipeline);
    VK_DEV(vkCmdBindDescriptorSets);
    VK_DEV(vkCmdPushConstants);
    VK_DEV(vkCmdDispatch);
    VK_DEV(vkQueueSubmit);
    VK_DEV(vkQueueWaitIdle);
    VK_DEV(vkDestroyBuffer);
    VK_DEV(vkFreeMemory);
    VK_DEV(vkDestroyShaderModule);
    VK_DEV(vkDestroyPipeline);
    VK_DEV(vkDestroyPipelineLayout);
    VK_DEV(vkDestroyDescriptorSetLayout);
    VK_DEV(vkDestroyDescriptorPool);
    VK_DEV(vkDestroyCommandPool);
    VK_DEV(vkDestroyDevice);
    VK_DEV(vkGetAndroidHardwareBufferPropertiesANDROID);

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, compQF, 0, &queue);

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(phys, &memProps);

    // Allocate GPU-only shared AHardwareBuffers (NO CPU_READ/WRITE_OFTEN -> zero cache flush)
    auto createShared = [&](size_t tensorBytes, size_t allocBytes) -> SharedBuffer {
        SharedBuffer sb{};
        sb.bytes = tensorBytes;
        AHardwareBuffer_Desc d{};
        d.width = static_cast<uint32_t>(allocBytes);
        d.height = 1;
        d.layers = 1;
        d.format = AHARDWAREBUFFER_FORMAT_BLOB;
        d.usage = AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
        if (AHardwareBuffer_allocate(&d, &sb.ahwb) != 0 || !sb.ahwb) {
            std::fprintf(stderr, "AHardwareBuffer_allocate failed\n"); std::exit(1);
        }

        VkAndroidHardwareBufferPropertiesANDROID ahbProps{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID, nullptr, 0, 0};
        VK_CHECK(vkGetAndroidHardwareBufferPropertiesANDROID(dev, sb.ahwb, &ahbProps));

        VkExternalMemoryBufferCreateInfo extInfo{
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID
        };
        VkBufferCreateInfo bci{
            VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &extInfo, 0, allocBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr
        };
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &sb.buf));

        VkImportAndroidHardwareBufferInfoANDROID imp{
            VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID, nullptr, sb.ahwb
        };
        VkMemoryDedicatedAllocateInfo ded{
            VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &imp, VK_NULL_HANDLE, sb.buf
        };
        uint32_t mt = findMemType(memProps, ahbProps.memoryTypeBits, 0);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded, ahbProps.allocationSize, mt};
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &sb.mem));
        VK_CHECK(vkBindBufferMemory(dev, sb.buf, sb.mem, 0));

        if (napi.memCreateFromAHWB(sb.ahwb, &sb.nmem) != NEURON_NO_ERROR) {
            std::fprintf(stderr, "NeuronMemory_createFromAHardwareBuffer failed\n"); std::exit(1);
        }
        return sb;
    };

    auto createHostBuf = [&](size_t bytes, bool fillPattern) -> HostBuffer {
        HostBuffer hb{};
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &hb.buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, hb.buf, &mr);
        uint32_t mt = findMemType(memProps, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &hb.mem));
        VK_CHECK(vkBindBufferMemory(dev, hb.buf, hb.mem, 0));
        VK_CHECK(vkMapMemory(dev, hb.mem, 0, bytes, 0, &hb.mapped));
        if (fillPattern) {
            uint32_t* p = static_cast<uint32_t*>(hb.mapped);
            for (size_t i = 0; i < bytes / 4; ++i) p[i] = 0xFF806040u ^ uint32_t(i & 0xFF);
        }
        return hb;
    };

    size_t fullBytes = size_t(fullW) * fullH * 4;
    HostBuffer f0Buf = createHostBuf(fullBytes, true);
    HostBuffer f1Buf = createHostBuf(fullBytes, true);
    HostBuffer outBuf = createHostBuf(fullBytes, false);

    SharedBuffer sharedLow = createShared(lowBytes, std::max(lowBytes, lowPad));
    SharedBuffer sharedFlow = createShared(flowBytes, std::max(flowBytes, flowPad));

    // Bind Neuron execution to the shared AHardwareBuffers
    NeuronExecution* exec = nullptr;
    napi.execCreate(comp, &exec);
    napi.execSetBoostHint(exec, 100);
    if (napi.execSetCacheFlushHint) napi.execSetCacheFlushHint(exec, 0);
    if (napi.execSetInputFromMemory(exec, 0, nullptr, sharedLow.nmem, 0, lowBytes) != NEURON_NO_ERROR ||
        napi.execSetOutputFromMemory(exec, 0, nullptr, sharedFlow.nmem, 0, flowBytes) != NEURON_NO_ERROR) {
        std::fprintf(stderr, "Neuron setInput/OutputFromMemory failed\n"); return 1;
    }

    // Build Compute Pipelines (Downscale + Warp)
    auto makePipe = [&](const uint32_t* code, size_t codeBytes, uint32_t numBindings,
                        VkShaderModule& sm, VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, codeBytes, code};
        VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));

        std::vector<VkDescriptorSetLayoutBinding> b(numBindings);
        for (uint32_t i = 0; i < numBindings; ++i) {
            b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, numBindings, b.data()};
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, stage, pl, VK_NULL_HANDLE, -1};
        VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
    };

    VkShaderModule dsSM, wpSM;
    VkDescriptorSetLayout dsDSL, wpDSL;
    VkPipelineLayout dsPL, wpPL;
    VkPipeline dsPipe, wpPipe;
    makePipe(downscale_spv, sizeof(downscale_spv), 3, dsSM, dsDSL, dsPL, dsPipe);
    makePipe(warp_spv, sizeof(warp_spv), 4, wpSM, wpDSL, wpPL, wpPipe);

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 1, &dps};
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

    VkDescriptorSetLayout layouts[2] = {dsDSL, wpDSL};
    VkDescriptorSet dsets[2] = {};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 2, layouts};
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, dsets));

    VkDescriptorBufferInfo dsInfos[3] = {
        {f0Buf.buf, 0, fullBytes}, {f1Buf.buf, 0, fullBytes}, {sharedLow.buf, 0, lowBytes}
    };
    VkDescriptorBufferInfo wpInfos[4] = {
        {f0Buf.buf, 0, fullBytes}, {f1Buf.buf, 0, fullBytes}, {sharedFlow.buf, 0, flowBytes}, {outBuf.buf, 0, fullBytes}
    };
    VkWriteDescriptorSet writes[7] = {};
    for (int i = 0; i < 3; ++i) {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[0], uint32_t(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dsInfos[i], nullptr};
    }
    for (int i = 0; i < 4; ++i) {
        writes[3 + i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[1], uint32_t(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &wpInfos[i], nullptr};
    }
    vkUpdateDescriptorSets(dev, 7, writes, 0, nullptr);

    VkCommandPoolCreateInfo cpPoolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, compQF};
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpPoolInfo, nullptr, &cmdPool));

    VkCommandBuffer cmds[2] = {};
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmdPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2};
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cmds));

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
    PushParams dsPC{fullW, fullH, lowW, lowH};
    VK_CHECK(vkBeginCommandBuffer(cmds[0], &cbbi));
    vkCmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, dsPipe);
    vkCmdBindDescriptorSets(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, dsPL, 0, 1, &dsets[0], 0, nullptr);
    vkCmdPushConstants(cmds[0], dsPL, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dsPC), &dsPC);
    vkCmdDispatch(cmds[0], (lowW + 15) / 16, (lowH + 15) / 16, 1);
    VK_CHECK(vkEndCommandBuffer(cmds[0]));

    PushParams wpPC{fullW, fullH, flowW, flowH};
    VK_CHECK(vkBeginCommandBuffer(cmds[1], &cbbi));
    vkCmdBindPipeline(cmds[1], VK_PIPELINE_BIND_POINT_COMPUTE, wpPipe);
    vkCmdBindDescriptorSets(cmds[1], VK_PIPELINE_BIND_POINT_COMPUTE, wpPL, 0, 1, &dsets[1], 0, nullptr);
    vkCmdPushConstants(cmds[1], wpPL, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(wpPC), &wpPC);
    vkCmdDispatch(cmds[1], (fullW + 15) / 16, (fullH + 15) / 16, 1);
    VK_CHECK(vkEndCommandBuffer(cmds[1]));

    VkSubmitInfo sub0{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[0], 0, nullptr};
    VkSubmitInfo sub1{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[1], 0, nullptr};

    // Warmup
    for (int i = 0; i < 15; ++i) {
        vkQueueSubmit(queue, 1, &sub0, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        napi.execCompute(exec);
        vkQueueSubmit(queue, 1, &sub1, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
    }

    std::vector<double> tDs, tNpu, tWp, tTot;
    tDs.reserve(iters); tNpu.reserve(iters); tWp.reserve(iters); tTot.reserve(iters);

    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        vkQueueSubmit(queue, 1, &sub0, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        auto t1 = std::chrono::steady_clock::now();

        int rc = napi.execCompute(exec);
        auto t2 = std::chrono::steady_clock::now();
        if (rc != NEURON_NO_ERROR) { std::fprintf(stderr, "execCompute error: %d\n", rc); break; }

        vkQueueSubmit(queue, 1, &sub1, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        auto t3 = std::chrono::steady_clock::now();

        tDs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        tNpu.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        tWp.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
        tTot.push_back(std::chrono::duration<double, std::milli>(t3 - t0).count());
    }

    std::printf("\n=== End-to-End 1080p Zero-Copy Frame-Gen Breakdown (%d iters) ===\n", iters);
    printStats("1. Vulkan Downscale+FP16", tDs);
    printStats("2. MDLA 5.0 Optical Flow", tNpu);
    printStats("3. Vulkan Warp+Blend", tWp);
    printStats("TOTAL PIPELINE LATENCY", tTot);

    // Cleanup
    if (napi.execFree) napi.execFree(exec);
    if (napi.memFree) { napi.memFree(sharedLow.nmem); napi.memFree(sharedFlow.nmem); }
    vkDestroyBuffer(dev, sharedLow.buf, nullptr); vkFreeMemory(dev, sharedLow.mem, nullptr);
    vkDestroyBuffer(dev, sharedFlow.buf, nullptr); vkFreeMemory(dev, sharedFlow.mem, nullptr);
    AHardwareBuffer_release(sharedLow.ahwb);
    AHardwareBuffer_release(sharedFlow.ahwb);
    for (auto* b : {&f0Buf, &f1Buf, &outBuf}) { vkDestroyBuffer(dev, b->buf, nullptr); vkFreeMemory(dev, b->mem, nullptr); }
    vkDestroyCommandPool(dev, cmdPool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipeline(dev, dsPipe, nullptr); vkDestroyPipelineLayout(dev, dsPL, nullptr); vkDestroyDescriptorSetLayout(dev, dsDSL, nullptr); vkDestroyShaderModule(dev, dsSM, nullptr);
    vkDestroyPipeline(dev, wpPipe, nullptr); vkDestroyPipelineLayout(dev, wpPL, nullptr); vkDestroyDescriptorSetLayout(dev, wpDSL, nullptr); vkDestroyShaderModule(dev, wpSM, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    napi.compFree(comp);
    napi.modelFree(model);
    dlclose(vkLib);
    dlclose(nlib);
    return 0;
}
