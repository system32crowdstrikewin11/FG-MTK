#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <vector>

struct NeuronModel;
struct NeuronCompilation;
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
    NEURON_BOOL = 6,
    NEURON_TENSOR_FLOAT16 = 8,
    NEURON_ADD = 0,
    NEURON_CONCATENATION = 2,
    NEURON_CONV_2D = 3,
    NEURON_RESIZE_BILINEAR = 23,
    NEURON_PRELU = 71,
    NEURON_TRANSPOSE_CONV_2D = 90,
    NEURON_PREFER_SUSTAINED_SPEED = 2,
};

struct Api {
    int (*getDeviceCount)(uint32_t*);
    int (*getDevice)(uint32_t, NeuronDevice**);
    int (*deviceGetName)(const NeuronDevice*, const char**);
    int (*modelCreate)(NeuronModel**);
    void (*modelFree)(NeuronModel*);
    int (*modelAddOperand)(NeuronModel*, const NeuronOperandType*);
    int (*modelSetOperandValue)(NeuronModel*, int32_t, const void*, size_t);
    int (*modelAddOperation)(NeuronModel*, int32_t, uint32_t, const uint32_t*, uint32_t, const uint32_t*);
    int (*modelIdentifyInputsAndOutputs)(NeuronModel*, uint32_t, const uint32_t*, uint32_t, const uint32_t*);
    int (*modelFinish)(NeuronModel*);
    int (*compCreateForDevices)(const NeuronModel*, const NeuronDevice* const*, uint32_t, NeuronCompilation**);
    void (*compFree)(NeuronCompilation*);
    int (*compSetPreference)(NeuronCompilation*, int32_t);
    int (*compFinish)(NeuronCompilation*);
};

static Api api{};
static NeuronDevice* mdla = nullptr;

template <typename Fn>
static void runProbe(const char* name, Fn build) {
    NeuronModel* m = nullptr;
    api.modelCreate(&m);
    bool built = build(m);
    int rcM = built ? api.modelFinish(m) : -99;
    if (rcM != NEURON_NO_ERROR) {
        std::printf("  %-32s -> MODEL FAIL (rc=%d)\n", name, rcM);
        api.modelFree(m);
        return;
    }
    NeuronCompilation* c = nullptr;
    api.compCreateForDevices(m, &mdla, 1, &c);
    api.compSetPreference(c, NEURON_PREFER_SUSTAINED_SPEED);
    auto t0 = std::chrono::steady_clock::now();
    int rcC = api.compFinish(c);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (rcC == NEURON_NO_ERROR) {
        std::printf("  %-32s -> OK (compile %.1f ms)\n", name, ms);
    } else {
        std::printf("  %-32s -> COMPILE FAIL (rc=%d)\n", name, rcC);
    }
    api.compFree(c);
    api.modelFree(m);
}

int main() {
    void* lib = dlopen("/vendor/lib64/mt6897/libneuron_adapter_mgvi.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::fprintf(stderr, "dlopen failed\n"); return 1; }
    #define S(dst, nm) *(void**)(&(dst)) = dlsym(lib, nm)
    S(api.getDeviceCount, "Neuron_getDeviceCount");
    S(api.getDevice, "Neuron_getDevice");
    S(api.deviceGetName, "NeuronDevice_getName");
    S(api.modelCreate, "NeuronModel_create");
    S(api.modelFree, "NeuronModel_free");
    S(api.modelAddOperand, "NeuronModel_addOperand");
    S(api.modelSetOperandValue, "NeuronModel_setOperandValue");
    S(api.modelAddOperation, "NeuronModel_addOperation");
    S(api.modelIdentifyInputsAndOutputs, "NeuronModel_identifyInputsAndOutputs");
    S(api.modelFinish, "NeuronModel_finish");
    S(api.compCreateForDevices, "NeuronCompilation_createForDevices");
    S(api.compFree, "NeuronCompilation_free");
    S(api.compSetPreference, "NeuronCompilation_setPreference");
    S(api.compFinish, "NeuronCompilation_finish");
    #undef S

    uint32_t cnt = 0; api.getDeviceCount(&cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        NeuronDevice* d = nullptr; const char* nm = "";
        api.getDevice(i, &d); api.deviceGetName(d, &nm);
        if (nm && std::strcmp(nm, "mtk-mdla") == 0) mdla = d;
    }
    if (!mdla) { std::fprintf(stderr, "mtk-mdla not found\n"); return 1; }
    std::printf("=== MDLA 5.0 Native Op Support Probe (FP16 NHWC) ===\n");

    auto addT = [](NeuronModel* m, uint32_t& id, std::vector<uint32_t> dims) {
        NeuronOperandType t{NEURON_TENSOR_FLOAT16, uint32_t(dims.size()), dims.data(), 0.0f, 0};
        api.modelAddOperand(m, &t); return id++;
    };
    auto addI = [](NeuronModel* m, uint32_t& id, int32_t v) {
        NeuronOperandType t{NEURON_INT32, 0, nullptr, 0.0f, 0};
        api.modelAddOperand(m, &t); uint32_t k = id++;
        api.modelSetOperandValue(m, k, &v, sizeof(v)); return k;
    };
    auto addB = [](NeuronModel* m, uint32_t& id, uint8_t v) {
        NeuronOperandType t{NEURON_BOOL, 0, nullptr, 0.0f, 0};
        api.modelAddOperand(m, &t); uint32_t k = id++;
        api.modelSetOperandValue(m, k, &v, sizeof(v)); return k;
    };

    runProbe("ADD (residual skip)", [&](NeuronModel* m) {
        uint32_t id = 0;
        uint32_t a = addT(m, id, {1, 64, 64, 32}), b = addT(m, id, {1, 64, 64, 32});
        uint32_t f = addI(m, id, 0), o = addT(m, id, {1, 64, 64, 32});
        uint32_t ins[3] = {a, b, f};
        api.modelAddOperation(m, NEURON_ADD, 3, ins, 1, &o);
        uint32_t mins[2] = {a, b};
        api.modelIdentifyInputsAndOutputs(m, 2, mins, 1, &o);
        return true;
    });

    runProbe("CONCATENATION (axis=3)", [&](NeuronModel* m) {
        uint32_t id = 0;
        uint32_t a = addT(m, id, {1, 64, 64, 16}), b = addT(m, id, {1, 64, 64, 16});
        uint32_t ax = addI(m, id, 3), o = addT(m, id, {1, 64, 64, 32});
        uint32_t ins[3] = {a, b, ax};
        api.modelAddOperation(m, NEURON_CONCATENATION, 3, ins, 1, &o);
        uint32_t mins[2] = {a, b};
        api.modelIdentifyInputsAndOutputs(m, 2, mins, 1, &o);
        return true;
    });

    runProbe("PRELU (alpha=[1,1,1,32])", [&](NeuronModel* m) {
        uint32_t id = 0;
        uint32_t a = addT(m, id, {1, 64, 64, 32}), al = addT(m, id, {1, 1, 1, 32});
        std::vector<uint16_t> vals(32, 0x3266); // ~0.2 in FP16
        api.modelSetOperandValue(m, al, vals.data(), vals.size() * 2);
        uint32_t o = addT(m, id, {1, 64, 64, 32});
        uint32_t ins[2] = {a, al};
        api.modelAddOperation(m, NEURON_PRELU, 2, ins, 1, &o);
        api.modelIdentifyInputsAndOutputs(m, 1, &a, 1, &o);
        return true;
    });

    runProbe("PRELU (alpha=[32])", [&](NeuronModel* m) {
        uint32_t id = 0;
        uint32_t a = addT(m, id, {1, 64, 64, 32}), al = addT(m, id, {32});
        std::vector<uint16_t> vals(32, 0x3266);
        api.modelSetOperandValue(m, al, vals.data(), vals.size() * 2);
        uint32_t o = addT(m, id, {1, 64, 64, 32});
        uint32_t ins[2] = {a, al};
        api.modelAddOperation(m, NEURON_PRELU, 2, ins, 1, &o);
        api.modelIdentifyInputsAndOutputs(m, 1, &a, 1, &o);
        return true;
    });

    runProbe("RESIZE_BILINEAR (2x)", [&](NeuronModel* m) {
        uint32_t id = 0;
        uint32_t a = addT(m, id, {1, 64, 64, 32});
        uint32_t w = addI(m, id, 128), h = addI(m, id, 128);
        uint32_t o = addT(m, id, {1, 128, 128, 32});
        uint32_t ins[3] = {a, w, h};
        api.modelAddOperation(m, NEURON_RESIZE_BILINEAR, 3, ins, 1, &o);
        api.modelIdentifyInputsAndOutputs(m, 1, &a, 1, &o);
        return true;
    });

    runProbe("TRANSPOSE_CONV_2D (4x4 s=2)", [&](NeuronModel* m) {
        uint32_t id = 0;
        uint32_t a = addT(m, id, {1, 32, 32, 32});
        uint32_t flt = addT(m, id, {8, 4, 4, 32});
        std::vector<uint16_t> fw(8 * 4 * 4 * 32, 0x2c00);
        api.modelSetOperandValue(m, flt, fw.data(), fw.size() * 2);
        uint32_t bias = addT(m, id, {8});
        std::vector<uint16_t> bw(8, 0);
        api.modelSetOperandValue(m, bias, bw.data(), bw.size() * 2);
        uint32_t pl = addI(m, id, 1), pr = addI(m, id, 1), pt = addI(m, id, 1), pb = addI(m, id, 1);
        uint32_t sw = addI(m, id, 2), sh = addI(m, id, 2), fz = addI(m, id, 0), nchw = addB(m, id, 0);
        uint32_t o = addT(m, id, {1, 64, 64, 8});
        uint32_t ins[11] = {a, flt, bias, pl, pr, pt, pb, sw, sh, fz, nchw};
        api.modelAddOperation(m, NEURON_TRANSPOSE_CONV_2D, 11, ins, 1, &o);
        api.modelIdentifyInputsAndOutputs(m, 1, &a, 1, &o);
        return true;
    });

    return 0;
}
