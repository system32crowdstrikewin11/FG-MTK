#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <vector>

struct NeuronModel;
struct NeuronCompilation;
struct NeuronDevice;
struct NeuronOperandType { int32_t type; uint32_t dimensionCount; const uint32_t* dimensions; float scale; int32_t zeroPoint; };

enum {
    NEURON_NO_ERROR = 0,
    NEURON_INT32 = 1,
    NEURON_BOOL = 6,
    NEURON_TENSOR_FLOAT16 = 8,
    NEURON_DEPTH_TO_SPACE = 5,
    NEURON_PREFER_SUSTAINED_SPEED = 2,
};

int main() {
    void* lib = dlopen("/vendor/lib64/mt6897/libneuron_adapter_mgvi.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return 1;
    auto getCnt = (int(*)(uint32_t*))dlsym(lib, "Neuron_getDeviceCount");
    auto getDev = (int(*)(uint32_t, NeuronDevice**))dlsym(lib, "Neuron_getDevice");
    auto getNm  = (int(*)(const NeuronDevice*, const char**))dlsym(lib, "NeuronDevice_getName");
    auto mCre   = (int(*)(NeuronModel**))dlsym(lib, "NeuronModel_create");
    auto mFree  = (void(*)(NeuronModel*))dlsym(lib, "NeuronModel_free");
    auto mOpnd  = (int(*)(NeuronModel*, const NeuronOperandType*))dlsym(lib, "NeuronModel_addOperand");
    auto mVal   = (int(*)(NeuronModel*, int32_t, const void*, size_t))dlsym(lib, "NeuronModel_setOperandValue");
    auto mOp    = (int(*)(NeuronModel*, int32_t, uint32_t, const uint32_t*, uint32_t, const uint32_t*))dlsym(lib, "NeuronModel_addOperation");
    auto mIO    = (int(*)(NeuronModel*, uint32_t, const uint32_t*, uint32_t, const uint32_t*))dlsym(lib, "NeuronModel_identifyInputsAndOutputs");
    auto mFin   = (int(*)(NeuronModel*))dlsym(lib, "NeuronModel_finish");
    auto cCre   = (int(*)(const NeuronModel*, const NeuronDevice* const*, uint32_t, NeuronCompilation**))dlsym(lib, "NeuronCompilation_createForDevices");
    auto cFree  = (void(*)(NeuronCompilation*))dlsym(lib, "NeuronCompilation_free");
    auto cPref  = (int(*)(NeuronCompilation*, int32_t))dlsym(lib, "NeuronCompilation_setPreference");
    auto cFin   = (int(*)(NeuronCompilation*))dlsym(lib, "NeuronCompilation_finish");

    NeuronDevice* mdla = nullptr;
    uint32_t cnt = 0; getCnt(&cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        NeuronDevice* d = nullptr; const char* nm = "";
        getDev(i, &d); getNm(d, &nm);
        if (nm && std::strcmp(nm, "mtk-mdla") == 0) mdla = d;
    }

    auto testD2S = [&](const char* label, uint32_t blk, bool withLayout) {
        NeuronModel* m = nullptr; mCre(&m);
        uint32_t dIn[4] = {1, 32, 32, 24 * blk * blk};
        uint32_t dOut[4] = {1, 32 * blk, 32 * blk, 24};
        NeuronOperandType tIn{NEURON_TENSOR_FLOAT16, 4, dIn, 0, 0};
        NeuronOperandType tOut{NEURON_TENSOR_FLOAT16, 4, dOut, 0, 0};
        NeuronOperandType tI{NEURON_INT32, 0, nullptr, 0, 0};
        NeuronOperandType tB{NEURON_BOOL, 0, nullptr, 0, 0};
        mOpnd(m, &tIn);  // 0
        mOpnd(m, &tI); int32_t b = int32_t(blk); mVal(m, 1, &b, 4); // 1
        uint32_t outIdx = 2;
        if (withLayout) {
            mOpnd(m, &tB); uint8_t nchw = 0; mVal(m, 2, &nchw, 1); // 2
            mOpnd(m, &tOut); outIdx = 3;
            uint32_t ins[3] = {0, 1, 2};
            mOp(m, NEURON_DEPTH_TO_SPACE, 3, ins, 1, &outIdx);
        } else {
            mOpnd(m, &tOut); outIdx = 2;
            uint32_t ins[2] = {0, 1};
            mOp(m, NEURON_DEPTH_TO_SPACE, 2, ins, 1, &outIdx);
        }
        uint32_t inIdx = 0;
        mIO(m, 1, &inIdx, 1, &outIdx);
        int rm = mFin(m);
        NeuronCompilation* c = nullptr;
        int rc = (rm == 0) ? (cCre(m, &mdla, 1, &c), cPref(c, NEURON_PREFER_SUSTAINED_SPEED), cFin(c)) : rm;
        std::printf("  %-32s -> %s (rc=%d)\n", label, rc == 0 ? "OK" : "FAIL", rc);
        if (c) cFree(c);
        mFree(m);
    };

    testD2S("DEPTH_TO_SPACE (blk=2, 2-in)", 2, false);
    testD2S("DEPTH_TO_SPACE (blk=2, 3-in)", 2, true);
    testD2S("DEPTH_TO_SPACE (blk=4, 2-in)", 4, false);
    return 0;
}
