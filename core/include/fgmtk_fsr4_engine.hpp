#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <type_traits>
#include <vector>

#if __has_include(<android/hardware_buffer.h>)
#include <android/hardware_buffer.h>
#else
struct AHardwareBuffer;
#endif

namespace fgmtk_fsr4 {

struct NModel;
struct NCompilation;
struct NExecution;
struct NMemory;
struct NDevice;
struct NOperandType {
    int32_t type;
    uint32_t dimensionCount;
    const uint32_t* dimensions;
    float scale;
    int32_t zeroPoint;
};

enum : int32_t {
    kNoError = 0,
    kInt32 = 1,
    kTensorInt32 = 4,
    kTensorQuant8Asymm = 5,
    kTensorQuant8AsymmSigned = 14,
    kOpAdd = 0,
    kOpConcat = 2,
    kOpConv2d = 3,
    kOpDepthToSpace = 5,
    kOpRelu = 19,
    kOpPad = 32,
    kOpStridedSlice = 35,
    kOpQuantize = 72,
    kFusedNone = 0,
    kFusedRelu = 1,
    kPreferSustainedSpeed = 2,
    kPriorityHigh = 110,
};

#pragma pack(push, 1)
struct WpkHdr {
    uint64_t magic;
    uint32_t version, inH, inW, inC, outH, outW, outC, numTensors, numOps;
    uint32_t inId;
    float inScale, outScale;
    uint32_t outId, payloadSize;
};
struct WpkTensor {
    uint32_t id, kind, dims[4], rank;
    float scale;
    int32_t offset;
    uint32_t dataOffset, dataSize;
};
struct WpkOp {
    uint32_t opType, inIds[3], numIns, outId, p0, p1, p2, p3;
};
#pragma pack(pop)

constexpr uint32_t kMaxSlots = 4;
constexpr uint32_t kScratchOutOffset = 16687104u; // Exact K1 (0009.spv) zero-copy offset
constexpr uint32_t kScratchSlotBytes = 25030656u; // 16687104 + 8343552 (page-aligned)

class FgMtkFsr4Engine {
public:
    ~FgMtkFsr4Engine() { shutdown(); }

    bool init(const uint8_t* wpackData, size_t wpackSize,
              const std::string& cacheDir = "/data/local/tmp/fgmtk_cache") {
        shutdown();
        if (!wpackData || wpackSize < 64 + 1056) return false;
        if (!loadNeuronApi()) return false;

        NDevice* mdla = nullptr;
        uint32_t cnt = 0;
        api_.getCnt(&cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            NDevice* d = nullptr;
            const char* nm = "";
            api_.getDev(i, &d);
            api_.getNm(d, &nm);
            if (nm && std::strcmp(nm, "mtk-mdla") == 0) { mdla = d; break; }
        }
        if (!mdla) return false;

        WpkHdr hdr{};
        std::memcpy(&hdr, wpackData, sizeof(hdr));
        size_t off = 64 + 1056;
        if (off + hdr.numTensors * sizeof(WpkTensor) + hdr.numOps * sizeof(WpkOp) > wpackSize) return false;

        std::vector<WpkTensor> ts(hdr.numTensors);
        std::memcpy(ts.data(), wpackData + off, ts.size() * sizeof(WpkTensor));
        off += ts.size() * sizeof(WpkTensor);
        std::vector<WpkOp> ops(hdr.numOps);
        std::memcpy(ops.data(), wpackData + off, ops.size() * sizeof(WpkOp));
        off += ops.size() * sizeof(WpkOp);
        const uint8_t* payload = wpackData + off;

        inH_ = hdr.inH; inW_ = hdr.inW; inC_ = hdr.inC;
        outH_ = hdr.outH; outW_ = hdr.outW; outC_ = hdr.outC;
        rawInBytes_  = static_cast<size_t>(inH_) * inW_ * inC_;
        rawOutBytes_ = static_cast<size_t>(outH_) * outW_ * outC_;

        std::vector<int> uses(ts.size(), 0);
        for (const auto& op : ops)
            for (uint32_t k = 0; k < op.numIns; ++k) uses[op.inIds[k]]++;

        std::vector<uint32_t> alias(ts.size());
        for (uint32_t i = 0; i < ts.size(); ++i) alias[i] = i;
        std::vector<bool> skipOp(ops.size(), false);
        for (size_t i = 0; i + 2 < ops.size(); ++i) {
            if (ops[i].opType == 4 && ops[i].numIns == 2 && uses[ops[i].outId] == 2 &&
                ops[i + 1].opType == 5 && ops[i + 2].opType == 5 &&
                ops[i + 1].inIds[0] == ops[i].outId && ops[i + 2].inIds[0] == ops[i].outId) {
                uint32_t aId = ops[i].inIds[0], bId = ops[i].inIds[1];
                uint32_t ca = ts[aId].dims[3], cb = ts[bId].dims[3];
                if (ops[i + 1].p0 == 0 && ops[i + 1].p1 == ca && ops[i + 2].p0 == ca && ops[i + 2].p1 == ca + cb) {
                    alias[ops[i + 1].outId] = aId;
                    alias[ops[i + 2].outId] = bId;
                    skipOp[i] = skipOp[i + 1] = skipOp[i + 2] = true;
                }
            }
        }

        if (api_.mCre(&model_) != kNoError || !model_) return false;
        uint32_t nextIdx = 0;
        auto addOpnd = [&](const NOperandType& ot) -> uint32_t { api_.mOpnd(model_, &ot); return nextIdx++; };
        auto addI32 = [&](int32_t v) -> uint32_t {
            NOperandType ot{kInt32, 0, nullptr, 0.0f, 0};
            uint32_t idx = addOpnd(ot); api_.mVal(model_, static_cast<int32_t>(idx), &v, sizeof(v)); return idx;
        };
        auto addI32Arr = [&](const uint32_t* dims, uint32_t rank, const int32_t* vals, size_t n) -> uint32_t {
            NOperandType ot{kTensorInt32, rank, dims, 0.0f, 0};
            uint32_t idx = addOpnd(ot); api_.mVal(model_, static_cast<int32_t>(idx), vals, n * sizeof(int32_t)); return idx;
        };

        auto isS8 = [](uint32_t k) { return k == 5 || k == 6 || k == 7 || k == 8; };
        std::vector<int32_t> tMap(ts.size(), -1);
        std::vector<std::vector<uint8_t>> wStore;
        auto getT = [&](uint32_t tid) -> uint32_t {
            tid = alias[tid];
            if (tMap[tid] >= 0) return static_cast<uint32_t>(tMap[tid]);
            const WpkTensor& t = ts[tid];
            uint32_t dims[4] = {t.dims[0], t.dims[1], t.dims[2], t.dims[3]};
            int32_t ntype = (t.kind == 4) ? kTensorInt32
                                          : (isS8(t.kind) ? kTensorQuant8AsymmSigned : kTensorQuant8Asymm);
            int32_t zp = (t.kind == 4) ? 0 : -t.offset;
            if (t.kind == 3 || t.kind == 8) {
                uint32_t kH = t.dims[0], kW = t.dims[1], Ci = t.dims[2], Co = t.dims[3];
                dims[0] = Co; dims[1] = kH; dims[2] = kW; dims[3] = Ci;
                wStore.emplace_back(t.dataSize);
                uint8_t* dst = wStore.back().data();
                const uint8_t* src = payload + t.dataOffset;
                for (uint32_t kh = 0; kh < kH; ++kh)
                    for (uint32_t kw = 0; kw < kW; ++kw)
                        for (uint32_t ci = 0; ci < Ci; ++ci)
                            for (uint32_t co = 0; co < Co; ++co)
                                dst[((co * kH + kh) * kW + kw) * Ci + ci] = src[((kh * kW + kw) * Ci + ci) * Co + co];
                NOperandType ot{ntype, 4, dims, t.scale, zp};
                uint32_t idx = addOpnd(ot);
                api_.mVal(model_, static_cast<int32_t>(idx), dst, t.dataSize);
                tMap[tid] = static_cast<int32_t>(idx);
                return idx;
            }
            NOperandType ot{ntype, t.rank, dims, t.scale, zp};
            uint32_t idx = addOpnd(ot);
            if (t.kind == 4) api_.mVal(model_, static_cast<int32_t>(idx), payload + t.dataOffset, t.dataSize);
            tMap[tid] = static_cast<int32_t>(idx);
            return idx;
        };

        for (size_t i = 0; i < ops.size(); ++i) {
            if (skipOp[i]) continue;
            const WpkOp& op = ops[i];
            if (op.opType == 1) {
                int32_t fused = kFusedNone;
                uint32_t outTid = op.outId;
                if (i + 1 < ops.size() && ops[i + 1].opType == 2 && ops[i + 1].inIds[0] == op.outId && uses[op.outId] == 1) {
                    fused = kFusedRelu;
                    outTid = ops[i + 1].outId;
                    skipOp[i + 1] = true;
                }
                uint32_t ins[10] = {
                    getT(op.inIds[0]), getT(op.inIds[1]), getT(op.inIds[2]),
                    addI32(static_cast<int32_t>(op.p1)), addI32(static_cast<int32_t>(op.p1)),
                    addI32(static_cast<int32_t>(op.p1)), addI32(static_cast<int32_t>(op.p1)),
                    addI32(static_cast<int32_t>(op.p0)), addI32(static_cast<int32_t>(op.p0)),
                    addI32(fused)
                };
                uint32_t out = getT(outTid);
                api_.mOp(model_, kOpConv2d, 10, ins, 1, &out);
            } else if (op.opType == 2) {
                uint32_t in = getT(op.inIds[0]), out = getT(op.outId);
                api_.mOp(model_, kOpRelu, 1, &in, 1, &out);
            } else if (op.opType == 3) {
                uint32_t ins[3] = {getT(op.inIds[0]), getT(op.inIds[1]), addI32(kFusedNone)};
                uint32_t out = getT(op.outId);
                api_.mOp(model_, kOpAdd, 3, ins, 1, &out);
            } else if (op.opType == 4) {
                uint32_t ins[3] = {getT(op.inIds[0]), getT(op.inIds[1]), addI32(static_cast<int32_t>(op.p0))};
                uint32_t out = getT(op.outId);
                api_.mOp(model_, kOpConcat, 3, ins, 1, &out);
            } else if (op.opType == 6) {
                uint32_t ins[2] = {getT(op.inIds[0]), addI32(static_cast<int32_t>(op.p0))};
                uint32_t out = getT(op.outId);
                api_.mOp(model_, kOpDepthToSpace, 2, ins, 1, &out);
            } else if (op.opType == 7) {
                uint32_t in = getT(op.inIds[0]), out = getT(op.outId);
                api_.mOp(model_, kOpQuantize, 1, &in, 1, &out);
            } else if (op.opType == 8) {
                const WpkTensor& it = ts[op.inIds[0]];
                uint32_t d4[1] = {4};
                int32_t beg[4] = {0, static_cast<int32_t>(op.p0), static_cast<int32_t>(op.p2), 0};
                int32_t end[4] = {1, static_cast<int32_t>(op.p1), static_cast<int32_t>(op.p3), static_cast<int32_t>(it.dims[3])};
                int32_t str[4] = {1, 1, 1, 1};
                uint32_t ins[7] = {getT(op.inIds[0]), addI32Arr(d4, 1, beg, 4), addI32Arr(d4, 1, end, 4),
                                   addI32Arr(d4, 1, str, 4), addI32(0), addI32(0), addI32(0)};
                uint32_t out = getT(op.outId);
                api_.mOp(model_, kOpStridedSlice, 7, ins, 1, &out);
            } else if (op.opType == 9) {
                uint32_t d42[2] = {4, 2};
                int32_t pads[8] = {0, 0, static_cast<int32_t>(op.p0), static_cast<int32_t>(op.p1),
                                   static_cast<int32_t>(op.p2), static_cast<int32_t>(op.p3), 0, 0};
                uint32_t ins[2] = {getT(op.inIds[0]), addI32Arr(d42, 2, pads, 8)};
                uint32_t out = getT(op.outId);
                api_.mOp(model_, kOpPad, 2, ins, 1, &out);
            } else {
                shutdown(); return false;
            }
        }

        uint32_t inOpnd = getT(hdr.inId), outOpnd = getT(hdr.outId);
        api_.mIO(model_, 1, &inOpnd, 1, &outOpnd);
        if (api_.mFin(model_) != kNoError) { shutdown(); return false; }

        auto t0 = std::chrono::steady_clock::now();
        if (api_.cCre(model_, &mdla, 1, &comp_) != kNoError || !comp_) { shutdown(); return false; }
        api_.cPref(comp_, kPreferSustainedSpeed);
        if (api_.cPrio) api_.cPrio(comp_, kPriorityHigh);
        if (api_.cCache && !cacheDir.empty()) {
            uint8_t tok[32] = {'F','S','R','4','1','2','L','I','T','E','_','S','8','_','V','1',
                               'M','D','L','A','5','0','_','H','A','L','O','_','0','0','0','1'};
            api_.cCache(comp_, cacheDir.c_str(), tok);
        }
        if (api_.cFin(comp_) != kNoError) { shutdown(); return false; }
        compileMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        inPadBytes_ = rawInBytes_;
        outPadBytes_ = rawOutBytes_;
        if (api_.cInPad)  { size_t s = 0; if (api_.cInPad(comp_, 0, &s) == kNoError && s >= rawInBytes_) inPadBytes_ = s; }
        if (api_.cOutPad) { size_t s = 0; if (api_.cOutPad(comp_, 0, &s) == kNoError && s >= rawOutBytes_) outPadBytes_ = s; }

        if (api_.eCre(comp_, &exec_) != kNoError || !exec_) { shutdown(); return false; }
        if (api_.eBoost) api_.eBoost(exec_, 100);
        if (api_.eFlush) api_.eFlush(exec_, 1);
        return true;
    }

    void destroySlot(uint32_t slot) {
        if (slot >= kMaxSlots) return;
        if (slots_[slot].mem && api_.memFree) api_.memFree(slots_[slot].mem);
        slots_[slot] = {};
    }

    bool registerSlotFd(uint32_t slot, int fd, size_t totalBytes,
                        uint32_t inOffset = 0u, uint32_t outOffset = kScratchOutOffset) {
        if (slot >= kMaxSlots || !exec_ || fd < 0 || !api_.memFromFd) return false;
        destroySlot(slot);
        NMemory* mem = nullptr;
        if (api_.memFromFd(totalBytes, 3 /*PROT_READ|PROT_WRITE*/, fd, 0, &mem) != kNoError || !mem) return false;
        slots_[slot] = {mem, inOffset, outOffset, true};
        return true;
    }

    bool registerSlot(uint32_t slot, const AHardwareBuffer* scratchAhwb,
                      uint32_t inOffset = 0u, uint32_t outOffset = kScratchOutOffset) {
        if (slot >= kMaxSlots || !exec_ || !scratchAhwb || !api_.memFromAhwb) return false;
        destroySlot(slot);
        NMemory* mem = nullptr;
        if (api_.memFromAhwb(scratchAhwb, &mem) != kNoError || !mem) return false;
        slots_[slot] = {mem, inOffset, outOffset, true};
        return true;
    }

    bool runSlot(uint32_t slot, double* outMs = nullptr) {
        if (slot >= kMaxSlots || !exec_ || !slots_[slot].ready) return false;
        const auto& s = slots_[slot];
        auto t0 = std::chrono::steady_clock::now();
        int rIn  = api_.eInMem(exec_, 0, nullptr, s.mem, s.inOffset, inPadBytes_);
        int rOut = api_.eOutMem(exec_, 0, nullptr, s.mem, s.outOffset, outPadBytes_);
        int rc   = (rIn == kNoError && rOut == kNoError) ? api_.eRun(exec_) : -1;
        auto t1 = std::chrono::steady_clock::now();
        if (outMs) *outMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return rc == kNoError;
    }

    void shutdown() {
        for (uint32_t i = 0; i < kMaxSlots; ++i) destroySlot(i);
        if (exec_ && api_.eFree) api_.eFree(exec_);
        if (comp_ && api_.cFree) api_.cFree(comp_);
        if (model_ && api_.mFree) api_.mFree(model_);
        exec_ = nullptr; comp_ = nullptr; model_ = nullptr;
    }

    double compileTimeMs() const { return compileMs_; }
    size_t inAllocBytes()  const { return inPadBytes_; }
    size_t outAllocBytes() const { return outPadBytes_; }
    uint32_t inWidth()     const { return inW_; }
    uint32_t inHeight()    const { return inH_; }

private:
    struct Slot {
        NMemory* mem = nullptr;
        uint32_t inOffset = 0;
        uint32_t outOffset = kScratchOutOffset;
        bool ready = false;
    };
    struct Api {
        int (*getCnt)(uint32_t*) = nullptr;
        int (*getDev)(uint32_t, NDevice**) = nullptr;
        int (*getNm)(const NDevice*, const char**) = nullptr;
        int (*mCre)(NModel**) = nullptr;
        void (*mFree)(NModel*) = nullptr;
        int (*mOpnd)(NModel*, const NOperandType*) = nullptr;
        int (*mVal)(NModel*, int32_t, const void*, size_t) = nullptr;
        int (*mOp)(NModel*, int32_t, uint32_t, const uint32_t*, uint32_t, const uint32_t*) = nullptr;
        int (*mIO)(NModel*, uint32_t, const uint32_t*, uint32_t, const uint32_t*) = nullptr;
        int (*mFin)(NModel*) = nullptr;
        int (*cCre)(const NModel*, const NDevice* const*, uint32_t, NCompilation**) = nullptr;
        void (*cFree)(NCompilation*) = nullptr;
        int (*cPref)(NCompilation*, int32_t) = nullptr;
        int (*cPrio)(NCompilation*, int32_t) = nullptr;
        int (*cCache)(NCompilation*, const char*, const uint8_t*) = nullptr;
        int (*cInPad)(const NCompilation*, int32_t, size_t*) = nullptr;
        int (*cOutPad)(const NCompilation*, int32_t, size_t*) = nullptr;
        int (*cFin)(NCompilation*) = nullptr;
        int (*eCre)(const NCompilation*, NExecution**) = nullptr;
        void (*eFree)(NExecution*) = nullptr;
        int (*eBoost)(NExecution*, uint8_t) = nullptr;
        int (*eFlush)(NExecution*, uint8_t) = nullptr;
        int (*eInMem)(NExecution*, int32_t, const NOperandType*, const NMemory*, size_t, size_t) = nullptr;
        int (*eOutMem)(NExecution*, int32_t, const NOperandType*, const NMemory*, size_t, size_t) = nullptr;
        int (*eRun)(NExecution*) = nullptr;
        int (*memFromAhwb)(const AHardwareBuffer*, NMemory**) = nullptr;
        int (*memFromFd)(size_t, int, int, size_t, NMemory**) = nullptr;
        void (*memFree)(NMemory*) = nullptr;
    };

    bool loadNeuronApi() {
        if (!lib_) lib_ = dlopen("/vendor/lib64/mt6897/libneuron_adapter_mgvi.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) lib_ = dlopen("libneuron_adapter_mgvi.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) return false;
        auto sym = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib_, name));
        };
        sym(api_.getCnt, "Neuron_getDeviceCount");
        sym(api_.getDev, "Neuron_getDevice");
        sym(api_.getNm,  "NeuronDevice_getName");
        sym(api_.mCre,   "NeuronModel_create");
        sym(api_.mFree,  "NeuronModel_free");
        sym(api_.mOpnd,  "NeuronModel_addOperand");
        sym(api_.mVal,   "NeuronModel_setOperandValue");
        sym(api_.mOp,    "NeuronModel_addOperation");
        sym(api_.mIO,    "NeuronModel_identifyInputsAndOutputs");
        sym(api_.mFin,   "NeuronModel_finish");
        sym(api_.cCre,   "NeuronCompilation_createForDevices");
        sym(api_.cFree,  "NeuronCompilation_free");
        sym(api_.cPref,  "NeuronCompilation_setPreference");
        sym(api_.cPrio,  "NeuronCompilation_setPriority");
        sym(api_.cCache, "NeuronCompilation_setCaching");
        sym(api_.cInPad, "NeuronCompilation_getInputPaddedSize");
        sym(api_.cOutPad,"NeuronCompilation_getOutputPaddedSize");
        sym(api_.cFin,   "NeuronCompilation_finish");
        sym(api_.eCre,   "NeuronExecution_create");
        sym(api_.eFree,  "NeuronExecution_free");
        sym(api_.eBoost, "NeuronExecution_setBoostHint");
        sym(api_.eFlush, "NeuronExecution_setCacheFlushHint");
        sym(api_.eInMem, "NeuronExecution_setInputFromMemory");
        sym(api_.eOutMem,"NeuronExecution_setOutputFromMemory");
        sym(api_.eRun,   "NeuronExecution_compute");
        sym(api_.memFromAhwb, "NeuronMemory_createFromAHardwareBuffer");
        sym(api_.memFromFd,   "NeuronMemory_createFromFd");
        sym(api_.memFree,     "NeuronMemory_free");
        return api_.getCnt && api_.mCre && api_.cCre && api_.eCre && api_.eInMem && api_.eOutMem && api_.memFromAhwb;
    }

    void* lib_ = nullptr;
    Api api_{};
    NModel* model_ = nullptr;
    NCompilation* comp_ = nullptr;
    NExecution* exec_ = nullptr;
    Slot slots_[kMaxSlots]{};
    uint32_t inW_ = 0, inH_ = 0, inC_ = 0, outW_ = 0, outH_ = 0, outC_ = 0;
    size_t rawInBytes_ = 0, rawOutBytes_ = 0, inPadBytes_ = 0, outPadBytes_ = 0;
    double compileMs_ = 0.0;
};

} // namespace fgmtk_fsr4
