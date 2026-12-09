#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#pragma pack(push, 1)
struct FgBinHeader {
    char magic[4];
    uint32_t version;
    uint32_t inW;
    uint32_t inH;
    uint32_t inC;
    uint32_t outC;
    uint32_t numLayers;
    uint32_t reserved;
};

struct FgLayerDesc {
    uint32_t cOut;
    uint32_t cIn;
    uint32_t k;
    uint32_t stride;
    uint32_t fuse;   // 0 = NONE, 1 = RELU
    uint32_t pad;    // 1 = SAME
};

// FGM2: Native MDLA 5.0 DAG (Practical-RIFE v4.6)
struct FgBin2Header {
    char magic[4];   // "FGM2"
    uint32_t version; // 2
    uint32_t inW;
    uint32_t inH;
    uint32_t inC;
    uint32_t outW;
    uint32_t outH;
    uint32_t outC;
    uint32_t numOps;
    uint32_t reserved;
};

enum FgOpType : uint32_t {
    FG_OP_CONV2D = 1,
    FG_OP_PRELU  = 2,
    FG_OP_ADD    = 3,
    FG_OP_D2S    = 4,
    FG_OP_CONCAT = 5,
};

struct FgGraphOpDesc {
    uint32_t opType;
    uint32_t in0;
    uint32_t in1;
    uint32_t outW;
    uint32_t outH;
    uint32_t outC;
    uint32_t p0;     // CONV: k,       D2S: blockSize
    uint32_t p1;     // CONV: stride
    uint32_t p2;     // CONV: pad
    uint32_t p3;     // CONV/ADD: fuse
    uint32_t wElems; // FP16 count (CONV filter or PRELU alpha)
    uint32_t bElems; // FP16 count (CONV bias)
};
#pragma pack(pop)

struct FgLoadedLayer {
    FgLayerDesc desc{};
    std::vector<uint16_t> filterFp16;
    std::vector<uint16_t> biasFp16;
};

struct FgLoadedOp {
    FgGraphOpDesc desc{};
    std::vector<uint16_t> weightsFp16;
    std::vector<uint16_t> biasFp16;
};

struct FgModelSpec {
    bool isGraph = false;
    uint32_t inW = 256;
    uint32_t inH = 144;
    uint32_t inC = 8;
    uint32_t outW = 256;
    uint32_t outH = 144;
    uint32_t outC = 8;
    std::vector<FgLoadedLayer> layers;
    std::vector<FgLoadedOp> ops;

    static bool loadFromFile(const std::string& path, FgModelSpec& out) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[4]{};
        f.read(magic, 4);
        if (!f) return false;
        f.seekg(0, std::ios::beg);

        if (std::memcmp(magic, "FGM2", 4) == 0) {
            FgBin2Header hdr{};
            f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!f || hdr.version != 2 || hdr.numOps == 0) return false;
            out = {};
            out.isGraph = true;
            out.inW = hdr.inW; out.inH = hdr.inH; out.inC = hdr.inC;
            out.outW = hdr.outW; out.outH = hdr.outH; out.outC = hdr.outC;
            out.ops.resize(hdr.numOps);
            for (uint32_t i = 0; i < hdr.numOps; ++i) {
                auto& op = out.ops[i];
                f.read(reinterpret_cast<char*>(&op.desc), sizeof(FgGraphOpDesc));
                if (!f) return false;
                if (op.desc.wElems > 0) {
                    op.weightsFp16.resize(op.desc.wElems);
                    f.read(reinterpret_cast<char*>(op.weightsFp16.data()), op.desc.wElems * sizeof(uint16_t));
                }
                if (op.desc.bElems > 0) {
                    op.biasFp16.resize(op.desc.bElems);
                    f.read(reinterpret_cast<char*>(op.biasFp16.data()), op.desc.bElems * sizeof(uint16_t));
                }
                if (!f) return false;
            }
            return true;
        }

        if (std::memcmp(magic, "FGM1", 4) == 0) {
            FgBinHeader hdr{};
            f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!f || hdr.version != 1) return false;
            out = {};
            out.isGraph = false;
            out.inW = hdr.inW; out.inH = hdr.inH; out.inC = hdr.inC; out.outC = hdr.outC;
            out.layers.resize(hdr.numLayers);
            for (uint32_t i = 0; i < hdr.numLayers; ++i) {
                auto& L = out.layers[i];
                f.read(reinterpret_cast<char*>(&L.desc), sizeof(FgLayerDesc));
                size_t fElems = size_t(L.desc.cOut) * L.desc.k * L.desc.k * L.desc.cIn;
                L.filterFp16.resize(fElems);
                L.biasFp16.resize(L.desc.cOut);
                f.read(reinterpret_cast<char*>(L.filterFp16.data()), fElems * sizeof(uint16_t));
                f.read(reinterpret_cast<char*>(L.biasFp16.data()), L.desc.cOut * sizeof(uint16_t));
                if (!f) return false;
            }
            return true;
        }
        return false;
    }
};
