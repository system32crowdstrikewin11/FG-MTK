#include "fgmtk_engine.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static bool loadPPM(const std::string& path, uint32_t& w, uint32_t& h, std::vector<uint8_t>& rgba) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic;
    int maxVal = 0;
    f >> magic >> w >> h >> maxVal;
    f.get(); // consume single whitespace byte
    if (magic != "P6" || maxVal != 255) return false;

    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    f.read(reinterpret_cast<char*>(rgb.data()), rgb.size());
    if (!f) return false;

    rgba.resize(size_t(w) * h * 4);
    for (size_t i = 0, p = size_t(w) * h; i < p; ++i) {
        rgba[i * 4 + 0] = rgb[i * 3 + 0];
        rgba[i * 4 + 1] = rgb[i * 3 + 1];
        rgba[i * 4 + 2] = rgb[i * 3 + 2];
        rgba[i * 4 + 3] = 255;
    }
    return true;
}

static bool savePPM(const std::string& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& rgba) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << "P6\n" << w << " " << h << "\n255\n";
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    for (size_t i = 0, p = size_t(w) * h; i < p; ++i) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    f.write(reinterpret_cast<const char*>(rgb.data()), rgb.size());
    return bool(f);
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <model.fgbin> <f0.ppm> <f1.ppm> <out_mid.ppm> [outW] [outH] [sharpness]\n", argv[0]);
        return 1;
    }

    FgModelSpec spec;
    if (!FgModelSpec::loadFromFile(argv[1], spec)) {
        std::fprintf(stderr, "Failed to load .fgbin: %s\n", argv[1]);
        return 1;
    }

    uint32_t inW = 0, inH = 0, w1 = 0, h1 = 0;
    std::vector<uint8_t> f0, f1, outMid;
    if (!loadPPM(argv[2], inW, inH, f0) || !loadPPM(argv[3], w1, h1, f1) || inW != w1 || inH != h1) {
        std::fprintf(stderr, "Failed to load matching P6 PPM frames\n");
        return 1;
    }

    uint32_t outW = (argc > 5) ? std::atoi(argv[5]) : inW;
    uint32_t outH = (argc > 6) ? std::atoi(argv[6]) : inH;
    float sharpness = (argc > 7) ? std::atof(argv[7]) : 0.30f;

    FgMtkEngine engine;
    if (!engine.init(inW, inH, outW, outH, spec)) {
        std::fprintf(stderr, "FgMtkEngine::init failed\n");
        return 1;
    }

    std::printf("Engine ready | MDLA compile/cache load: %.2f ms | Flow grid: %ux%u | Out: %ux%u\n",
                engine.compileTimeMs(), engine.flowWidth(), engine.flowHeight(), outW, outH);

    engine.uploadFrame(0, f0.data());
    engine.uploadFrame(1, f1.data());

    // Warmup + timed pass
    for (int i = 0; i < 10; ++i) engine.step(sharpness, false);
    FgStepTimings t{};
    engine.step(sharpness, false, &t);

    std::printf("Frame step: Downscale=%.3f ms | MDLA 5.0=%.3f ms | Warp+RCAS=%.3f ms | Total=%.3f ms\n",
                t.downscaleMs, t.npuMs, t.warpMs, t.totalMs);

    engine.readbackOutput(outMid);
    if (!savePPM(argv[4], outW, outH, outMid)) {
        std::fprintf(stderr, "Failed to write %s\n", argv[4]);
        return 1;
    }
    std::printf("Wrote interpolated frame: %s\n", argv[4]);
    return 0;
}
