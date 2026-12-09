#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$ROOT_DIR/build_termux"
mkdir -p "$BUILD_DIR" "$ROOT_DIR/core/include"

echo "[1/2] Compiling GLSL compute shaders -> SPIR-V headers..."
glslangValidator -V --vn downscale_tex_spv "$ROOT_DIR/core/shaders/downscale_tex.comp" -o "$ROOT_DIR/core/include/downscale_tex.spv.h"
glslangValidator -V -DUSE_RCAS=0 --vn warp_raw_spv   "$ROOT_DIR/core/shaders/warp_upscale.comp" -o "$ROOT_DIR/core/include/warp_raw.spv.h"
glslangValidator -V -DUSE_RCAS=1 --vn warp_sharp_spv "$ROOT_DIR/core/shaders/warp_upscale.comp" -o "$ROOT_DIR/core/include/warp_sharp.spv.h"
glslangValidator -V --vn fullscreen_vert_spv "$ROOT_DIR/core/shaders/fullscreen.vert" -o "$ROOT_DIR/core/include/fullscreen_vert.spv.h"
glslangValidator -V --vn warp_frag_spv       "$ROOT_DIR/core/shaders/warp_frag.frag"  -o "$ROOT_DIR/core/include/warp_frag.spv.h"
glslangValidator -V --vn flow_coarse_spv     "$ROOT_DIR/core/shaders/flow_coarse.comp" -o "$ROOT_DIR/core/include/flow_coarse.spv.h"
glslangValidator -V --vn flow_refine_spv     "$ROOT_DIR/core/shaders/flow_refine.comp" -o "$ROOT_DIR/core/include/flow_refine.spv.h"
glslangValidator -V --vn flow_smooth_spv     "$ROOT_DIR/core/shaders/flow_smooth.comp" -o "$ROOT_DIR/core/include/flow_smooth.spv.h"
glslangValidator -V --vn flow_unpack_spv     "$ROOT_DIR/core/shaders/flow_unpack.comp" -o "$ROOT_DIR/core/include/flow_unpack.spv.h"

echo "[2/2] Compiling native arm64-v8a binaries (Android 16 / API 36, 16KB aligned)..."
CXX_FLAGS=(
  --target=aarch64-linux-android36
  -O3 -std=c++17
  -Wl,-z,max-page-size=16384
  -I"$ROOT_DIR/core/include"
  -include "$ROOT_DIR/core/include/ahwb_dl.h"
)

if [ -f "$ROOT_DIR/benchmarks/archive/fg_pipeline_tex.cpp" ]; then
  clang++ "${CXX_FLAGS[@]}" "$ROOT_DIR/benchmarks/archive/fg_pipeline_tex.cpp" -o "$BUILD_DIR/fg_pipeline_tex" -ldl
fi

for src in "$ROOT_DIR"/core/src/*.cpp "$ROOT_DIR"/daemon/*.cpp; do
  [ -e "$src" ] || continue
  name="$(basename "${src%.cpp}")"
  echo "  Building $name..."
  clang++ "${CXX_FLAGS[@]}" "$src" -o "$BUILD_DIR/$name" -ldl
done

echo "Done! Binaries ready in $BUILD_DIR:"
ls -lh "$BUILD_DIR"
