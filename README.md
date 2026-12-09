# FG-MTK

Custom hardware-accelerated **Frame Generation & Upscaling Engine** built from scratch for MediaTek Dimensity 8300 (`MT6897` / APU 780 `MDLA 5.0` + Mali-G615 MC6).

## Architecture

1. **Zero-Copy `AHardwareBuffer` Bridge:** Shares GPU-only `AHardwareBuffer` tensors directly between Vulkan (`VK_ANDROID_external_memory_android_hardware_buffer`) and MediaTek's private NeuroPilot Neuron Adapter (`libneuron_adapter_mgvi.so`) with zero CPU copies or cache flushes.
2. **NPU Optical Flow (`MDLA 5.0`):** Pins FP16 convolutional optical-flow + occlusion-mask inference strictly to `mtk-mdla` (`MDLA_5_0`) so neural inference never steals GPU cycles from the running game.
3. **Fused Mali-G615 TMU Warp & Upscale (`warp_upscale.comp`):** Hardware bilinear texture sampling (`VK_FILTER_LINEAR`) for occlusion-aware bidirectional warping, scene-cut protection, decoupled input/output resolution upscaling, and fused 4-tap RCAS sharpening in a single compute pass.

## Verified On-Device Telemetry (Dimensity 8300, 1080p Target)

| NPU Flow Grid | TMU Downscale + FP16 | MDLA 5.0 Inference | TMU Warp + Store | Total Pipeline Latency |
| :--- | :---: | :---: | :---: | :---: |
| **`480 × 270`** | `0.537 ms` | `0.813 ms` | `2.328 ms` | **`3.678 ms`** (`3.296 ms` min) |
| **`640 × 360`** | `0.646 ms` | `1.283 ms` | `2.342 ms` | **`4.271 ms`** (`3.922 ms` min) |

## Repository Layout

- `core/shaders/` — GLSL compute shaders (`downscale_tex.comp`, `warp_upscale.comp`)
- `core/include/` — Neuron Adapter C ABI / `AHardwareBuffer` shims, `.fgbin` model format (`fgmtk_model.hpp`), compiled SPIR-V headers
- `core/src/` — Core C++17 NPU + Vulkan engine & CLI test runners
- `daemon/` — Root service (`/data/local/tmp/fgmtkd`) for live frame capture and 120 Hz overlay presentation
- `tools/` — Python FP16 weight exporters (`.fgbin`)
- `app/` — Android Kotlin UI frontend
- `benchmarks/archive/` — Early APU 780 & zero-copy pipeline benchmarks
