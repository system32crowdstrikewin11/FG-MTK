# FG-MTK

Custom hardware-accelerated **Frame Generation & Upscaling Engine** built for MediaTek Dimensity 8300 (`MT6897` / APU 780 `MDLA 5.0` + Mali-G615 MC6).

## Architecture

1. **Zero-Copy `AHardwareBuffer` Bridge:** Shares GPU-allocated `AHardwareBuffer`s between Vulkan (`VK_ANDROID_external_memory_android_hardware_buffer`) and MediaTek's Neuron Adapter (`libneuron_adapter_mgvi.so`) to avoid extra CPU readbacks during frame synthesis.
2. **NPU Optical Flow (`MDLA 5.0` + `rife-v4.17_lite`):** Compiles pretrained Practical-RIFE v4.17-lite weights into `FGM2` graphs (`CONV2D`, `PRELU`, `ADD`, `DEPTH_TO_SPACE`, `CONCATENATION`) with `beta` residual scalars folded into convolution weights and `flow_unpack.comp` unpacking flow + mask into device-local `RGBA16F` / `R16F` textures.
3. **Warp, Upscale & Sharpen (`warp_frag.frag` + `SGSR v1` / `FSR 1`):** Performs motion-compensated warping with occlusion blending, scene-cut protection, optional spatial upscaling (`SGSR v1` or `FSR 1`) with RCAS sharpening and split A/B wipe preview, and `VkFence` synchronization + `nice -15` daemon priority.
4. **Customizable Modes & 120 Hz Pacing:** Supports **FG + Upscale**, **FG Only** (100% native resolution with upscaling disabled), and **Upscale Only**, with pipelined `T0.5` presentation.

## On-Device Telemetry (Dimensity 8300)

### Live In-Game Upscale-Only Benchmarks (`-> 1920x856`, Split A/B Wipe)

| Upscaler | Capture -> Output | Observed FPS | Live Frame Time | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **SGSR v1** | `960x424 -> 1920x856` | `61 -> 61` | `0.94 ms` | Low overhead, crisp edges |
| **SGSR v1** | `1344x592 -> 1920x856` | `61 -> 59` | `1.57 ms` | Higher input detail at ~1.6 ms |
| **FSR 1** | `960x424 -> 1920x856` | `61 -> 59` / `59 -> 59` | `3.06 ms`–`7.38 ms` | Heavier 12-tap EASU pass |
| **FSR 1** | `1344x592 -> 1920x856` | `61 -> 61` | `10.45 ms` | High GPU load near 10 ms |
| **FSR 1** | `1440x640 -> 1920x856` | `60 -> 60` | `10.32 ms` | High GPU load near 10 ms |

### Synthetic / Daemon Pipeline Baselines (`1440x810 -> 1080p`)

| Pipeline Configuration | Sync / Path | Avg Latency | Min Latency | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Pure MDLA 5.0 (`rife-v4.17_lite`, `160x96`)** | Direct Neuron compute | `1.624 ms` | `1.379 ms` | 2.89 MB `FGM2`, 39 ops |
| **T1 Passthrough + SGSR v1** | `VkFence` (`F:ON`) | `1.910 ms` | `1.066 ms` | Upscale Only baseline |
| **GPU Smooth Flow + FSR 1** | `VkFence` (`F:ON`) | `2.924 ms` | `2.404 ms` | Fast GPU flow + 12-tap FSR 1 |
| **MDLA 5.0 (`rife-v4.17_lite`) + SGSR v1** | `VkFence` (`F:ON`) | `7.628 ms` | `6.211 ms` | Includes downscale + unpack + warp + SGSR1 |

## Repository Layout

- `core/shaders/` — GLSL shaders (`downscale_tex.comp`, `flow_coarse.comp`, `flow_refine.comp`, `flow_smooth.comp`, `flow_unpack.comp`, `fullscreen.vert`, `warp_frag.frag`, `warp_upscale.comp`)
- `core/include/` — Neuron Adapter C ABI / `AHardwareBuffer` engine (`fgmtk_live_engine.hpp`), `.fgbin` format (`fgmtk_model.hpp`), compiled SPIR-V headers
- `core/src/` — Core C++17 NPU + Vulkan engine & CLI test runners
- `daemon/` — Root service (`/data/local/tmp/fgmtkd`) for frame synthesis and benchmarking
- `tools/` — Python exporters (`export_rife_v46.py`, `export_rife_v417_lite.py`) and MDLA probe utilities
- `app/` — Android Miuix Compose UI (`MainActivity.kt`) and foreground 120 Hz overlay service (`FgOverlayService.kt`)
- `.github/workflows/` — Automated Android / NDK release APK build pipeline

## Next Milestones

- **Offline Vulkan Swapchain Layer (`VK_LAYER_FGMTK_fsr3`):** Intercept `vkCreateSwapchainKHR` and `vkQueuePresentKHR` for offline Vulkan/DXVK titles without full-screen overlay or `MediaProjection` capture limits (strictly for offline/single-player use; never use on online anti-cheat games).
- **Root `SurfaceFlinger` Capture Option:** Alternative capture path for online titles that improves screen-recording and overlay compatibility.
