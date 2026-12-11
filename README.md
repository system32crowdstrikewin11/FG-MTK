# FG-MTK

Hardware-accelerated **2x Frame Generation & Spatial Upscaling Engine** built for MediaTek Dimensity SoCs (`MT6897` Dimensity 8300 / APU 780 `MDLA 5.0` + Mali-G615 MC6).

## Live Showcase (Dimensity 8300 · MDLA 5.0 NPU)

| Genshin Impact (`1920x864` · `59 -> 119 FPS` · `NPU 2.6 ms`) |
| :---: |
| ![Genshin Impact 59 to 119 FPS on MDLA 5.0 NPU](screenshots/genshin_60_to_120fps.png) |

## Architecture

1. **In-Process ReZygisk Vulkan & OpenGL ES Hook (`zygisk/fgmtk_zygisk.cpp`):**
   - Intercepts `vkCreateSwapchainKHR` / `vkQueuePresentKHR` (Vulkan) and `eglSwapBuffers` (OpenGL ES) via targeted GOT patching with `PT_GNU_RELRO` (`PROT_READ`) restoration and automatic exclusion of anti-tamper/integrity libraries (`libpairipcore.so`, etc.).
   - Pre-acquires synthetic swapchain buffers on the render thread and offloads NPU synthesis + presentation to a dedicated async worker thread so game render threads never stall.
   - Uses **`VK_GOOGLE_display_timing`** (`VkPresentTimesInfoGOOGLE`) for hardware VSync cadence alignment across `30 -> 60`, `45 -> 90`, and `60 -> 120` FPS targets, paired with **`VK_EXT_queue_family_foreign`** barriers for Mali-G615 L2/AFBC cache coherency.
2. **Zero-Copy `AHardwareBuffer` IPC Bridge (`daemon/fgmtkd`):**
   - Stages `fgmtkd` to `/data/local/tmp/fgmtkd_z` to inherit Android 16's unrestricted Bionic linker namespace (`libneuron_adapter_mgvi.so`).
   - Shares GPU-allocated `AHardwareBuffer` handles over `SCM_RIGHTS` Unix domain sockets directly into MediaTek's Neuron Adapter (`MDLA 5.0`), avoiding CPU readbacks.
3. **NPU Optical Flow & Spatial Upscaling (`core/`):**
   - Runs `rife-v4.17_lite` / `ifnet_lite` `FGM2` graphs on MDLA 5.0 with motion-compensated warping, occlusion blending, scene-cut detection, and optional `SGSR v1` / `FSR 1` + RCAS sharpening.
4. **Companion App & Live Telemetry HUD (`app/`):**
   - Per-app ReZygisk profile manager (`targets.conf`), backend selector (`MDLA 5.0 NPU` vs. `Mali-G615 GPU Flow`), preset cadence targets, and a live `FGMTK_STAT` floating HUD overlay showing base FPS, generated FPS, NPU inference latency, and active graphics API.

## On-Device Benchmarks (POCO X6 Pro · Dimensity 8300)

### Live In-Game ReZygisk NPU Frame Generation (`1920x864`, Vulkan)

| Mode / Target | Base -> Output FPS | NPU Frame Time | Power / Battery Temp | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **60 -> 120 FPS (`T120`)** | `59 -> 119 FPS (+59)` | `2.6 ms` | — | Async worker + pre-acquired swapchain slot |
| **45 -> 90 FPS (`T120`)** | `45 -> 90 FPS (+45)` | `3.3 ms` | `6.3 W` / `41.8°C` | Lower power & heat than native 60 FPS (`8.2 W`) |

### Standalone Upscale-Only & Synthetic Baselines

| Pipeline Configuration | Resolution | Observed FPS / Latency | Notes |
| :--- | :---: | :---: | :--- |
| **SGSR v1 (Upscale Only)** | `960x424 -> 1920x856` | `61 -> 61 FPS` (`0.94 ms`) | Low GPU overhead, crisp edges |
| **SGSR v1 (Upscale Only)** | `1344x592 -> 1920x856` | `61 -> 59 FPS` (`1.57 ms`) | Higher input detail at ~1.6 ms |
| **FSR 1 (Upscale Only)** | `960x424 -> 1920x856` | `61 -> 59 FPS` (`3.06 ms`) | 12-tap EASU pass |
| **Pure MDLA 5.0 (`rife-v4.17_lite`)** | `160x96` flow tensor | `1.624 ms` avg (`1.379 ms` min) | 2.89 MB `FGM2` compiled graph |

## Repository Layout

- `zygisk/` — ReZygisk module (`fgmtk_zygisk.cpp`), root companion daemon spawner, and Magisk/KernelSU module packager (`pack_zip.py`)
- `daemon/` — Root zero-copy IPC service (`fgmtkd`) executing MDLA 5.0 NPU inference
- `core/` — C++17 Neuron Adapter / `AHardwareBuffer` engine (`core/include/`, `core/src/`) and GLSL/SPIR-V shaders (`core/shaders/`)
- `layer/` — Standalone Vulkan implicit/explicit swapchain layer (`VK_LAYER_FGMTK_fsr3`)
- `app/` — Android Jetpack Compose companion app (`MainActivity.kt`), `ZygiskConfigManager.kt`, and live `FGMTK_STAT` overlay service
- `models/` & `tools/` — Quantized `.fgbin` flow models and Python RIFE/IFNet model exporters
- `screenshots/` — On-device capture and HUD telemetry screenshots
- `.github/workflows/` — Automated CI/CD builds for the signed APK and standalone `FG-MTK-Zygisk-Module` zip
