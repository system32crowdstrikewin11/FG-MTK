#pragma once
#include <cstdint>
constexpr uint32_t FG_FLAG_PASSTHROUGH_T1 = 1u << 0; // Skip flow/NPU; run AFBC FSR1 EASU+RCAS on T1 only;
constexpr uint32_t FG_FLAG_SPLIT_WIPE     = 1u << 1; // Left = Raw Bilinear, Right = FSR1 EASU+RCAS;
constexpr uint32_t FG_FLAG_USE_NPU_FLOW   = 1u << 2;
constexpr uint32_t FG_FLAG_NO_FENCE       = 1u << 5; // 0 = Real 2-Level Pyramid Optical Flow, 1 = MDLA 5.0 NPU;
constexpr uint32_t FG_FLAG_OUT_SRGB = 1u << 6;
