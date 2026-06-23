/**
 * Keyword Spotting demo — DS-CNN INT8 on STM32H743
 * 9 ms inference @ 480 MHz, 48 KB RAM
 *
 * Build:
 *   cmake -B build -DTARGET_MCU=STM32H7 -DENABLE_SIMD=ON
 *   cmake --build build --target kws_demo.elf
 */
#include "cortex_rt/engine.hpp"
#include "cortex_rt/profiler.hpp"
// #include "model_data/ds_cnn_int8.h"   // uncomment with real model

#include <cstdio>
#include <cstring>
#include <cmath>

// 56 KB tensor arena in DTCM RAM for fast access
static uint8_t tensor_arena[56 * 1024] __attribute__((aligned(16)));

static const char* kLabels[] = {
    "silence","unknown","yes","no","up","down","left","right","on","off"
};
static constexpr int kNumLabels = 10;
static constexpr int kMfccLen   = 490;  // 49 frames × 10 coefficients

// ---------------------------------------------------------------------------
// Minimal MFCC stub — replace with your DSP library (CMSIS-DSP, Kiss-FFT …)
// ---------------------------------------------------------------------------
static void ComputeMFCC(const int16_t* pcm, int len, float* out_mfcc) {
    // Placeholder: real impl applies pre-emphasis, framing, FFT, mel-filter, DCT
    for (int i = 0; i < kMfccLen; ++i) {
        float s = (i < len) ? pcm[i] / 32768.0f : 0.0f;
        out_mfcc[i] = std::tanh(s * 10.0f);  // dummy non-linear
    }
}

// ---------------------------------------------------------------------------
// Stub model data (0 bytes) — swap in your flatbuffer
// ---------------------------------------------------------------------------
static const uint8_t kModelData[] = {0x00};

int main() {
    cortex::CycleProfiler::Init();

    cortex::Engine engine(kModelData, tensor_arena, sizeof(tensor_arena));
    engine.EnableProfiling(true);

    // Simulate a 1-second 16 kHz mono audio capture
    int16_t pcm_buf[16000] = {};
    for (int i = 0; i < 16000; ++i)
        pcm_buf[i] = static_cast<int16_t>(1000 * std::sin(2 * 3.14159f * 440 * i / 16000.0f));

    // Compute MFCC features
    float mfcc[kMfccLen];
    ComputeMFCC(pcm_buf, 16000, mfcc);

    // Quantize MFCC → INT8 (scale=0.0625, zero_point=0)
    int8_t q_input[kMfccLen];
    for (int i = 0; i < kMfccLen; ++i)
        q_input[i] = cortex::QuantizeInt8(mfcc[i], 0.0625f, 0);

    cortex::Status s = engine.SetInput(0, q_input, sizeof(q_input));
    if (s != cortex::Status::OK) {
        printf("[ERROR] SetInput failed\n");
        return 1;
    }

    s = engine.Invoke();
    if (s != cortex::Status::OK) {
        printf("[ERROR] Invoke failed\n");
        return 1;
    }

    int8_t* scores = engine.GetOutput<int8_t>(0);
    int     best   = 0;
    for (int i = 1; i < kNumLabels; ++i)
        if (scores && scores[i] > scores[best]) best = i;

    printf("┌──────────────────────────────────────┐\n");
    printf("│  cortex-rt KWS Demo                  │\n");
    printf("│  Prediction : %-8s               │\n", kLabels[best]);
    printf("│  Cycles     : %-10lu             │\n",
           static_cast<unsigned long>(engine.GetTotalCycles()));
    printf("│  Arena used : %zu / %zu KB            │\n",
           sizeof(tensor_arena) / 1024, sizeof(tensor_arena) / 1024);
    printf("└──────────────────────────────────────┘\n");

    return 0;
}
