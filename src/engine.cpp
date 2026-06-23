#include "cortex_rt/engine.hpp"
#include "cortex_rt/profiler.hpp"
#include <cstring>
#include <cstdio>

// TensorFlow Lite Micro headers (bring your own vendor bundle)
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace cortex {

struct Engine::Impl {
    const tflite::Model*                    model{nullptr};
    tflite::MicroInterpreter*               interpreter{nullptr};
    tflite::MicroMutableOpResolver<10>      resolver;
    uint8_t* arena{nullptr};
    size_t   arena_size{0};
    bool     profiling{false};

    static constexpr size_t kMaxLayers = 64;
    LayerProfile profiles[kMaxLayers]{};
    size_t       profile_count{0};
    uint32_t     total_cycles{0};
};

Engine::Engine(const uint8_t* model_data, uint8_t* arena, size_t arena_size) {
    impl_             = new Impl();
    impl_->arena      = arena;
    impl_->arena_size = arena_size;

    impl_->model = tflite::GetModel(model_data);

    impl_->resolver.AddConv2D();
    impl_->resolver.AddDepthwiseConv2D();
    impl_->resolver.AddFullyConnected();
    impl_->resolver.AddSoftmax();
    impl_->resolver.AddReshape();
    impl_->resolver.AddAveragePool2D();
    impl_->resolver.AddMaxPool2D();
    impl_->resolver.AddQuantize();
    impl_->resolver.AddDequantize();
    impl_->resolver.AddMul();

    impl_->interpreter = new tflite::MicroInterpreter(
        impl_->model, impl_->resolver, arena, arena_size);

    TfLiteStatus s = impl_->interpreter->AllocateTensors();
    if (s != kTfLiteOk) {
        printf("[cortex-rt] AllocateTensors failed — arena too small?\n");
    }
}

Engine::~Engine() {
    delete impl_->interpreter;
    delete impl_;
}

Status Engine::SetInput(int index, const void* data, size_t bytes) {
    TfLiteTensor* t = impl_->interpreter->input(index);
    if (!t)              return Status::MODEL_INVALID;
    if (t->bytes != bytes) {
        printf("[cortex-rt] Input size mismatch: got %zu, expected %zu\n",
               bytes, t->bytes);
        return Status::MODEL_INVALID;
    }
    memcpy(t->data.raw, data, bytes);
    return Status::OK;
}

Status Engine::Invoke() {
    CycleProfiler::Reset();
    uint32_t t0 = CycleProfiler::Read();

    TfLiteStatus s = impl_->interpreter->Invoke();

    impl_->total_cycles = CycleProfiler::Read() - t0;
    return (s == kTfLiteOk) ? Status::OK : Status::INVOKE_FAILED;
}

template<typename T>
T* Engine::GetOutput(int index) {
    TfLiteTensor* t = impl_->interpreter->output(index);
    if (!t) return nullptr;
    return reinterpret_cast<T*>(t->data.raw);
}

// Explicit template instantiations
template float*   Engine::GetOutput<float>(int);
template int8_t*  Engine::GetOutput<int8_t>(int);
template uint8_t* Engine::GetOutput<uint8_t>(int);

void     Engine::EnableProfiling(bool enable) { impl_->profiling = enable; }
uint32_t Engine::GetTotalCycles()  const      { return impl_->total_cycles; }
size_t   Engine::GetLayerCount()   const      { return impl_->profile_count; }

LayerProfile Engine::GetLayerProfile(size_t idx) const {
    return impl_->profiles[idx];
}

} // namespace cortex
