#pragma once
#include <cstdint>
#include <cstddef>

namespace cortex {

struct LayerProfile {
    const char* name;
    uint32_t    cycles;
    uint32_t    bytes_read;
};

enum class Status { OK = 0, ALLOC_FAILED, MODEL_INVALID, INVOKE_FAILED };

class Engine {
public:
    Engine(const uint8_t* model_data, uint8_t* arena, size_t arena_size);
    ~Engine();

    Status    SetInput(int index, const void* data, size_t bytes);
    Status    Invoke();
    template<typename T> T* GetOutput(int index);

    void         EnableProfiling(bool enable);
    size_t       GetLayerCount() const;
    LayerProfile GetLayerProfile(size_t idx) const;
    uint32_t     GetTotalCycles() const;

private:
    struct Impl;
    Impl* impl_;
};

// Quantization helpers
inline int8_t QuantizeInt8(float val, float scale, int zero_point) {
    int32_t q = static_cast<int32_t>(val / scale) + zero_point;
    if (q < -128) q = -128;
    if (q >  127) q =  127;
    return static_cast<int8_t>(q);
}

inline float DequantizeInt8(int8_t val, float scale, int zero_point) {
    return scale * (static_cast<int32_t>(val) - zero_point);
}

} // namespace cortex
