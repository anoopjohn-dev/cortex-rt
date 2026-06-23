#pragma once
#include <cstdint>
#include <array>

namespace cortex {

/// Reads ARM Cortex-M DWT cycle counter (falls back to SysTick on other MCUs)
class CycleProfiler {
public:
    static void     Init();
    static void     Reset();
    static uint32_t Read();
    static float    ToMicros(uint32_t cycles, uint32_t cpu_hz);

    /// RAII scope timer — writes elapsed cycles to `out` on destruction
    struct Scope {
        explicit Scope(uint32_t& out) : out_(out), start_(Read()) {}
        ~Scope() { out_ = Read() - start_; }
    private:
        uint32_t& out_;
        uint32_t  start_;
    };
};

/// Lock-free ring-buffer event log for single-core MCUs
template<size_t N = 64>
class EventLog {
public:
    struct Entry { const char* tag; uint32_t cycles; };

    void  Push(const char* tag, uint32_t cycles) {
        buf_[tail_ % N] = {tag, cycles};
        ++tail_;
    }
    Entry Pop() {
        return buf_[head_++ % N];
    }
    bool  Empty() const { return head_ == tail_; }
    size_t Size()  const { return tail_ - head_; }

private:
    std::array<Entry, N> buf_{};
    volatile size_t head_{0}, tail_{0};
};

} // namespace cortex
