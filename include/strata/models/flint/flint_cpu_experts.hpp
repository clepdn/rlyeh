#pragma once

// Host NVFP4 expert FFN for hybrid Flint decode.
//
// The GPU keeps attention, the dense spine, the router, the shared expert and
// the VRAM-resident routed experts; every routed expert whose record lives in
// pinned host RAM is computed here, on the CPU, straight from its GGML
// `block_nvfp4` bytes. One run() reproduces one MoE layer's routed-expert
// contribution:
//
//   mid_r[i] = silu((gate_r x)[i]) * (up_r x)[i]                      i < intermediate
//   out[j]   = 0; for r in rank order: out[j] = fmaf(weights[r], (down_r mid_r)[j], out[j])
//
// The weight decoding is dev::moe_gate_up()'s: the same E2M1 table, the same
// `uint8 d[4]` UE4M3 scale decode (0x00 and 0x7F are zero, a zero exponent is
// subnormal), the same per-projection global scale applied to the row sum, and
// the same FP32 accumulation. The SiLU is the device's `silu_mul` formula,
// v / (1 + exp(-v)) * w, evaluated in FP32 here instead of with __expf. The
// summation order is this file's own (it is fixed per Isa, which is what makes
// the results independent of the thread count); the numbers therefore agree
// with the device up to FP32 reordering, not bit for bit.
//
// Buffers are caller-owned and nothing is allocated on the hot path. A pool is
// an object, not a thread-safe service: exactly one decode thread calls run().

#include <cstdint>
#include <memory>

namespace strata::flint::cpu {

// Host pointers to one expert's three NVFP4 records. `gate` is
// [intermediate, hidden], `up` is [intermediate, hidden] and `down` is
// [hidden, intermediate], each a row-major array of 36-byte `block_nvfp4`
// rows whose row stride is (columns / 64) * 36 bytes. The global scales
// multiply each projection's row sums (the per-tensor or per-expert scale the
// checkpoint carries).
//
// A rank whose gate/up/down pointer is null contributes nothing: its mid row is
// zeroed and it is skipped in the down combine (this mirrors the device
// `selected[r].gate == nullptr` skip the hybrid handshake uses for ranks the
// GPU keeps).
struct ExpertView {
    const std::uint8_t* gate{};
    const std::uint8_t* up{};
    const std::uint8_t* down{};
    float gate_scale{1.0F};
    float up_scale{1.0F};
    float down_scale{1.0F};
};

// One expert of a prefill batch: the same weights as an ExpertView, the first
// row of the packed batch output it writes, and how many consecutive rows
// follow. The caller names the activation row of every packed output row, so a
// batch computes many (expert, token) pairs while reading each record once.
struct BatchExpert {
    ExpertView view;
    int out_offset{};
    int rows{1};
};

// Largest row count one BatchExpert may carry (the kernels are specialized per
// count so the weight decode is shared by every row in registers).
inline constexpr int kBatchRows = 8;

enum class Isa : std::uint8_t {
    Scalar,
    Avx2,
    Avx512,
};

// Fastest kernel this CPU can execute: Avx512 when AVX-512F and FMA are
// available, else Avx2 when AVX2 and FMA are, else Scalar. The kernels are
// compiled with function-level target attributes, so the build needs no global
// -mavx2/-mavx512 flags and the scalar path runs anywhere.
[[nodiscard]] Isa best_isa() noexcept;
[[nodiscard]] const char* isa_name(Isa isa) noexcept;  // "scalar" | "avx2" | "avx512"

class ExpertPool {
public:
    // `threads` is the total number of workers including the calling thread
    // (>= 1). `hidden` and `intermediate` must be positive multiples of 64.
    // Throws std::invalid_argument on a bad shape or an Isa this CPU lacks.
    explicit ExpertPool(unsigned threads, int hidden, int intermediate, Isa isa = best_isa());
    ~ExpertPool();  // stops and joins the workers
    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;

    // Workers spin (pausing, not sleeping) between run() calls so the next
    // token pays no wake-up latency. end_burst() drops them back to a blocking
    // wait, which costs no CPU while the pool is idle. run() works either way.
    void begin_burst();
    void end_burst();

    // Computes the layer's routed-expert contribution for `count` ranks:
    //   mid_r[i] = silu((gate_r x)[i]) * (up_r x)[i]
    //   out[j] = 0, then for r = 0..count-1 in order:
    //            out[j] = fmaf(weights[r], (down_r mid_r)[j], out[j])
    // FP32 throughout; `out` is always fully written (zeros for count 0).
    // 0 <= count <= 8. `weights` holds `count` route weights (nullptr = every
    // weight 1). Results are bit-identical for any thread count using the same
    // Isa. Not thread-safe across concurrent callers.
    void run(const float* x, const ExpertView* experts, const float* weights, int count,
             float* out);

    // Prefill batch, split into submit and wait so the caller can enqueue the
    // GPU's share of the layer between the two and let the CPU and GPU work
    // overlap. For every BatchExpert e and every packed row
    // p = e.out_offset + k < e.out_offset + e.rows:
    //
    //   mid_e[k, i] = silu((gate_e x[rows[p]])[i]) * (up_e x[rows[p]])[i]
    //   out[p, :]   = (down_e mid_e[k, :]) * down_scale
    //
    // `x` is the activation matrix (hidden floats per row), `rows` a host
    // array with one activation-row index per packed output row and `out` a
    // packed [sum of e.rows, hidden] matrix. No route weight is applied (the
    // caller scales); a null gate/up/down contributes zeros like run().
    // 1 <= e.rows <= kBatchRows. Each expert's weight rows are decoded once
    // and applied to every one of its rows, so a batch reads each record once.
    // Results are bit-identical for any thread count using the same Isa.
    // submit_batch must be followed by wait_batch before any other call.
    void submit_batch(const float* x, const int* rows, const BatchExpert* experts, int count,
                      float* out);
    void wait_batch();

    [[nodiscard]] unsigned threads() const noexcept;
    [[nodiscard]] Isa isa() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::flint::cpu
