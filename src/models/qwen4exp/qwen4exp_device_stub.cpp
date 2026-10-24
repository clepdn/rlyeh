// Built when no CUDA compiler is available. Every entry point reports that the
// device is unavailable; nothing here computes model arithmetic on the host.
#include "strata/models/qwen4exp/qwen4exp_device.hpp"

namespace strata::qwen4exp::dev {

bool available() noexcept { return false; }
int device_count() noexcept { return 0; }
bool initialize(int, std::string& error) {
    error = "Qwen4-Exp CUDA kernels were not built (no CUDA compiler at configure time)";
    return false;
}
std::string last_error() { return "CUDA unavailable"; }
bool check(std::string& error) { error = "CUDA unavailable"; return false; }
void* device_alloc(std::size_t) { return nullptr; }
void device_free(void*) noexcept {}
void* host_alloc_pinned(std::size_t) { return nullptr; }
void host_free_pinned(void*) noexcept {}
void device_memory(std::size_t& f, std::size_t& t) noexcept { f = 0; t = 0; }
Stream stream_create() { return nullptr; }
Stream stream_create_priority(int) { return nullptr; }
void stream_destroy(Stream) noexcept {}
bool stream_synchronize(Stream) { return false; }
Event event_create() { return nullptr; }
void event_destroy(Event) noexcept {}
void event_record(Event, Stream) {}
void stream_wait_event(Stream, Event) {}
bool event_synchronize(Event) { return false; }
bool event_query(Event) { return false; }
float event_elapsed_ms(Event, Event) { return 0.0F; }
bool copy_h2d(void*, const void*, std::size_t, Stream) { return false; }
bool copy_d2h(void*, const void*, std::size_t, Stream) { return false; }
bool copy_d2d(void*, const void*, std::size_t, Stream) { return false; }
bool memset_async(void*, int, std::size_t, Stream) { return false; }
void linear(const Linear&, const float*, int, float*, int, int, bool, Stream) {}
void bf16_rows_to_f32(const std::uint16_t*, float*, int, int, int, Stream) {}
void rms_norm(const float*, int, float*, int, const void*, NormWeight, bool, int, int, int, float, Stream) {}
void silu_scaled(float*, int, int, int, float, Stream) {}
void hc_mix(const float*, const float*, float*, int, int, int, Stream) {}
void hc_injection(float*, int, int, Stream) {}
void hc_combine(float*, const float*, const float*, int, int, int, Stream) {}
void gdn_conv(float*, int, float*, const std::uint16_t*, int, int, Stream) {}
void gdn_prepare(float*, int, const float*, const float*, int, const std::uint16_t*, const std::uint16_t*, float*,
                 float*, int, int, int, int, Stream) {}
void gdn_recurrence(const float*, int, const float*, const float*, float*, float*, int, int, int, int, int, int,
                    Stream) {}
void gdn_norm_gate(float*, int, const float*, int, const std::uint16_t*, int, int, int, float, bool, Stream) {}
void attention_prepare(const float*, const float*, const float*, const std::uint16_t*, const std::uint16_t*,
                       const AttentionShape&, int, int, float*, std::uint16_t*, std::uint16_t*, Stream) {}
void attention(const float*, const std::uint16_t*, const std::uint16_t*, const float*, const AttentionShape&, int,
               int, const int*, int, float*, Stream) {}
void indexer_append(const float*, int, int, int, int, int, int, int, float, const std::uint16_t*, float, float*,
                    float*, Stream) {}
void indexer_select(float*, int, int, int, int, int, int, int, float, const std::uint16_t*, float, const float*, int,
                    float*, int*, int, Stream) {}
void router_topk(const float*, int, int, int, int*, float*, Stream) {}
void silu_mul(const float*, int, float*, int, int, int, Stream) {}
void sigmoid_scale_rows(float*, int, const float*, int, int, Stream) {}
void moe_experts(const ExpertSlot*, const int*, int, int, const int*, const float*, int, const float*, int, float*,
                 float*, int, int, Stream) {}
void write_words(const std::uint32_t*, int, void*, Stream) {}
void moe_reduce(const float*, const int*, int, int, int, float*, Stream) {}
void csf_decode(const std::uint8_t*, int, int, const std::uint32_t*, int, std::uint8_t*, Stream) {}
void csf_decode_expert(const std::uint8_t* const[3], const std::uint32_t* const[3], const int[3], std::uint8_t* const[3],
                       const int[3], const int[3], Stream) {}
void ple_dequant(const std::uint8_t*, const std::uint8_t*, float, int, int, int, float*, Stream) {}
void ple_gate(const float*, const float*, const float*, float*, int, int, int, Stream) {}
void ple_conv_add(const float*, const float*, float*, const std::uint16_t*, int, int, int, int, float*, Stream) {}
void argmax_rows(const float*, int, int, int*, Stream) {}

}  // namespace strata::qwen4exp::dev
