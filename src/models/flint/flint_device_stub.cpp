// Built when no CUDA compiler is available. Every entry point reports that the
// device is unavailable; nothing here computes model arithmetic on the host.
#include "strata/models/flint/flint_device.hpp"

namespace strata::flint::dev {

bool available() noexcept { return false; }
int device_count() noexcept { return 0; }
bool initialize(int, std::string& error) {
    error = "Flint CUDA kernels were not built (no CUDA compiler at configure time)";
    return false;
}
std::string last_error() { return "CUDA unavailable"; }
bool check(std::string& error) { error = "CUDA unavailable"; return false; }
void* device_alloc(std::size_t) { return nullptr; }
void device_free(void*) noexcept {}
void* host_alloc_pinned(std::size_t) { return nullptr; }
void host_free_pinned(void*) noexcept {}
void* host_device_pointer(void*) { return nullptr; }
void device_memory(std::size_t& free_bytes, std::size_t& total_bytes) noexcept {
    free_bytes = 0;
    total_bytes = 0;
}
Stream stream_create() { return nullptr; }
void stream_destroy(Stream) noexcept {}
bool stream_synchronize(Stream) { return false; }
bool copy_h2d(void*, const void*, std::size_t, Stream) { return false; }
bool copy_d2h(void*, const void*, std::size_t, Stream) { return false; }
bool copy_d2d(void*, const void*, std::size_t, Stream) { return false; }
bool memset_async(void*, int, std::size_t, Stream) { return false; }

Event event_create(bool) { return nullptr; }
void event_destroy(Event) noexcept {}
bool event_record(Event, Stream) { return false; }
bool stream_wait_event(Stream, Event) { return false; }
bool event_synchronize(Event) { return false; }
bool event_query(Event) { return false; }
float event_elapsed_ms(Event, Event) { return -1.0F; }

Graph graph_capture_begin(Stream) { return nullptr; }
bool graph_capture_end(Graph) { return false; }
bool graph_launch(Graph, Stream) { return false; }
void graph_destroy(Graph) noexcept {}

void linear(const Linear&, const float*, float*, Stream) {}
void linear_add(const Linear&, const float*, float*, Stream) {}
void linear_group(const Linear*, float* const*, int, const float*, Stream) {}
void linear_batched(const Linear&, const float*, float*, int, Stream) {}
void linear_batched_grouped(const GroupedExpertWeights*, int, int, const float*, const float*,
                            const int*, int, int, int, float*, Stream) {}
void scatter_add_grouped(const float*, const int*, const float*, int, int, int, float*, Stream) {}
void embedding(const std::uint16_t*, int, int, int, float*, Stream) {}
void embedding_batched(const std::uint16_t*, int, const int*, int, int, float*, Stream) {}
void embedding_token(const std::uint16_t*, int, const int*, int, float*, Stream) {}
void rms_norm(const float*, float*, const std::uint16_t*, int, int, float, Stream) {}
void rope(float*, float*, int, int, int, int, float, Stream) {}
void rope_batched(float*, float*, int, int, int, int, int, float, Stream) {}
void rope_position(float*, float*, int, int, int, const int*, float, Stream) {}
void attention(const float*, const float*, const float*, const std::uint16_t*, std::uint16_t*,
               std::uint16_t*, int, int, int, int, int, int, float*, float*, Stream) {}
void attention_batched(const float*, const float*, const float*, const std::uint16_t*,
                       std::uint16_t*, std::uint16_t*, int, int, int, int, int, int, int, float*,
                       Stream) {}
void attention_batched_legacy(const float*, const float*, const float*, const std::uint16_t*,
                              std::uint16_t*, std::uint16_t*, int, int, int, int, int, int, int,
                              float*, Stream) {}
void attention_position(const float*, const float*, const float*, const std::uint16_t*,
                        std::uint16_t*, std::uint16_t*, int, int, int, const int*, int, int,
                        float*, float*, Stream) {}
void attention_prep_position(float*, float*, const float*, const std::uint16_t*,
                             const std::uint16_t*, float, float, std::uint16_t*, std::uint16_t*,
                             int, int, int, const int*, int, Stream) {}
void attention_cached_position(const float*, const std::uint16_t*, const std::uint16_t*,
                               const std::uint16_t*, int, int, int, const int*, int, int, float*,
                               float*, Stream) {}
void router_topk(const float*, int, int, int*, float*, Stream) {}
void router_topk_batched(const float*, int, int, int, int*, float*, Stream) {}
void gather_rows(const float*, const int*, int, int, float*, Stream) {}
void scatter_add_rows(const float*, const int*, const float*, int, int, float*, Stream) {}
void silu_mul(const float*, const float*, float*, int, Stream) {}
void add_scaled(const float*, float*, float, int, Stream) {}
void route_experts(const float*, const RoutePlan&, Stream) {}
void moe_gate_up(const float*, const ExpertWeights*, int, int, int, WeightKind, float*, Stream) {}
void moe_down_combine(const float*, const ExpertWeights*, const float*, int, int, int, WeightKind,
                      const float*, float*, Stream) {}
void hybrid_publish(const float*, int, const int*, const float*, const ExpertWeights*,
                    const std::uint8_t*, int, ExpertWeights*, HybridSlot*, float*, const unsigned*,
                    unsigned, Stream) {}
void hybrid_await_add(HybridSlot*, const float*, const unsigned*, unsigned, float*, int, unsigned*,
                      Stream) {}

}  // namespace strata::flint::dev
