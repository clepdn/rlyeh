#include "strata/models/inkling2/inkling2_moe.hpp"

namespace strata::inkling2 {
namespace {
bool unavailable(std::string& error) {
    error = "Inkling 2 MoE CUDA kernels were not built";
    return false;
}
}  // namespace

bool moe_cuda_available() noexcept { return false; }
bool moe_route(const MoeRouterWeights&, const float*, int, const MoeWorkspace&, const MoeTrace&,
               void*, std::string& error) { return unavailable(error); }
bool moe_project(const MoeExpertAccess&, const float*, int, float, float, const MoeWorkspace&,
                 const MoeTrace&, void*, std::string& error) { return unavailable(error); }
bool moe_project_grouped(MoeExpertFormat, const MoeGroup*, int, int, const int*, const float*,
                         int, float, float, const MoeWorkspace&, void*, std::string& error) {
    return unavailable(error);
}
bool moe_build_groups(const MoeExpert*, const int*, int, MoeGroup*, int*, void*, std::string& error) {
    return unavailable(error);
}
bool moe_combine(const float*, float*, float*, int, int, const MoeWorkspace&, const MoeTrace&, void*,
                 std::string& error) { return unavailable(error); }
bool moe_combine_rows(const float*, float*, const int*, const int*, int, float*, int,
                      const MoeWorkspace&, void*, std::string& error) { return unavailable(error); }
bool moe_forward(const MoeRouterWeights&, const MoeExpertAccess&, const float*, const float*,
                 float*, float*, int, int, float, float, const MoeWorkspace&, const MoeTrace&, void*,
                 std::string& error) { return unavailable(error); }
}  // namespace strata::inkling2
