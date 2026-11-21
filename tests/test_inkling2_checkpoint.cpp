#include "test.hpp"

#include "strata/models/inkling2/inkling2_checkpoint.hpp"

#include <cstdint>

namespace strata::inkling2 {

TEST_CASE("Inkling2 pinned constants") {
    REQUIRE(kPhysicalBlocks == 24);
    REQUIRE(kLoopCoreStart == 6);
    REQUIRE(kLoopCoreEnd == 18);
}

}  // namespace strata::inkling2
