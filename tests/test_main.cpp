#include "test.hpp"

#include <string_view>

// An optional single argument keeps only the cases whose name contains it, so a
// single subsystem can be run without the whole suite:
//   strata-tests "Inkling2 batching"
int main(int argc, char** argv) {
    const std::string_view filter = argc > 1 ? std::string_view(argv[1]) : std::string_view{};
    int failures = 0;
    std::size_t skipped = 0U;
    std::size_t ran = 0U;
    for (const auto& test : strata::test::registry()) {
        if (!filter.empty() && test.name.find(filter) == std::string_view::npos) continue;
        ++ran;
        try {
            test.function();
            std::cout << "PASS " << test.name << '\n';
        } catch (const strata::test::Skip& skip) {
            ++skipped;
            std::cout << "SKIP " << test.name << ": " << skip.what() << '\n';
        } catch (const std::exception& error) {
            ++failures;
            const std::string_view what = error.what();
            std::cerr << "FAIL " << test.name << ": "
                      << (what.empty() ? "<no message: a failing call did not set one>" : what) << '\n';
        } catch (...) {
            ++failures;
            std::cerr << "FAIL " << test.name << ": unknown exception\n";
        }
    }
    std::cout << ran - static_cast<std::size_t>(failures) - skipped << '/' << ran
              << " tests passed, " << skipped << " skipped"
              << (filter.empty() ? "" : " (filtered)") << '\n';
    return failures == 0 ? 0 : 1;
}
