#!/usr/bin/env python3
"""Regenerate src/models/common/flint_unicode.hpp.

The Flint pre-tokenizer names Unicode categories directly: `\\p{P}`/`\\p{S}` in
its punctuation alternative, and Lu|Lt|Lm|Lo|M / Ll|Lm|Lo|M in its two letter
alternatives. The shared rune classifier treats an unknown non-ASCII codepoint
as a letter, and the shared Laguna/Inkling tables were generated from Unicode
15.0.0, while the tokenizer reference (Rust `tokenizers` 0.22.2) uses Unicode
16.0.0. This emits:

  * the exact P/S ranges;
  * the letters, numbers, upper-class and lower-class codepoints that Unicode
    16 defines but the shared tables do not, so Flint can supplement them
    without changing Laguna or Inkling behavior.

Usage: python3 scripts/generate_flint_unicode.py
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "src/models/common/flint_unicode.hpp"
LAGUNA = ROOT / "src/models/laguna/laguna_unicode.hpp"
INKLING = ROOT / "src/models/inkling/inkling_unicode.hpp"

# Unicode White_Space: `\s` in the reference regex is this property, not
# Python's str.isspace() (which also accepts 0x1C..0x1F).
WHITE_SPACE = frozenset(
    [0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680,
     0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
    + list(range(0x2000, 0x200B))
)


def parse_ranges(path: Path, name: str) -> list[tuple[int, int]]:
    text = path.read_text(encoding="utf-8")
    match = re.search(name + r"\{*\{(.*?)\}\};", text, re.S)
    if match is None:
        raise SystemExit(f"{path}: table {name} not found")
    return [(int(begin, 16), int(end, 16))
            for begin, end in re.findall(
                r"\{0x([0-9A-Fa-f]+)U,\s*0x([0-9A-Fa-f]+)U\}", match.group(1))]


def in_ranges(ranges: list[tuple[int, int]], codepoint: int) -> bool:
    low, high = 0, len(ranges)
    while low < high:
        middle = (low + high) // 2
        if codepoint < ranges[middle][0]:
            high = middle
        elif codepoint > ranges[middle][1]:
            low = middle + 1
        else:
            return True
    return False


def ranges(predicate) -> list[tuple[int, int]]:
    output: list[tuple[int, int]] = []
    start: int | None = None
    for codepoint in range(0x110000):
        found = (not 0xD800 <= codepoint <= 0xDFFF) and predicate(codepoint)
        if found:
            if start is None:
                start = codepoint
        elif start is not None:
            output.append((start, codepoint - 1))
            start = None
    if start is not None:
        output.append((start, 0x10FFFF))
    return output


def category(codepoint: int) -> str:
    return unicodedata.category(chr(codepoint))


def upper_class(codepoint: int) -> bool:
    return category(codepoint) in ("Lu", "Lt", "Lm", "Lo") or \
        category(codepoint).startswith("M")


def lower_class(codepoint: int) -> bool:
    return category(codepoint) in ("Ll", "Lm", "Lo") or \
        category(codepoint).startswith("M")


def emit_array(lines: list[str], name: str,
               table: list[tuple[int, int]]) -> None:
    lines.append(f"inline constexpr std::array<CodepointRange, {len(table)}> "
                 f"{name}{{{{")
    row: list[str] = []
    for begin, end in table:
        row.append(f"{{0x{begin:04X}U, 0x{end:04X}U}},")
        if len(row) == 4:
            lines.append("    " + " ".join(row))
            row = []
    if row:
        lines.append("    " + " ".join(row))
    lines += ["}};", "",
              f"static_assert(ranges_are_ordered({name}));", ""]


def main() -> None:
    laguna_letter = parse_ranges(LAGUNA, "kLagunaLetterRanges")
    laguna_number = parse_ranges(LAGUNA, "kLagunaNumberRanges")
    inkling_upper = parse_ranges(INKLING, "kInklingUpperRanges")
    inkling_lower = parse_ranges(INKLING, "kInklingLowerRanges")

    punctuation_or_symbol = ranges(
        lambda codepoint: category(codepoint)[0] in "PS")
    letter_additions = ranges(
        lambda codepoint: category(codepoint)[0] == "L" and
        not in_ranges(laguna_letter, codepoint))
    number_additions = ranges(
        lambda codepoint: category(codepoint)[0] == "N" and
        not in_ranges(laguna_number, codepoint))
    upper_additions = ranges(
        lambda codepoint: upper_class(codepoint) and
        not in_ranges(inkling_upper, codepoint))
    lower_additions = ranges(
        lambda codepoint: lower_class(codepoint) and
        not in_ranges(inkling_lower, codepoint))
    # The whitespace table is complete for Unicode 16; assert that here rather
    # than shipping a supplement that would never be consulted.
    laguna_space = parse_ranges(LAGUNA, "kLagunaSpaceRanges")
    for codepoint in range(0x110000):
        if (codepoint in WHITE_SPACE) != in_ranges(laguna_space, codepoint):
            raise SystemExit(
                f"shared space table disagrees with Unicode White_Space at "
                f"U+{codepoint:04X}; regenerate laguna_unicode.hpp")

    lines = [
        "#pragma once",
        "",
        "// Generated from Unicode category data by",
        "// scripts/generate_flint_unicode.py. Do not edit by hand.",
        "//",
        "// The Flint pre-tokenizer tests `\\p{P}`/`\\p{S}` and the two case",
        "// classes directly. The shared heuristic classifier treats unknown",
        "// non-ASCII as a letter, the shared Laguna/Inkling tables are Unicode",
        "// 15.0.0, and the tokenizer reference (Rust tokenizers 0.22.2) is",
        "// Unicode 16.0.0. The arrays below are the P/S class in full and only",
        "// the Unicode 16 additions the shared tables lack, so Flint can be",
        "// exact without changing Laguna or Inkling behavior.",
        "",
        '#include "../laguna/laguna_unicode.hpp"',
        '#include "../inkling/inkling_unicode.hpp"',
        "",
        "#include <array>",
        "#include <cstdint>",
        "",
        "namespace strata::detail {",
        "",
    ]
    emit_array(lines, "kFlintPunctuationOrSymbolRanges", punctuation_or_symbol)
    emit_array(lines, "kFlintLetterAdditions", letter_additions)
    emit_array(lines, "kFlintNumberAdditions", number_additions)
    emit_array(lines, "kFlintUpperAdditions", upper_additions)
    emit_array(lines, "kFlintLowerAdditions", lower_additions)
    lines += [
        "[[nodiscard]] constexpr bool flint_punctuation_or_symbol(",
        "    std::uint32_t codepoint) noexcept {",
        "    return in_ranges(kFlintPunctuationOrSymbolRanges, codepoint);",
        "}",
        "",
        "// `\\p{L}` plus the Unicode 16 letters the shared table predates.",
        "[[nodiscard]] constexpr bool flint_letter(std::uint32_t codepoint) noexcept {",
        "    return laguna_letter(codepoint) ||",
        "           in_ranges(kFlintLetterAdditions, codepoint);",
        "}",
        "",
        "// `\\p{N}` plus the Unicode 16 digits the shared table predates.",
        "[[nodiscard]] constexpr bool flint_number(std::uint32_t codepoint) noexcept {",
        "    return laguna_number(codepoint) ||",
        "           in_ranges(kFlintNumberAdditions, codepoint);",
        "}",
        "",
        "// `Lu|Lt|Lm|Lo|M` plus the Unicode 16 additions.",
        "[[nodiscard]] constexpr bool flint_upper(std::uint32_t codepoint) noexcept {",
        "    return inkling_upper_letter(codepoint) ||",
        "           in_ranges(kFlintUpperAdditions, codepoint);",
        "}",
        "",
        "// `Ll|Lm|Lo|M` plus the Unicode 16 additions.",
        "[[nodiscard]] constexpr bool flint_lower(std::uint32_t codepoint) noexcept {",
        "    return inkling_lower_letter(codepoint) ||",
        "           in_ranges(kFlintLowerAdditions, codepoint);",
        "}",
        "",
        "}  // namespace strata::detail",
        "",
    ]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
