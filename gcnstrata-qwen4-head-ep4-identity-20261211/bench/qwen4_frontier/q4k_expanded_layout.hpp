#pragma once
#include <cstddef>
#include <cstdint>

// Lossless byte-code staging only. The original Q4_K metadata remains native.
namespace strata::prefill::mmq::probe::expanded {
inline constexpr int experts = 256, rows = 1024, cols = 2048;
inline constexpr int qk = 256, blocks_per_row = cols/qk;
inline constexpr int native_block_bytes = 144, metadata_bytes = 16;
inline constexpr int packed_words = 32, code_words = 64, half_words = 32;
inline constexpr std::size_t bytes_per_expert = std::size_t(rows)*cols;
inline constexpr std::size_t layer_bytes = std::size_t(experts)*bytes_per_expert;
inline constexpr std::size_t native_gu_bytes = std::size_t(rows)*blocks_per_row*native_block_bytes;
static_assert(bytes_per_expert == 2097152 && layer_bytes == 536870912 && native_gu_bytes == 1179648);

// Four Q4 groups of 64 values: packed bytes hold low32/high32 for each group.
constexpr int low_word(int packed_word) { return 16*(packed_word/8) + packed_word%8; }
constexpr std::uint32_t low_codes(std::uint32_t word) { return word & 0x0f0f0f0fu; }
constexpr std::uint32_t high_codes(std::uint32_t word) { return (word >> 4) & 0x0f0f0f0fu; }
constexpr std::size_t stage_word(int expert, int row, int block, int word) {
    return ((std::size_t(expert)*rows + row)*blocks_per_row + block)*code_words + word;
}
constexpr std::size_t lds_word(int row, int half_word) { return std::size_t(row)*33 + half_word; }
constexpr int scale_byte(int phase, int pair) { return 4*phase + 2*pair; }
constexpr int source_packed_word(int code_word) { return (code_word/16)*8 + code_word%8; }
constexpr int source_nibble_shift(int code_word) { return ((code_word%16)/8)*4; }
constexpr std::uint32_t code_word_from_packed(std::uint32_t word, int code_word) {
    return (word >> source_nibble_shift(code_word)) & 0x0f0f0f0fu;
}
} // namespace strata::prefill::mmq::probe::expanded
