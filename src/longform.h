#pragma once

#include "word_timing.h"

#include <cstddef>
#include <string>
#include <vector>

namespace crisperwhisper::detail {

struct LcsMatch {
    std::size_t start_left = 0;
    std::size_t start_right = 0;
    std::size_t length = 0;
};

struct StitchResult {
    std::size_t lcs_length = 0;
    std::string lcs_words;
};

// Longest common contiguous word subsequence, matching upstream
// CrisperWhisper's chunked_lcs strategy.
LcsMatch longest_common_contiguous_words(
    const std::vector<std::string> & left,
    const std::vector<std::string> & right
);

StitchResult stitch_words(
    std::vector<std::string> & accumulated,
    const std::vector<std::string> & next,
    double overlap_seconds
);

StitchResult stitch_aligned_words(
    std::vector<AlignedWord> & accumulated,
    const std::vector<AlignedWord> & next,
    double overlap_seconds
);

struct TokenProvenance {
    int token = -1;
    std::size_t chunk_index = 0;
    std::size_t original_index = 0;
};

// Hugging Face / upstream CrisperWhisper token-LCS suffix-prefix merge.
std::vector<TokenProvenance> merge_token_sequences(
    const std::vector<std::vector<int>> & sequences
);

} // namespace crisperwhisper::detail
