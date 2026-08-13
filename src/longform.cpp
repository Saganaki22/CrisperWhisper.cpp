#include "longform.h"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <utility>

namespace crisperwhisper::detail {
namespace {

std::string lowercase(const std::string & value) {
    std::string result = value;
    std::transform(
        result.begin(), result.end(), result.begin(),
        [](const unsigned char character) {
            return static_cast<char>(std::tolower(character));
        }
    );
    return result;
}

template <typename Item, typename WordOf>
StitchResult stitch_impl(
    std::vector<Item> & accumulated,
    const std::vector<Item> & next,
    const double overlap_seconds,
    WordOf word_of
) {
    const std::size_t estimated_overlap_words = std::max<std::size_t>(
        static_cast<std::size_t>(std::max(0.0, overlap_seconds) * 4.0),
        10
    );
    const std::size_t suffix_start =
        accumulated.size() > estimated_overlap_words
            ? accumulated.size() - estimated_overlap_words
            : 0;
    const std::size_t prefix_size =
        std::min(next.size(), estimated_overlap_words);

    std::vector<std::string> suffix;
    suffix.reserve(accumulated.size() - suffix_start);
    for (std::size_t i = suffix_start; i < accumulated.size(); ++i) {
        suffix.push_back(word_of(accumulated[i]));
    }
    std::vector<std::string> prefix;
    prefix.reserve(prefix_size);
    for (std::size_t i = 0; i < prefix_size; ++i) {
        prefix.push_back(word_of(next[i]));
    }

    const LcsMatch match = longest_common_contiguous_words(suffix, prefix);
    if (match.length == 0) {
        accumulated.insert(accumulated.end(), next.begin(), next.end());
        return {};
    }

    const std::size_t cut =
        suffix_start + match.start_left + match.length;
    accumulated.resize(cut);
    accumulated.insert(
        accumulated.end(),
        next.begin() + static_cast<std::ptrdiff_t>(
            match.start_right + match.length
        ),
        next.end()
    );

    std::ostringstream words;
    for (std::size_t i = 0; i < match.length; ++i) {
        if (i != 0) {
            words << ' ';
        }
        words << prefix[match.start_right + i];
    }
    return {match.length, words.str()};
}

} // namespace

LcsMatch longest_common_contiguous_words(
    const std::vector<std::string> & left,
    const std::vector<std::string> & right
) {
    if (left.empty() || right.empty()) {
        return {};
    }

    LcsMatch best;
    std::vector<std::size_t> previous(right.size() + 1, 0);
    for (std::size_t i = 1; i <= left.size(); ++i) {
        std::vector<std::size_t> current(right.size() + 1, 0);
        for (std::size_t j = 1; j <= right.size(); ++j) {
            if (lowercase(left[i - 1]) == lowercase(right[j - 1])) {
                current[j] = previous[j - 1] + 1;
                if (current[j] > best.length) {
                    best.length = current[j];
                    best.start_left = i - best.length;
                    best.start_right = j - best.length;
                }
            }
        }
        previous.swap(current);
    }
    return best;
}

StitchResult stitch_words(
    std::vector<std::string> & accumulated,
    const std::vector<std::string> & next,
    const double overlap_seconds
) {
    return stitch_impl(
        accumulated, next, overlap_seconds,
        [](const std::string & word) { return word; }
    );
}

StitchResult stitch_aligned_words(
    std::vector<AlignedWord> & accumulated,
    const std::vector<AlignedWord> & next,
    const double overlap_seconds
) {
    return stitch_impl(
        accumulated, next, overlap_seconds,
        [](const AlignedWord & word) { return word.word; }
    );
}

std::vector<TokenProvenance> merge_token_sequences(
    const std::vector<std::vector<int>> & sequences
) {
    if (sequences.empty()) {
        return {};
    }

    std::vector<TokenProvenance> merged;
    merged.reserve(sequences.front().size());
    for (std::size_t i = 0; i < sequences.front().size(); ++i) {
        merged.push_back({sequences.front()[i], 0, i});
    }

    for (std::size_t chunk = 1; chunk < sequences.size(); ++chunk) {
        std::vector<TokenProvenance> next;
        next.reserve(sequences[chunk].size());
        for (std::size_t i = 0; i < sequences[chunk].size(); ++i) {
            next.push_back({sequences[chunk][i], chunk, i});
        }

        std::size_t best_index = 0;
        double best_score = 0.0;
        for (std::size_t length = 1; length <= next.size(); ++length) {
            const std::size_t compared = std::min(length, merged.size());
            const std::size_t merged_start = merged.size() - compared;
            std::size_t matches = 0;
            for (std::size_t i = 0; i < compared; ++i) {
                if (merged[merged_start + i].token == next[i].token) {
                    ++matches;
                }
            }
            const double score =
                static_cast<double>(matches) /
                    static_cast<double>(length) +
                static_cast<double>(length) / 10'000.0;
            if (matches > 1 && score > best_score) {
                best_index = length;
                best_score = score;
            }
        }
        merged.insert(
            merged.end(),
            next.begin() + static_cast<std::ptrdiff_t>(best_index),
            next.end()
        );
    }
    return merged;
}

} // namespace crisperwhisper::detail
