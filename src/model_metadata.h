#pragma once

#include <optional>
#include <string>
#include <vector>

namespace crisperwhisper::detail {

struct AlignmentHead {
    int layer = 0;
    int head = 0;
};

struct ModelMetadata {
    int format_version = 0;
    std::string source_model;
    std::string source_revision;
    std::string conversion_type;
    std::vector<AlignmentHead> alignment_heads;
    std::vector<int> suppress_tokens;
    bool has_alignment_heads = false;
    bool has_suppress_tokens = false;
};

std::string default_model_metadata_path(const std::string & model_path);

// An empty metadata_path enables automatic discovery at
// "<model path>.metadata.json". A non-empty path is explicit and therefore
// must exist and contain valid metadata.
std::optional<ModelMetadata> load_model_metadata(
    const std::string & model_path,
    const std::string & metadata_path = {}
);

} // namespace crisperwhisper::detail
