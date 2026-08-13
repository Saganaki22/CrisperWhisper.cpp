#include "model_metadata.h"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

int main() {
    namespace fs = std::filesystem;
    using crisperwhisper::detail::default_model_metadata_path;
    using crisperwhisper::detail::load_model_metadata;

    const fs::path directory = fs::temp_directory_path() /
        "crisperwhisper-cpp-model-metadata-test";
    fs::create_directories(directory);
    const fs::path model = directory / "model.bin";
    const fs::path metadata_path(
        default_model_metadata_path(model.string())
    );

    {
        std::ofstream output(metadata_path, std::ios::binary);
        output << R"({
  "format": "crisperwhisper.cpp-model-metadata",
  "format_version": 1,
  "source_model": "nyralabs/CrisperWhisper2.0_large",
  "source_revision": "f4334f6e8193f2691212d49b20fa12d370e13896",
  "conversion_type": "f16",
  "alignment_heads": [[8, 8], [9, 16]],
  "suppress_tokens": [1, 2, 50362]
})";
    }

    const auto metadata = load_model_metadata(model.string());
    assert(metadata.has_value());
    assert(metadata->format_version == 1);
    assert(
        metadata->source_model ==
        "nyralabs/CrisperWhisper2.0_large"
    );
    assert(
        metadata->source_revision ==
        "f4334f6e8193f2691212d49b20fa12d370e13896"
    );
    assert(metadata->conversion_type == "f16");
    assert(metadata->has_alignment_heads);
    assert(metadata->alignment_heads.size() == 2);
    assert(metadata->alignment_heads[1].layer == 9);
    assert(metadata->alignment_heads[1].head == 16);
    assert(metadata->has_suppress_tokens);
    assert(metadata->suppress_tokens.size() == 3);

    fs::remove(metadata_path);
    assert(!load_model_metadata(model.string()).has_value());

    bool explicit_missing_failed = false;
    try {
        (void)load_model_metadata(
            model.string(), metadata_path.string()
        );
    } catch (const std::runtime_error &) {
        explicit_missing_failed = true;
    }
    assert(explicit_missing_failed);

    fs::remove(directory);
    return 0;
}
