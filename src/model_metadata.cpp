#include "model_metadata.h"

#include <cctype>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>

namespace crisperwhisper::detail {
namespace {

std::string read_text_file(const std::string & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not open model metadata: " + path);
    }
    std::ostringstream contents;
    contents << input.rdbuf();
    if (!input.good() && !input.eof()) {
        throw std::runtime_error("could not read model metadata: " + path);
    }
    return contents.str();
}

std::size_t value_start(
    const std::string & json,
    const std::string & key
) {
    const std::string quoted = "\"" + key + "\"";
    const std::size_t key_position = json.find(quoted);
    if (key_position == std::string::npos) {
        return std::string::npos;
    }
    const std::size_t colon = json.find(':', key_position + quoted.size());
    if (colon == std::string::npos) {
        throw std::runtime_error(
            "model metadata key has no value: " + key
        );
    }
    std::size_t position = colon + 1;
    while (position < json.size() &&
           std::isspace(static_cast<unsigned char>(json[position]))) {
        ++position;
    }
    return position;
}

std::string json_string(
    const std::string & json,
    const std::string & key,
    bool required = true
) {
    const std::size_t start = value_start(json, key);
    if (start == std::string::npos) {
        if (required) {
            throw std::runtime_error(
                "model metadata is missing required key: " + key
            );
        }
        return {};
    }
    if (start >= json.size() || json[start] != '"') {
        throw std::runtime_error(
            "model metadata value must be a string: " + key
        );
    }
    std::string value;
    bool escaped = false;
    for (std::size_t position = start + 1;
         position < json.size();
         ++position) {
        const char current = json[position];
        if (escaped) {
            switch (current) {
            case '"': value.push_back('"'); break;
            case '\\': value.push_back('\\'); break;
            case '/': value.push_back('/'); break;
            case 'b': value.push_back('\b'); break;
            case 'f': value.push_back('\f'); break;
            case 'n': value.push_back('\n'); break;
            case 'r': value.push_back('\r'); break;
            case 't': value.push_back('\t'); break;
            default:
                throw std::runtime_error(
                    "unsupported escape in model metadata key: " + key
                );
            }
            escaped = false;
        } else if (current == '\\') {
            escaped = true;
        } else if (current == '"') {
            return value;
        } else {
            value.push_back(current);
        }
    }
    throw std::runtime_error(
        "unterminated string in model metadata key: " + key
    );
}

int json_integer(const std::string & json, const std::string & key) {
    const std::size_t start = value_start(json, key);
    if (start == std::string::npos) {
        throw std::runtime_error(
            "model metadata is missing required key: " + key
        );
    }
    std::size_t end = start;
    if (end < json.size() && json[end] == '-') {
        ++end;
    }
    while (end < json.size() &&
           std::isdigit(static_cast<unsigned char>(json[end]))) {
        ++end;
    }
    if (end == start || (end == start + 1 && json[start] == '-')) {
        throw std::runtime_error(
            "model metadata value must be an integer: " + key
        );
    }
    return std::stoi(json.substr(start, end - start));
}

std::string json_array(
    const std::string & json,
    const std::string & key,
    bool & present
) {
    const std::size_t start = value_start(json, key);
    if (start == std::string::npos) {
        present = false;
        return {};
    }
    present = true;
    if (start >= json.size() || json[start] != '[') {
        throw std::runtime_error(
            "model metadata value must be an array: " + key
        );
    }
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (std::size_t position = start;
         position < json.size();
         ++position) {
        const char current = json[position];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (current == '\\') {
                escaped = true;
            } else if (current == '"') {
                in_string = false;
            }
            continue;
        }
        if (current == '"') {
            in_string = true;
        } else if (current == '[') {
            ++depth;
        } else if (current == ']') {
            --depth;
            if (depth == 0) {
                return json.substr(start, position - start + 1);
            }
        }
    }
    throw std::runtime_error(
        "unterminated array in model metadata key: " + key
    );
}

std::vector<AlignmentHead> parse_alignment_heads(
    const std::string & array
) {
    const std::regex pair_pattern(
        R"(\[\s*(-?[0-9]+)\s*,\s*(-?[0-9]+)\s*\])"
    );
    std::vector<AlignmentHead> result;
    std::set<std::pair<int, int>> unique;
    for (std::sregex_iterator iterator(
             array.begin(), array.end(), pair_pattern
         ), end;
         iterator != end;
         ++iterator) {
        const int layer = std::stoi((*iterator)[1].str());
        const int head = std::stoi((*iterator)[2].str());
        if (layer < 0 || head < 0) {
            throw std::runtime_error(
                "model metadata alignment heads cannot be negative"
            );
        }
        if (!unique.emplace(layer, head).second) {
            throw std::runtime_error(
                "model metadata contains a duplicate alignment head"
            );
        }
        result.push_back({layer, head});
    }
    if (result.empty()) {
        throw std::runtime_error(
            "model metadata alignment_heads must contain at least one pair"
        );
    }
    return result;
}

std::vector<int> parse_integer_array(const std::string & array) {
    const std::regex integer_pattern(R"(-?[0-9]+)");
    std::vector<int> result;
    std::set<int> unique;
    for (std::sregex_iterator iterator(
             array.begin(), array.end(), integer_pattern
         ), end;
         iterator != end;
         ++iterator) {
        const int value = std::stoi(iterator->str());
        if (value < 0) {
            throw std::runtime_error(
                "model metadata suppress_tokens cannot be negative"
            );
        }
        if (!unique.insert(value).second) {
            throw std::runtime_error(
                "model metadata contains a duplicate suppress token"
            );
        }
        result.push_back(value);
    }
    return result;
}

} // namespace

std::string default_model_metadata_path(const std::string & model_path) {
    return model_path + ".metadata.json";
}

std::optional<ModelMetadata> load_model_metadata(
    const std::string & model_path,
    const std::string & metadata_path
) {
    const bool explicit_path = !metadata_path.empty();
    const std::string path = explicit_path
        ? metadata_path
        : default_model_metadata_path(model_path);

    std::ifstream probe(path, std::ios::binary);
    if (!probe) {
        if (explicit_path) {
            throw std::runtime_error(
                "explicit model metadata file does not exist: " + path
            );
        }
        return std::nullopt;
    }
    probe.close();

    const std::string json = read_text_file(path);
    const std::string format = json_string(json, "format");
    if (format != "crisperwhisper.cpp-model-metadata") {
        throw std::runtime_error(
            "unsupported model metadata format in " + path
        );
    }

    ModelMetadata metadata;
    metadata.format_version = json_integer(json, "format_version");
    if (metadata.format_version != 1) {
        throw std::runtime_error(
            "unsupported model metadata version " +
            std::to_string(metadata.format_version) + " in " + path
        );
    }
    metadata.source_model = json_string(json, "source_model");
    metadata.source_revision = json_string(json, "source_revision");
    metadata.conversion_type = json_string(
        json, "conversion_type", false
    );

    bool heads_present = false;
    const std::string heads = json_array(
        json, "alignment_heads", heads_present
    );
    metadata.has_alignment_heads = heads_present;
    if (heads_present) {
        metadata.alignment_heads = parse_alignment_heads(heads);
    }

    bool suppression_present = false;
    const std::string suppression = json_array(
        json, "suppress_tokens", suppression_present
    );
    metadata.has_suppress_tokens = suppression_present;
    if (suppression_present) {
        metadata.suppress_tokens = parse_integer_array(suppression);
    }
    return metadata;
}

} // namespace crisperwhisper::detail
