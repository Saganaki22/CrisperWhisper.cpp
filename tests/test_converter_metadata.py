import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "convert_hf_to_ggml",
    ROOT / "tools" / "convert_hf_to_ggml.py",
)
CONVERTER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(CONVERTER)


class ConverterMetadataTests(unittest.TestCase):
    def test_writes_revision_aware_sidecar(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "generation_config.json").write_text(
                json.dumps(
                    {
                        "alignment_heads": [[8, 8], [9, 16]],
                        "suppress_tokens": [1, 2, 50362],
                    }
                ),
                encoding="utf-8",
            )
            model = directory / "model.bin"
            destination = CONVERTER.write_model_metadata(
                model_dir=directory,
                output_path=model,
                source_model="nyralabs/CrisperWhisper2.0_large",
                source_revision=(
                    "f4334f6e8193f2691212d49b20fa12d370e13896"
                ),
                output_dtype="f16",
            )
            self.assertEqual(
                destination,
                Path(str(model) + ".metadata.json"),
            )
            metadata = json.loads(destination.read_text(encoding="utf-8"))
            self.assertEqual(metadata["format_version"], 1)
            self.assertEqual(metadata["alignment_heads"][-1], [9, 16])
            self.assertEqual(
                metadata["source_revision"],
                "f4334f6e8193f2691212d49b20fa12d370e13896",
            )


if __name__ == "__main__":
    unittest.main()
