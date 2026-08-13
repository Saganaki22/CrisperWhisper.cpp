## CrisperWhisper.cpp v1.2.0

This release refreshes every public CrisperWhisper checkpoint, makes model
conversion revision-aware, fixes the reproduced repeated-speech long-form seam
with selectable LCS stitching, and expands the CUDA package to every CUDA 13
architecture from SM 86 through SM 121.

### Models and conversion

- Refreshed and native-tested Small (`57750c4`), Medium (`cc01b03`), Turbo
  (`831f87e`), and Large (`f4334f6`) from immutable upstream Hugging Face
  revisions.
- Conversion now writes `MODEL.bin.metadata.json` atomically beside each GGML
  file. The sidecar records the source model, exact revision, alignment heads,
  and generation suppression list.
- The runtime discovers the sidecar automatically. Legacy July 2026 GGML files
  still load through the original built-in checkpoint settings.
- All four refreshed models passed native CPU transcription and supervised
  word-timestamp validation on the bundled JFK sample.

Model weights remain separate from GitHub release ZIPs. Download the GGML file
and its matching metadata sidecar from
[drbaph/CrisperWhisper2.0-GGML](https://huggingface.co/drbaph/CrisperWhisper2.0-GGML).

### Long-form and timestamps

- Added `--longform-strategy continuation|chunked-lcs|token-lcs`.
- Ported upstream's independent word-LCS and Hugging Face-style token-LCS
  stitching, including supervised timestamp provenance.
- `chunked-lcs` fixes the reproduced repeated-speech seam: the 55-second,
  five-copy JFK regression returns all 110 words across two chunks, with zero
  invalid timestamps and zero adjacent overlaps.
- JSON chunk output reports the selected strategy and word-LCS seam details.

`continuation` remains the default because it follows CrisperWhisper's trained
context objective. Use `chunked-lcs` when repeated or highly similar speech
appears near a 30-second boundary.

### CUDA and CPU packages

- Windows and Linux CUDA packages are built with CUDA 13.0.2 and contain
  native device code for SM 86, 87, 88, 89, 90, 100, 103, 110, 120, and 121.
- Verified locally that the Windows binary contains all ten targets and runs
  CUDA inference with Flash Attention on an RTX 5090.
- CUDA packages retain an AVX2 CPU fallback and bundle their CUDA 13 runtime,
  cuBLAS, cuBLASLt, and nvJitLink user-space libraries.
- Prebuilt CUDA packages require NVIDIA driver 580 or newer. They do not
  require the CUDA Toolkit, Docker, or virtualization.
- CPU portable/AVX2 Windows and Linux x64 packages remain available.
- Linux ARM64 CPU portable remains built on Ubuntu 22.04 and compatible with
  GLIBC 2.35 systems such as the validated Orange Pi 5 Pro.

### Native ZIPs

- `crisperwhisper-v1.2.0-windows-x64-cuda-sm86-sm121.zip`
- `crisperwhisper-v1.2.0-linux-x64-cuda-sm86-sm121.zip`
- `crisperwhisper-v1.2.0-windows-x64-cpu-portable.zip`
- `crisperwhisper-v1.2.0-windows-x64-cpu-avx2.zip`
- `crisperwhisper-v1.2.0-linux-x64-cpu-portable.zip`
- `crisperwhisper-v1.2.0-linux-x64-cpu-avx2.zip`
- `crisperwhisper-v1.2.0-linux-arm64-cpu-portable.zip`

### RTX 5090 benchmark

Against the current upstream Python/Transformers implementation with the
refreshed Large FP16 model, native C++ measured 6.03x cold, 3.55x warm on the
11-second JFK sample, and 4.20x on the synthetic 55-second workload. That is
approximately 503%, 255%, and 320% faster respectively by
`(Python / native - 1) × 100`. See `BENCHMARKS.md` for methodology and caveats.

### License

The code in this repository is MIT licensed. CrisperWhisper models,
configuration, tokenizers, parameters, and model outputs remain governed by
their own
[Nyra Health Non-Commercial Research License](https://huggingface.co/nyralabs/CrisperWhisper2.0_large/blob/main/LICENSE.md).
Gated Pro models require their applicable commercial license and access
approval.
