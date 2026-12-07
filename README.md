# QEmac
## Run QEngine on Intel Macs with an NVIDIA RTX 3090

**QEmac is a macOS port of [QEngine](https://github.com/bpx03/QEngine) for Intel Macs and Hackintosh systems.** It
runs QEngine's Qwen4-35B-A3B engine on an NVIDIA RTX 3090 through
[intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda), where NVIDIA no longer provides a macOS driver. It
includes the macOS build, the engine changes the port needed, and a vendored copy of intel-mac-cuda's CUDA shim with
the graph and event work that brings decode close to Linux speed.

> **Platform:** Intel Mac or Hackintosh, macOS 15 or newer, with an NVIDIA RTX 3090 (Ampere, `sm_86`). Apple Silicon
> is not supported. Verified on one RTX 3090.

QEmac is based on **QEngine 1.7.4**, upstream commit `3fe0a6b01cb8662591abeae2ae8373c5851ca6fe`.
[QEngine 1.7.4](https://github.com/bpx03/QEngine/tree/3fe0a6b01cb8662591abeae2ae8373c5851ca6fe) ·
[QEngine's README](https://github.com/bpx03/QEngine/blob/3fe0a6b01cb8662591abeae2ae8373c5851ca6fe/README.md)

For requirements, build steps, run commands, settings and implementation notes, see the
[macOS guide](docs/macos.md).

## What it does

- **Runs QEngine's Qwen4-35B-A3B engine on macOS.** `flash_run_q35` (QEngine's command-line runner) and
  `libqflash_q35.dylib` (its C API) build with clang and Docker's nvcc and link against the macuda shim instead of
  NVIDIA's CUDA runtime.
- **Decodes at about 181 tok/s without drafting,** against about 195 tok/s on Linux on the same card. The shim records
  each decode step as a CUDA graph, across QEngine's streams, and replays it as one batch.
- **Drafts with DFlash2 and the MTP head: 369.6 tok/s** on a code prompt (1,024 tokens, 3.42 tokens a step), with the
  20.8 GB n-gram table in ordinary host memory instead of pinned.
- **Holds a 215K-token context with drafting** (308K without), every expert in VRAM: a 190K-token prompt fills in
  25.5 s and decode then runs at 327 tok/s.

## Speed

One RTX 3090, checkpoint A
([bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine)),
a 30-token code prompt, greedy, 1,024 generated tokens:

| decode | QEmac on macOS | QEngine on Linux, one card (its docs) |
|---|---:|---:|
| without drafting | **181 tok/s** (5.5 ms a token) | 195.6 / 195.3 tok/s (narrative / code) |
| with drafting | **369.6 tok/s** (9.3 ms a step, 3.42 tokens a step) | 304.6 / 452.4 tok/s (narrative / code) |

The Linux figures come from QEngine's server benchmark with its own prompts, so the drafted rows are not a
like-for-like comparison. Prefill: 10K tokens in 1.42 s (Linux 0.95 s), 90K in 11.5 s (Linux 9.33 s). Details:
[Speed](docs/macos.md#speed), [Context](docs/macos.md#context).

## Quick start

Install intel-mac-cuda's driver kit first, with its firmware server started with `--client-dma-mib 2560`. Then, from
the repository root:

~~~sh
tools/macuda/build_shim.sh
tools/macuda/devbuild.sh
tools/macuda/build.sh

env TINYNV_FW_SERVER=1 TINYNV_SOCKET=/tmp/tinygpu-fw.sock \
    FLASH_HCL2=0 TINYNV_SHORT_FIRST_CHAIN=32 TINYNV_GRAPH_RESIDENT=1 \
    FLASH_NGRAM_PIN=0 FLASH_NGRAM_RAM=1 FLASH_MAX_SEQS=1 FLASH_GRAPH_MB=64 \
  build-macuda/flash_run_q35 --model /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine \
    --ids @prompt.ids --gen 1024 --ctx 220160 --dev 0 --k 3
~~~

`--k 0` without `FLASH_NGRAM_PIN=0` decodes without drafting, with up to `--ctx 315392`.

## Not yet

- QEngine's Python server (the OpenAI- and Anthropic-compatible API) and its other model engines have not been built
  or tried on macOS.
- One card only. Other RTX generations would need the device code built for their architecture.

## Credits and license

QEngine is by Krzysztof Jagus (MIT). The CUDA shim comes from intel-mac-cuda, macuda and tinygrad (MIT). See
[NOTICE.md](NOTICE.md) and [LICENSE](LICENSE).
