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

## Long-context benchmark

The standard setup is the 215K context above, with the firmware server at `--client-dma-mib 2560`. Longer contexts
run too: the KV cache then pushes some experts out of VRAM into pinned host memory. For this test the server ran with
`--client-dma-mib 16384`. Same command and settings, drafting on (`--k 3`), 512 generated tokens, prompts of
non-repeating QEmac source and docs:

| context | prompt | experts in host memory | prefill | drafted decode | step median / p90 |
|---|---:|---:|---:|---:|---:|
| 215K (`--ctx 220160`) | 190K tokens | none | 25.5 s | **327 tok/s** | |
| 512K (`--ctx 524288`) | 500K tokens | 4.33 GB | 115 s | **78.8 tok/s** | 25.5 / 97 ms |
| 1M (`--ctx 1048576`) | 1.04M tokens | 11.58 GB | 455 s | **35.7 tok/s** | 99 / 169 ms |

Decode at 512K and 1M is bounded by fetching cold experts over PCIe (about 213 and 1,570 expert groups a step), not
by attention; drafting still takes about 4 tokens a step. Both runs were clean (no faults, peak 74 °C). The firmware
server keeps the pinned memory after the run ends, so restart it, or go back to 2560, afterwards.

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

The OpenAI- and Anthropic-compatible server, with images encoded on the Mac's GPU through Metal
([details](docs/macos.md#server)):

~~~sh
python3.10 -m venv .venv && .venv/bin/pip install -r requirements-macos.txt
tools/macuda/serve.sh 8080 --model /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine \
    --vision 1 --vision-device metal --vision-mmproj /path/to/Qwen4-35B-A3B.mmproj.gguf
~~~

For ToshLLM, `tools/macuda/qemac-llama-server-mc` takes a llama-server command line (`-m <model folder> --mmproj
--host --port -c`) and reads everything else from a config file ([details](docs/macos.md#a-llama-server-command-line-toshllm)).
`tools/macuda/qemac-make-pointer <model folder>` writes a small pointer GGUF into the folder, so ToshLLM's library,
which lists GGUF files, can offer the QEngine model ([details](docs/macos.md#a-pointer-gguf-for-toshllms-library)).
`tools/macuda_release/package.sh VERSION` packs the build into a zip with an installer (`sh install.sh`), which sets
up its own Python environment ([details](docs/macos.md#a-release-to-install)).

## Create a pointer GGUF (ToshLLM)

ToshLLM's library lists `.gguf` files, and a QEngine model is a folder of safetensors files. A pointer is a small GGUF
(under 1 KB, no weights) that stands for the folder, so the library can offer the model. Make one per model folder:

~~~sh
qemac-make-pointer /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine
~~~

The release installs the tool as `~/.local/bin/qemac-make-pointer`; in a checkout it is `tools/macuda/qemac-make-pointer`.

- The pointer goes in the folder, named after it (`Qwen4-35B-A3B-INT4-DenseINT8-QEngine.gguf`), so it moves with the
  folder. `--out FILE` puts it elsewhere (one folder only).
- Vision: a `*mmproj*.gguf` in the folder is used on its own. For a projector that lives elsewhere, add
  `--mmproj /path/to/model.mmproj.gguf`; the tool then links it beside the pointer as `<pointer name>.mmproj.gguf`,
  which is what gives ToshLLM's library the Vision badge and the model's settings.
- Several folders can be given at once. An existing pointer is replaced only with `--force`, and a file that is not a
  pointer never is.

Then, in ToshLLM, pick the pointer in the library (it shows under the folder's name, made by QEngine) and start the
server with the engine set to Bundled: ToshLLM MC's engine launcher sees the pointer and runs the folder in QEmac.
With ToshLLM's engine set to External, point it at `qemac-llama-server-mc`, which reads pointers too. llama.cpp
cannot load a pointer. Format and details: [docs/macos.md](docs/macos.md#a-pointer-gguf-for-toshllms-library).

## Not yet

- QEngine's other model engines have not been built or tried on macOS. Its Python server runs on the Qwen4-35B-A3B
  engine, with images encoded on the Mac's GPU through Metal (see [docs/macos.md](docs/macos.md#server)).
- One card only. Other RTX generations would need the device code built for their architecture.

## Credits and license

QEngine is by Krzysztof Jagus (MIT). The CUDA shim comes from intel-mac-cuda, macuda and tinygrad (MIT). See
[NOTICE.md](NOTICE.md) and [LICENSE](LICENSE).
