# QEmac: QEngine on an Intel Mac with an RTX 3090

This guide covers what QEmac adds to QEngine: building the Qwen4-35B-A3B engine for macOS, running it on one RTX 3090
through [intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda), the settings that matter there, the measured speed,
and the changes that made it work. Everything else about the engine is in QEngine's own documentation
([model page](models/qwen4-35b-a3b.md), [advanced settings](advanced.md)).

## Requirements

- **Machine:** an Intel Mac or Hackintosh (x86_64), macOS 15 (tested) with an NVIDIA RTX 3090 (Ampere, `sm_86`).
  The build compiles device code for `sm_86` only. Apple Silicon is not supported.
- **Driver:** intel-mac-cuda's kernel extension and its firmware server `tinygpu-fw-server` 1.4.1 or later, installed
  from its driver kit (0.2.1 or later). Start the server with **`--client-dma-mib 2560`** (its LaunchAgent's
  arguments): QEngine pins up to about 2.4 GB of host memory (embedding, output-head rows, DFlash2 codebooks). With
  1536, the two-stage INT4 output head is refused and the engine uses its INT8 head, about 0.6 ms slower a token.
- **Host RAM:** 64 GB recommended. Drafted decode reads rows of the 20.8 GB n-gram table from host memory every step
  (see below).
- **Build tools:** Docker Desktop (nvcc runs in the `nvidia/cuda:13.0.3-devel-ubuntu24.04` image, without network),
  Xcode's command-line tools, and an LLVM 20 toolchain with `clang`, `clang++` and `lib/libLLVMDemangle.a` (default
  location: `toolchain/llvm` next to this checkout; `MACUDA_CLANG` points `build.sh` at another `clang++`).
- **Model:** checkpoint A, [bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine),
  with the DFlash2 drafter in its `dflash2/` folder
  (`hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir <model dir>/dflash2`). Other checkpoints have not been
  tried on macOS.

## Build

From the repository root:

~~~sh
tools/macuda/build_shim.sh      # once: CUDA headers (from the Docker image) and the shim libraries
tools/macuda/devbuild.sh        # device code: nvcc in Docker, sm_86 fatbins in /tmp/qengine-nvcc/out
tools/macuda/build.sh           # host code and link: build-macuda/flash_run_q35, build-macuda/libqflash_q35.dylib
~~~

`devbuild.sh` copies the sources to `/tmp/qengine-nvcc` first, because Docker Desktop may not be allowed to mount
folders under `~/Documents`. Run it again after changing any `.cu` file; `build.sh` alone is enough after host-only
changes. `QE_JOBS` sets the number of parallel compiles (default 6).

## Run

`flash_run_q35` is QEngine's command-line runner on token ids (`--ids @file` holds them separated by spaces). It needs
the firmware server's socket in its environment.

Without drafting (about 181 tok/s):

~~~sh
env TINYNV_FW_SERVER=1 TINYNV_SOCKET=/tmp/tinygpu-fw.sock \
    FLASH_HCL2=0 TINYNV_SHORT_FIRST_CHAIN=32 TINYNV_GRAPH_RESIDENT=1 \
  build-macuda/flash_run_q35 --model /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine \
    --ids @prompt.ids --gen 1024 --ctx 8192 --dev 0 --k 0
~~~

With drafting (DFlash2 by default, the MTP head where DFlash2 drafts are accepted less): add the n-gram settings and
`--k 3`:

~~~sh
env TINYNV_FW_SERVER=1 TINYNV_SOCKET=/tmp/tinygpu-fw.sock \
    FLASH_HCL2=0 TINYNV_SHORT_FIRST_CHAIN=32 TINYNV_GRAPH_RESIDENT=1 \
    FLASH_NGRAM_PIN=0 FLASH_NGRAM_RAM=1 \
  build-macuda/flash_run_q35 --model /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine \
    --ids @prompt.ids --gen 1024 --ctx 8192 --dev 0 --k 3
~~~

The first test on a new machine is best run with the card's temperature and power in view
(`tinygpu-fw-server --status`), one job at a time.

### Settings

| setting | value | why |
|---|---|---|
| `TINYNV_FW_SERVER`, `TINYNV_SOCKET` | `1`, `/tmp/tinygpu-fw.sock` | the shim reaches the card through the firmware server's socket |
| `TINYNV_GRAPH_RESIDENT` | `1` | the driver records each CUDA graph once and replays a whole decode step as one batch: 5.89 → 5.5 ms a token |
| `TINYNV_SHORT_FIRST_CHAIN` | `32` | a short first chain of launches takes the descriptor upload off the token's critical path |
| `FLASH_HCL2` | `0` | QEngine's side-stream L2 prefetch overlaps the main stream on Linux; the shim runs all streams in one queue, where it only adds time |
| `FLASH_NGRAM_PIN` | `0` (drafting) | the GPU posts the n-gram row ids to a small mapped buffer and a host thread copies the rows, so the 20.8 GB table is not pinned (the server's pinned quota is a few GB) |
| `FLASH_NGRAM_RAM` | `1` (drafting) | QEmac addition: the table is read once into ordinary host memory (about 19 s, 20.8 GB of RAM) so each step's rows are memory reads; through the file mapping, every new row is a page fault, which on exFAT (FSKit) took 2.7-4.5 ms of each step |
| `QE_COLL_TIMEOUT_MS` | default 20000 | QEngine's in-kernel wait limit; a lower value (5000) stops a stuck run sooner while testing |

## Speed

One RTX 3090 (PCIe), QEngine 1.7.4 with the QEmac changes, checkpoint A, a 30-token code prompt, greedy, 1,024
generated tokens, December 7, 2026:

| decode | QEmac on macOS | QEngine on Linux (its docs, one card, checkpoint A) |
|---|---:|---:|
| without drafting | 5.5 ms a token, about **181 tok/s** | 195.6 / 195.3 tok/s (narrative / code) |
| with drafting (DFlash2 / MTP, `--k 3`) | 9.3 ms a step, 3.42 tokens a step, **369.6 tok/s** | 304.6 / 452.4 tok/s (narrative / code) |

The Linux figures come from QEngine's server benchmark (sampled, its own prompts), so the drafted rows are not a
like-for-like comparison: speed with drafting depends on how many drafts the text accepts.

Drafted output matches the undrafted run for the first 193 tokens and then differs at a near-tie: batched verification
computes the logits in a different order than one-row decode. Verification itself is unchanged, so the output
distribution is the same, as on Linux.

How the undrafted speed got from 9.8 to 5.5 ms a token, in order (tokens identical in every run):

| change | ms a token |
|---|---:|
| first working run | 9.80 |
| `cudaStreamWaitEvent` no longer drains the GPU from the host (about 240 times a token) | 6.68 |
| `cudaEventRecord` lazy: no flush | 6.38 |
| `FLASH_HCL2=0` | 6.19 |
| `TINYNV_SHORT_FIRST_CHAIN=32` | 6.07 |
| two-stage INT4 output head (pinned quota 2560 MiB, mapped host pointer fix) | 5.92 |
| multi-stream CUDA graphs | 5.89 |
| resident graph replay | 5.48-5.52 |

## What QEmac changes

In this repository:

- **Mapped host memory without unified addressing.** The shim gives mapped host memory a GPU address of its own, so
  code that passed the host pointer to a kernel (the two-stage head's rescore rows) now asks
  `cudaHostGetDevicePointer` for it (`src/flash/flash.cu`, `flash.h`).
- **AppleDouble files.** Model folders on exFAT carry `._*` files beside every file; the loader skips them
  (`src/flash/flash_capi.cpp`).
- **`FLASH_NGRAM_RAM`** (`src/flash/flash_main.cpp`), above.
- **`FLASH_STEP_TIMES=<file>`** (`flash_main.cpp`): each decode step's host-timed ms, in order.
- **The macOS build** (`tools/macuda/`): `devbuild.sh` (nvcc in Docker), `hostcc.sh` and `compile1.sh` (clang
  host-only with the fatbin embedded), `build.sh` (link) and `build_shim.sh`. `macuda_compat.c` (from PolyStrata-mc)
  and `qe_shim_extra.c` add the CUDA runtime and driver calls the shim lacks (`cudaPointerGetAttributes` reports the
  GPU address of mapped memory), and `qe_macuda_compat.h` declares the cache intrinsics clang's host pass needs.

In the vendored shim ([third_party/intel-mac-cuda](../third_party/intel-mac-cuda/README.md), committed to
intel-mac-cuda first):

- **Events that do not drain the GPU.** `cudaStreamWaitEvent` on the one in-order queue needs no host wait, and
  `cudaEventRecord` takes the value of the chain being built instead of flushing it.
- **Multi-stream graph capture.** A stream that waits on an event recorded inside a capture joins it; its work is
  recorded in issue order (the order the single queue runs it in).
- **Resident replay with copies.** Copies before the first launch and after the last run around the resident token;
  zero-fills and device-to-device copies between launches run inside it as copy kernels. A zero buffer that a recorded
  token copies from is never freed (freeing it hung drafted decode once a later graph needed a larger fill).
- **Module loading.** Kernel-less cubins load (their globals as buffers), anonymous-namespace `__device__` variables
  are matched by demangled name, and `cudaGraphSetConditional` relocations resolve to 0.

## Limits

- One card, `sm_86`, the Qwen4-35B-A3B engine (`flash_run_q35`, `libqflash_q35.dylib`). QEngine's Python server and
  its other model engines have not been built or tried on macOS.
- All CUDA streams run in one queue, so work QEngine overlaps across streams on Linux runs one after another here.
  That is most of the remaining 0.4 ms a token to Linux.
- CUDA graphs with conditional nodes are not supported by the shim.
- Pinning the whole n-gram table (`FLASH_NGRAM_PIN=1`) would need a pinned quota above 22 GB; the staged rows cost
  about 0.2 ms a step instead.
