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
- **Host RAM:** 64 GB recommended. Prefill and drafted decode read rows of the 20.8 GB n-gram table from host memory
  (see `FLASH_NGRAM_RAM` below).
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

The recommended setup drafts (DFlash2 by default, the MTP head where DFlash2 drafts are accepted less) with a
215K-token context, the largest that keeps every expert in VRAM with drafting on (see [Context](#context)):

~~~sh
env TINYNV_FW_SERVER=1 TINYNV_SOCKET=/tmp/tinygpu-fw.sock \
    FLASH_HCL2=0 TINYNV_SHORT_FIRST_CHAIN=32 TINYNV_GRAPH_RESIDENT=1 \
    FLASH_NGRAM_PIN=0 FLASH_NGRAM_RAM=1 FLASH_MAX_SEQS=1 FLASH_GRAPH_MB=64 \
  build-macuda/flash_run_q35 --model /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine \
    --ids @prompt.ids --gen 1024 --ctx 220160 --dev 0 --k 3
~~~

Without drafting: `--k 0` without `FLASH_NGRAM_PIN=0`; up to `--ctx 315392` (308K) then fits (about 181 tok/s at
short context).

The first test on a new machine is best run with the card's temperature and power in view
(`tinygpu-fw-server --status`), one job at a time.

### Settings

| setting | value | why |
|---|---|---|
| `TINYNV_FW_SERVER`, `TINYNV_SOCKET` | `1`, `/tmp/tinygpu-fw.sock` | the shim reaches the card through the firmware server's socket |
| `TINYNV_GRAPH_RESIDENT` | `1` | the driver records each CUDA graph once and replays a whole decode step as one batch: 5.89 → 5.5 ms a token |
| `TINYNV_SHORT_FIRST_CHAIN` | `32` | a short first chain of launches takes the descriptor upload off the token's critical path |
| `FLASH_HCL2` | `0` | QEngine's side-stream L2 prefetch overlaps the main stream on Linux; the shim runs all streams in one queue, where it only adds time |
| `FLASH_MAX_SEQS` | `1` | one conversation slot instead of 16: the 15 spare slots' recurrent state (about 117 MB each) is VRAM the context can use; `flash_run` serves one conversation |
| `FLASH_GRAPH_MB` | `64` | VRAM kept for cached CUDA graphs (default 256 MB); the decode graphs use about 10 MB |
| `FLASH_NGRAM_PIN` | `0` (drafting) | the GPU posts the n-gram row ids to a small mapped buffer and a host thread copies the rows, so the 20.8 GB table is not pinned (the server's pinned quota is a few GB) |
| `FLASH_NGRAM_RAM` | `1` | QEmac addition: the table is read once into ordinary host memory (about 15-19 s, 20.8 GB of RAM) so the rows the host looks up are memory reads, for prefill (every prompt token) and for drafted steps. Through the file mapping every new row is a page fault: on exFAT (FSKit) a 10K-token prefill took 4.56 s instead of 1.42 s, and drafted steps lost 2.7-4.5 ms each. In the server (`libqflash_q35`) the host-RAM plan decides as it would for a pinned table: the copy is counted in full and the archive gets what is left; where it does not fit, or MemAvailable is short when the table is read, the file mapping as before. The startup line says `n-gram table INT8 in host RAM, not pinned (FLASH_NGRAM_RAM)` |
| `QE_COLL_TIMEOUT_MS` | default 20000 | QEngine's in-kernel wait limit; a lower value (5000) stops a stuck run sooner while testing |

## Server

QEngine's Python server (`server/app.py`: the OpenAI- and Anthropic-compatible API, with monitoring on port 9393)
runs on macOS without torch. It needs Python 3.10 and the packages in `requirements-macos.txt` (QEngine's
`requirements.txt` without torch, `llguidance` and `nvidia-ml-py`):

~~~sh
python3.10 -m venv .venv
.venv/bin/pip install -r requirements-macos.txt
tools/macuda/serve.sh 8080 --model /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine
~~~

`serve.sh PORT [arguments]` sets the shim settings of the table above, points the server at
`build-macuda/libqflash_q35.dylib` (`QE_LIB`), and starts it on `127.0.0.1` with `--devices 0 --max-ctx 220160
--mtp-k 3` (215K context, drafting). Arguments after the port go to `server/app.py` and win over these defaults. It
checks for the engine library, the virtual environment and the firmware server's socket before it starts.
Without `llguidance`, requests for structured output (`response_format` with a JSON schema) are refused with an
error that says so; installing it into `.venv` should enable them (not tried on macOS).

### Images on the Mac's GPU

On Linux, QEngine encodes images with a torch vision tower on a CUDA card. On a Mac the tower runs on the Mac's own
GPU through Metal instead, with **strata-vision** from PolyStrata-mc. The RTX 3090 keeps all of its memory for the
language model, and its work stays the same:

~~~sh
tools/macuda/serve.sh 8080 --model /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine \
    --vision 1 --vision-device metal --vision-mmproj /path/to/Qwen4-35B-A3B.mmproj.gguf
~~~

| argument | default | meaning |
|---|---|---|
| `--vision-device metal` | | encode images with strata-vision on Metal (`server/vision_metal.py`) |
| `--vision-mmproj` | `$QE_VISION_MMPROJ` | the model's vision projector as a GGUF file (llama.cpp's mmproj) |
| `--vision-exe` | `$QE_VISION_EXE`, else `~/.local/polystrata-mc/bin/strata-vision` | the strata-vision program (PolyStrata-mc's installer puts it there) |
| `--max-image-pixels` | 4194304 | larger images are scaled down; one token per 32×32 pixels |

The projector must hold the same vision tower as the checkpoint. The Qwen4-35B-A3B mmproj in BF16 does: its tower,
merger and position table are bit-identical to `model.visual.*` in checkpoint A's `base.safetensors`.

strata-vision stays loaded as a helper process. At start it loads the tower (1.8 s) and warms up at the largest image
size (about 20 s; the server is ready about 22 s later than without images). Each image is written to a temporary
file and encoded by the helper, and the embeddings come back as BF16 rows. The server then places them in the prompt
with the same M-RoPE positions QEngine computes on Linux. Encoded images are cached by content (hash of the bytes),
so an image repeated in a conversation is encoded once. If the helper exits, the next image restarts it.

Measured on a Radeon RX Vega 64 (Metal, 1.2 GB of its memory) with the RTX 3090 at its 300 W limit: a 1024×640 image
(640 tokens) encoded in 1.45 s, the 683-token prompt prefilled at 1772 tokens/s, and the answer decoded at
175 tokens/s.

### A llama-server command line (ToshLLM)

`tools/macuda/qemac-llama-server-mc` starts the same server from a llama-server command line, as PolyStrata-mc's
`strata-llama-server-mc` does for its engine. In ToshLLM, set **External llama-server path** to it (its full path in
this checkout). It reads only these arguments; the rest of a llama-server command line is ignored:

| argument | meaning |
|---|---|
| `-m` / `--model` | the QEngine model folder, a QEngine pointer GGUF ([below](#a-pointer-gguf-for-toshllms-library)), or any file in the folder (for a picker that takes files only) |
| `--mmproj` | the vision projector (mmproj GGUF); images are encoded on the Mac's GPU |
| `--host`, `--port` | where the server listens (default `127.0.0.1:8080`) |
| `-c` / `--ctx-size` | the context in tokens (`131072`, or `128K`); `0` or none: the profile's (215K) |

~~~sh
tools/macuda/qemac-llama-server-mc -m /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine \
    --mmproj /path/to/Qwen4-35B-A3B.mmproj.gguf --port 8080 -c 131072
~~~

Everything else comes from the config file, `~/Library/Application Support/QEmac/profiles.json`. When it is missing
or empty, the first run copies the default there: `tools/macuda/qemac-profiles.json` in this checkout, `profiles.json`
in the folder of an installed release ([below](#a-release-to-install)). Edit the copy; the default stays as it is, and
a new release does not change your copy (PolyStrata-mc's launcher keeps its own the same way). A profile, chosen by the `model_type` in the folder's
`config.json`, holds the engine settings (`env`, the table above), extra server arguments (`args`, such as
`--mtp-k 0` for no drafting), the default context (`max_ctx`), the thinking level of requests that name none
(`reasoning_effort`: `xhigh`, `high`, `low` or `none`; `null` leaves it to the model's template, which uses `high`;
a request's own level wins), and the image encoder (`vision`: on or off, the
strata-vision program, the image size limit, and where to look for a projector when none is given). Its first lines
explain each key.

A model that is not a QEngine folder with a profile (a `.gguf` file, for one), and the tool calls ToshLLM makes
(`--version`, `--list-devices`), go to the first program of the config's `fallback` list that exists:
`strata-llama-server-mc`, then `llama-server-mc`, then ToshLLM's own. So one path in ToshLLM serves QEmac, PolyStrata
and llama.cpp models.

Logs, kept as strata-llama-server-mc keeps them:

- `~/Library/Logs/QEmac/qemac-launch.log`: one line per start, with what ran or where the call went.
- `~/Library/Application Support/QEmac/models/<model>/qemac.log`: the server's output, every run appended after a
  `[qemac] <time> server started:` line. The run's settings are in `config.json` beside it.
- The launcher's own output: the server's, plus llama-server's `slot print_timing:` lines after every request (prompt
  and generation speed, draft acceptance), which ToshLLM reads its speeds from.

SIGTERM, SIGINT or SIGHUP, or ToshLLM exiting, stop the server (SIGINT first, so the card is put down cleanly).
`QEMAC_DRY_RUN=1` prints the settings and command it would run without starting anything.

### A pointer GGUF for ToshLLM's library

ToshLLM's library lists `.gguf` files, and a QEngine checkpoint is a folder of safetensors files. A pointer is a small
GGUF (well under 1 KB, no tensors) that stands for the folder: `general.architecture` is `qengine`,
`qengine.model_dir` names the folder and `qengine.mmproj` a vision projector (both relative to the pointer, or absolute
when far from it), `general.name` is the folder's name, which ToshLLM files the model by (a `Qwen4-...` pointer is
a Qwen model), and `general.quantized_by` is `QEngine`, which ToshLLM shows as the maker. It also carries the trained context and expert count from `config.json`, which the library reads for
its badges. Make one with:

~~~sh
tools/macuda/qemac-make-pointer /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine \
    --mmproj /path/to/Qwen4-35B-A3B.mmproj.gguf
~~~

It goes in the folder, named after it (`Qwen4-35B-A3B-INT4-DenseINT8-QEngine/Qwen4-35B-A3B-INT4-DenseINT8-QEngine.gguf`),
so it moves with the folder; `--out FILE` puts it elsewhere. Without `--mmproj` the first `*mmproj*.gguf` in the folder
is used, if there is one. ToshLLM pairs a model with a projector only from the model's own folder, by name, and that
pairing is what gives it the Vision badge, the model's settings and the vision switch: so a projector that lives
elsewhere also gets a symbolic link beside the pointer, `<pointer name>.mmproj.gguf` (no copy; exFAT volumes take
links too). Several folders can be given at once. An existing pointer is replaced only with `--force`,
and a file that is not a pointer never is. The release installs it as `qemac-make-pointer` beside the launcher.

With `-m` set to a pointer, `qemac-llama-server-mc` runs the folder it names, with its projector when the caller
names none. ToshLLM MC's default engine launcher reads pointers the same way. llama.cpp cannot load one.

### A release to install

`tools/macuda_release/package.sh VERSION` makes a zip that runs without this checkout:
`release/artifacts/QEmac-X86-mac-cuda-VERSION.zip` and its `.sha256`. Build first (all three steps of
[Build](#build)) and have this checkout's `.venv` set up, since its packages go into the zip. The zip holds the
launcher, the engine library (debug symbols stripped), `server/`, `profiles.json`, the Python packages for the `.venv`'s
Python version, the licenses, `BUILD-INFO.txt` (the source and shim commits it was built from) and
`tools/macuda_release/README.md` as its README. `package.sh` stops if a path under your home folder is left in any file.

On the Mac that runs it, from the unzipped folder:

~~~sh
sh install.sh            # to ~/.local/qemac, the launcher linked at ~/.local/bin/qemac-llama-server-mc
sudo sh install.sh       # or for everyone: /usr/local/qemac and /usr/local/bin
~~~

`install.sh` looks for Python 3.10 to 3.13 (`PYTHON=/path/to/python3` picks one; Apple's `/usr/bin/python3` is 3.9 and
not used). With none, it says where to get one (python.org, or `brew install python@3.12`) and stops. It makes the
`venv` inside the installation folder: from the packages in the zip when the Python version is the one they were
made for, otherwise with `pip install -r requirements-macos.txt`. The settings are
`~/Library/Application Support/QEmac/profiles.json`, as above. `sh ~/.local/qemac/uninstall.sh` removes the
installation (not while its server runs) and leaves the settings and logs in Application Support. The firmware comes from the shim's driver kit
(`tinygpu-fw-server`), which the release does not include.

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

Prefill (`FLASH_NGRAM_RAM=1`, prompts cut from documentation and source code):

| prompt | QEmac on macOS | QEngine on Linux (its docs, one card) |
|---|---:|---:|
| 10K tokens | 1.42 s (7,027 tok/s) | 0.95 s (10,890 tok/s) |
| 90K tokens | 11.5 s (7,806 tok/s) | 9.33 s (9,774 tok/s) |
| 190K tokens (drafting setup, `--ctx 221184`) | 25.5 s (7,445 tok/s) | - |
| 300K tokens (no drafting, `--ctx 315392`) | 43.2 s (6,952 tok/s) | - |

Decode deep in the context: 327 tok/s with drafting after the 190K-token prompt (3.66 tokens a step, 11.1 ms a step),
152 tok/s without drafting after the 300K-token prompt (6.56 ms a token).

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

## Context

The context is limited by VRAM: the KV cache (FP8) takes about 0.21 GB per 16K tokens, and the experts must stay on the
card. Experts that do not fit are moved to pinned host memory, which the firmware server's pinned quota
(`--client-dma-mib 2560`) refuses, so the start-up stops. Largest contexts that keep every expert in VRAM, with
`FLASH_MAX_SEQS=1 FLASH_GRAPH_MB=64` and the default 256 MB margin (`FLASH_EC_MARGIN_MB`), each run with a real prompt:

| mode | largest `--ctx` | free VRAM after load | one step larger |
|---|---:|---:|---|
| drafting (`--k 3`) | 221,184 (216K) | 0.33 GiB | 225,280: 0.05 GB of experts in host memory |
| no drafting (`--k 0`) | 315,392 (308K) | 0.37 GiB | 327,680: 0.12 GB of experts in host memory |

Drafting costs about 90K tokens of context, mostly the MTP head and its buffers, which DFlash2 needs too: MTP-only
drafting (`FLASH_DFLASH=0`) does not get it back, and DFlash2's own window (`FLASH_DFLASH_B`, `FLASH_DFLASH_PTAP`) is
about 50 MB. With QEngine's defaults (16 slots, 256 MB of graph room) drafting fits about 80K. Do not lower
`FLASH_EC_MARGIN_MB` to win more: at 64 MB a launch ran out of VRAM, because the shim allocates some per-launch
resources as they are needed.

A larger pinned quota allows longer contexts with some experts in host memory, at a cost in decode speed. With
`--client-dma-mib 16384` and drafting, 512K (`--ctx 524288`, 4.33 GB of experts in host memory) prefills 500K tokens
in 115 s and decodes at 78.8 tok/s; 1M (`--ctx 1048576`, 11.58 GB) prefills 1.04M tokens in 455 s and decodes at
35.7 tok/s. See the [long-context benchmark](../README.md#long-context-benchmark). The firmware server keeps that
pinned memory until it restarts.

## What QEmac changes

In this repository:

- **Mapped host memory without unified addressing.** The shim gives mapped host memory a GPU address of its own, so
  code that passed the host pointer to a kernel (the two-stage head's rescore rows) now asks
  `cudaHostGetDevicePointer` for it (`src/flash/flash.cu`, `flash.h`).
- **AppleDouble files.** Model folders on exFAT carry `._*` files beside every file; the loader skips them
  (`src/flash/flash_capi.cpp`).
- **`FLASH_NGRAM_RAM`** (`src/flash/flash_main.cpp` for `flash_run`, `src/flash/flash_capi.cpp` for the server), above, with or without drafting.
- **`FLASH_STEP_TIMES=<file>`** (`flash_main.cpp`): each decode step's host-timed ms, in order.
- **The image table** (`Worker::set_image_table`, `src/flash/flash.cu`): image embeddings sit in mapped host memory,
  and the kernels now get the card's address of it from `cudaHostGetDevicePointer` (an image prompt hung before).
- **The server on macOS** ([Server](#server)): `tools/macuda/serve.sh`, `requirements-macos.txt`, and the Metal
  image encoder `server/vision_metal.py` (`--vision-device metal`, the new `--vision-mmproj` and `--vision-exe` in
  `server/app.py`; `app.py` loads images without torch).
- **The llama-server launcher** ([above](#a-llama-server-command-line-toshllm)): `tools/macuda/qemac-llama-server-mc`,
  `qemac_launch.py` and `qemac-profiles.json`; `server/engine_stats.py` prints llama-server's `slot print_timing:`
  lines with `QE_REQUEST_LINES=llama`, in place of its own `[stats]` timing lines (ToshLLM counts a request for each
  `eval time` line).
- **The macOS build** (`tools/macuda/`): `devbuild.sh` (nvcc in Docker), `hostcc.sh` and `compile1.sh` (clang
  host-only with the fatbin embedded), `build.sh` (link) and `build_shim.sh`. `macuda_compat.c` (from PolyStrata-mc)
  and `qe_shim_extra.c` add the CUDA runtime and driver calls the shim lacks (`cudaPointerGetAttributes` reports the
  GPU address of mapped memory), and `qe_macuda_compat.h` declares the cache intrinsics clang's host pass needs.
  The host compiles map the checkout's path away (`-ffile-prefix-map`), and `build_shim.sh` builds libtinynv with its
  firmware default at the driver kit's `/usr/local/share/tinygpu-fw/firmware` instead of this checkout's, so the
  library names no folder of the machine it was built on.
- **The release** ([above](#a-release-to-install)): `tools/macuda_release/` (`package.sh`, `install.sh`,
  `uninstall.sh`, its README and the LLVM license).

In the vendored shim ([third_party/intel-mac-cuda](../third_party/intel-mac-cuda/README.md), committed to
intel-mac-cuda first):

- **Events that do not drain the GPU.** `cudaStreamWaitEvent` on the one in-order queue needs no host wait, and
  `cudaEventRecord` takes the value of the chain being built instead of flushing it.
- **Multi-stream graph capture.** A stream that waits on an event recorded inside a capture joins it; its work is
  recorded in issue order (the order the single queue runs it in).
- **Resident replay with copies.** Copies before the first launch and after the last run around the resident token;
  zero-fills and device-to-device copies between launches run inside it as copy kernels. A zero buffer that a recorded
  token copies from is never freed (freeing it hung drafted decode once a later graph needed a larger fill).
- **The firmware default folder** is a Makefile variable, `TINYNV_FW_DEFAULT_DIR` (libtinynv's `Makefile`).
- **Module loading.** Kernel-less cubins load (their globals as buffers), anonymous-namespace `__device__` variables
  are matched by demangled name, and `cudaGraphSetConditional` relocations resolve to 0.

## Limits

- One card, `sm_86`, the Qwen4-35B-A3B engine (`flash_run_q35`, `libqflash_q35.dylib`, and QEngine's server on it).
  QEngine's other model engines have not been built or tried on macOS.
- All CUDA streams run in one queue, so work QEngine overlaps across streams on Linux runs one after another here.
  That is most of the remaining 0.4 ms a token to Linux.
- CUDA graphs with conditional nodes are not supported by the shim.
- Pinning the whole n-gram table (`FLASH_NGRAM_PIN=1`) would need a pinned quota above 22 GB; the staged rows cost
  about 0.2 ms a step instead.
