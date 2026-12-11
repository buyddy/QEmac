# QEmac
## Run QEngine on Intel Macs with an NVIDIA RTX 3090

**QEmac is a macOS port of [QEngine](https://github.com/bpx03/QEngine) for Intel Macs and Hackintosh systems.** It runs QEngine's Qwen4-35B-A3B engine on an NVIDIA RTX 3090 through [intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda). It includes the macOS build, the engine changes the port needed, and a vendored copy of intel-mac-cuda's CUDA shim with the graph and event work that brings decode close to Linux speed.

> **Platform:** Intel Mac or Hackintosh, macOS 15 or newer, with an NVIDIA RTX 3090 (Ampere, `sm_86`). Apple Silicon
> is not supported, but in theory it could work with TinyGrad/TinyGPU and the modified macuda in this repo.
>
> **GPU compatibility:** The downloadable build has been tested only on an RTX 3090 (RTX 30 series).
> RTX 40 and 50 series cards still need testing and require device code built for their architectures.
> Multiple NVIDIA cards should work in theory. Multi-GPU setups are still untested.

QEmac is based on **QEngine 1.7.4**, upstream commit `3fe0a6b01cb8662591abeae2ae8373c5851ca6fe`.
[QEngine 1.7.4](https://github.com/bpx03/QEngine/tree/3fe0a6b01cb8662591abeae2ae8373c5851ca6fe) ·
[QEngine's README](https://github.com/bpx03/QEngine/blob/3fe0a6b01cb8662591abeae2ae8373c5851ca6fe/README.md)

For requirements, build steps, run commands, settings and implementation notes, see the
[macOS guide](docs/macos.md).

## What it does

- **Runs QEngine's Qwen4-35B-A3B engine on macOS.** `flash_run_q35` (QEngine's command-line runner) and
  `libqflash_q35.dylib` (its C API) build with clang and Docker's nvcc and link against **a modified macuda shim** instead of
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

**The test numbers are generated with one single 3090 (power limit to 300w), with vision offloaded to a Metal device (Vega64). CPU is 10850K, with 64GB DDR4 RAM, PCIE 3.0 X16.** The Linux figures come from QEngine's server benchmark with its own prompts, so the drafted rows are not a like-for-like comparison.
Details:
[Speed](docs/macos.md#speed), [Context](docs/macos.md#context).

### Qwen4 performance across engines in ToshLLM MC

These ToshLLM MC runs used **Qwen4-35B-A3B** and the same prompt, “write me a quick sort in Python.” The test system ran macOS 15.8.3 with a **24 GB GeForce RTX 3090**, a **Radeon RX Vega 64**, and **64 GB of system RAM**. In every run, the engine loaded the vision components onto the Vega 64 using Metal.

| Engine | Largest tested context with all routed experts in VRAM | Generation at that context | Generation at 256K |
| --- | ---: | ---: | ---: |
| QEngine (QEmac) | **215K** | **444.6 tok/s** | **439.4 tok/s** |
| PolyStrata-mc | **170K** | **215.7 tok/s** | **168.3 tok/s** |
| llama.cpp (llama-mc) | **171K** | **94.8 tok/s** | **76.6 tok/s** |

Generation speed is the dashboard’s **Last generation** reading for that request. Context sizes are as displayed by ToshLLM. These results describe the model build and engine settings used for each run. Keeping all routed expert weights in VRAM still leaves system RAM in use for other parts of inference.

![ToshLLM MC dashboard showing QEngine running with a 215K context on an RTX 3090](docs/img/toshllm-mc-qemac-dashboard.png)

*ToshLLM MC showing 432.7 tok/s for a QEngine request at 215K context.*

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

Install intel-mac-cuda's driver kit first, with its firmware server started with `--client-dma-mib 2560` or more
([why](#pinned-memory-quota---client-dma-mib)). Extract the QEmac release ZIP
(`QEmac-X86-mac-cuda-<version>.zip`), then run the installer from the extracted folder:

~~~sh
sh install.sh
~~~

The installer sets up QEmac's Python environment and links `qemac-llama-server-mc` and `qemac-make-pointer` in
`~/.local/bin`. A system-wide install with `sudo sh install.sh` links both programs in `/usr/local/bin`.

### Start the server

With the firmware server running, launch QEmac with the installed command. Replace the example path with your
local QEngine model folder.

~~~sh
~/.local/bin/qemac-llama-server-mc -m /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine \
    --host 127.0.0.1 --port 8080
~~~

The OpenAI-compatible base URL is `http://127.0.0.1:8080/v1`. Check the server from a second terminal.

~~~sh
curl -fsS http://127.0.0.1:8080/health
~~~

For ToshLLM integration, use the [ToshLLM MC branch (`mc-release`)](https://github.com/buyddy/toshllm/tree/mc-release)
and [create a pointer GGUF](#create-a-pointer-gguf-toshllm-mc) for your model.

### Build from source

From the repository root:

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

`tools/macuda_release/package.sh VERSION` packs the build into a zip with an installer (`sh install.sh`), which sets
up its own Python environment ([details](docs/macos.md#a-release-to-install)).

## Pinned-memory quota (`--client-dma-mib`)

QEngine reads some of its data straight from host memory over PCIe: the embedding, the verify-head rows, the
drafter's codebooks and the comm buffer, about 2.4 GB in all. That memory has to be pinned. Pinning goes through
intel-mac-cuda's firmware server, which caps how much one job may pin at `--client-dma-mib` (in MiB; the kit's
default is 1024, too small for QEngine).

- **It is a ceiling, not a reservation.** The server pins only what a job asks for, so a higher value costs nothing
  until a job needs it.
- **Pinned memory is kept until the server restarts.** When a job ends, the server holds its pinned memory for reuse,
  as wired macOS memory. After a large run, restart the server to give it back.
- **Experts that do not fit in VRAM need it too.** Past the context where every expert stays on the card, the KV
  cache pushes some experts into pinned host memory. If the quota refuses them, the server waits 60 s and then
  stops with `pin_host: cudaHostRegister: out of memory`, after lines such as `session DMA quota exceeded`. Free
  system RAM does not matter here, only the quota.

| setup | `--client-dma-mib` |
|---|---|
| drafting on, up to 215K (`--ctx 220160`), every expert on the card | 2560 (QEngine pins about 2.4 GB) |
| drafting off, up to 308K (`--ctx 315392`), every expert on the card | 2560 |
| drafting on, above 216K: some experts in host memory | 2560 plus the experts in host memory, e.g. 4096 for 256K (not measured yet) |
| 512K / 1M benchmark ([above](#long-context-benchmark)) | 16384 (4.33 / 11.58 GB of experts in host memory) |

To change it, edit the value after `--client-dma-mib` in the server's LaunchAgent,
`~/Library/LaunchAgents/com.intel-mac-cuda.fw-server.plist`. Stop any engine using the card, then reload the
server, which also frees the memory it was holding:

~~~sh
launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.intel-mac-cuda.fw-server.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.intel-mac-cuda.fw-server.plist
ps -axo pid,args | grep [t]inygpu-fw-server    # shows the --client-dma-mib in use
~~~

## Host RAM and the KV archive (`FLASH_KV_ARCHIVE_GB`)

With drafting on, QEmac keeps two large things in the Mac's RAM:

- **The n-gram table (20.8 GB).** The drafter reads a few rows of it for every token, and the GPU waits for them.
  It is locked in RAM so macOS never swaps it out (`[qflash] n-gram table locked in RAM` at start). If its pages were
  swapped out, every token would wait on the disk.
- **The KV archive.** When a conversation leaves the card, its state goes to the archive. This happens when another
  request needs the slot, for example an agent's title or summary call. When the conversation comes back, the state
  is copied back instead of the whole prompt being read again: about a second instead of 15–30 s at 60K tokens.

`FLASH_KV_ARCHIVE_GB` sets the most RAM the archive may use, in GB. The default asks for 48 GB and is cut down at
start to what the RAM plan finds room for: 14.9 GB on a 64 GB Mac. Set it lower on a 64 GB Mac:

- **The archive stores model state, not text.** That is about 20 KB per token, so 6 GB holds about 300K tokens,
  more than one full 215K conversation.
- **Short requests take a whole block.** The archive is kept in blocks of about 184 MB. A 200-token side request
  takes as much room as a 4,000-token conversation. An agent session fills the default archive mostly with these
  one-off requests, which are never resumed.
- **A full archive pushes everything else out of RAM.** On a 64 GB Mac the server reaches about 52 GB with the
  locked table and a full archive. macOS then swaps out the server's other memory and your apps. A smaller archive
  leaves that room free.

Set `FLASH_PREFIX_GB` together with it. That is a second budget, next to the archive, for the system prompts of the
agents you use, so a new conversation from a known agent starts without reading its system prompt again. Its
default is 8 GB, cut down with the archive (to 2.4 GB on a 64 GB Mac). If you set only `FLASH_KV_ARCHIVE_GB`, the
plan no longer cuts it and it grows back to 8 GB, which takes most of the saving. 2 GB holds about three agents'
system prompts of 20K tokens each.

| your use | `FLASH_KV_ARCHIVE_GB` | `FLASH_PREFIX_GB` |
|---|---|---|
| one agent or chat at a time, 64 GB Mac (recommended: 8 GB instead of 17.3) | `6` | `2` |
| switching between two long conversations near 215K | `8` | `2` |
| 128 GB Mac or more | leave unset (the default) | leave unset |
| no archive: every resumed conversation is read again from the start | `0` | (off with the archive) |

To set them, add them to the `env` of your profile in `~/Library/Application Support/QEmac/profiles.json` and restart
the server:

~~~json
"env": {
  "FLASH_KV_ARCHIVE_GB": "6",
  "FLASH_PREFIX_GB": "2"
}
~~~

At start, the server prints the sizes it uses: `[qflash] ... archive: 6.0 GB host budget, ... pinned system prefixes 2.0 GB`. When the archive is full,
the oldest and least important conversation is dropped (`archive: lost conversation ...`). That conversation is
read again in full if it is ever resumed.

## Create a pointer GGUF (ToshLLM MC)

The ToshLLM MC library lists `.gguf` files, and a QEngine model is a folder of safetensors files. A pointer is a small GGUF
(under 1 KB, no weights) that stands for the folder, so the library can offer the model. Use the pointer tool installed
by the QEmac release to make one per model folder:

~~~sh
~/.local/bin/qemac-make-pointer /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine
~~~

- The pointer goes in the folder, named after it (`Qwen4-35B-A3B-INT4-DenseINT8-QEngine.gguf`), so it moves with the
  folder. `--out FILE` puts it elsewhere (one folder only).
- Vision: a `*mmproj*.gguf` in the folder is used on its own. For a projector that lives elsewhere, add
  `--mmproj /path/to/model.mmproj.gguf`; the tool then links it beside the pointer as `<pointer name>.mmproj.gguf`,
  which is what gives the ToshLLM MC library the Vision badge and the model's settings.
- Several folders can be given at once. An existing pointer is replaced only with `--force`, and a file that is not a
  pointer never is.

In ToshLLM MC, pick the pointer in the library. It appears under the folder's name, with QEngine listed as the maker.
Set the engine to **Bundled (official)** and start the server. ToshLLM MC finds the installed launcher and runs the
model in QEmac. For **External** mode, set **External llama-server path** to the full launcher path printed by the
installer, such as `/Users/yourname/.local/bin/qemac-llama-server-mc` or `/usr/local/bin/qemac-llama-server-mc`
for a system-wide install.

### What ToshLLM MC passes on

ToshLLM MC starts the model with a llama-server command line. The QEmac launcher keeps only these parts of it:

| ToshLLM MC sends | QEmac uses it as |
|---|---|
| `-m` (the pointer) | the model folder the pointer names |
| `--mmproj` | the vision projector (when ToshLLM MC sends none, the projector paired with the pointer is used) |
| `--host`, `--port` | where the server listens |
| `-c` (the context setting, or a `-c` in the model's extra arguments, which comes later and wins) | the context; `0` or none: the profile's `max_ctx` (215K). Above about 216K with drafting on, some experts move to host memory and need a larger [pinned-memory quota](#pinned-memory-quota---client-dma-mib) |

Everything else is ignored, including GPU layers (`-ngl`), threads (`-t`), flash attention (`-fa`), the KV cache types
(`-ctk` / `-ctv`), the RAM cache (`--cache-ram`), **Concurrent requests** (`--parallel`), the default reply length
(`-n`), and any API key. QEmac's own settings come from `~/Library/Application Support/QEmac/profiles.json` instead:
its `env`, `args`, `max_ctx` and `reasoning_effort`
([details](docs/macos.md#a-llama-server-command-line-toshllm)). Since the server has no API key, keep it on
`127.0.0.1`.

**One request at a time.** The profile sets `FLASH_MAX_SEQS=1`: the engine holds one conversation on the card, and
other requests wait in a queue until it is done. ToshLLM MC's **Concurrent requests** setting is ignored for now.
A conversation that leaves the card is kept in a host-RAM archive and resumes without re-reading its prompt, and each
system prompt (each kind of agent) stays cached, so taking turns costs little. More slots would cut the context that
fits on one 3090 with drafting (about 117 MB of VRAM each, and all conversations share one KV pool) for little gain,
since drafting already keeps the card busy. They are worth trying with more than one card.

**To try several requests at once**, edit the `qwen4_moe` profile in
`~/Library/Application Support/QEmac/profiles.json` and restart the server from ToshLLM MC:

~~~json
"max_ctx": 131072,
"env": {
  ...
  "FLASH_MAX_SEQS": "4",
  ...
}
~~~

- `FLASH_MAX_SEQS` is the number of conversations the engine holds at once (1 to 16; QEngine's own default is 16).
  The server then runs them together: their tokens are generated in one shared step, long prompts are read in
  chunks between steps, and a waiting request is started as soon as there is room.
- Lower `max_ctx` (or ToshLLM MC's `-c`) to make room: each slot takes about 117 MB of VRAM, and all conversations
  share one KV pool of that many tokens. If some experts no longer fit in VRAM, they go to pinned host memory, which
  may need a larger [pinned-memory quota](#pinned-memory-quota---client-dma-mib).
- With more than one card, list them in `"server": {"devices": "0,1"}` in the same file.
- The start-up log (ToshLLM MC's server log) shows what was set up, in a line such as
  `[qflash] 4 sequence slots over a pool of ... periods`.

Not measured on macOS yet: results from other cards are welcome.

## Not yet

- QEngine's other model engines have not been built or tried on macOS. Its Python server runs on the Qwen4-35B-A3B
  engine, with images encoded on the Mac's GPU through Metal (see [docs/macos.md](docs/macos.md#server)).
- Concurrent requests: the standard setup serves one request at a time (`FLASH_MAX_SEQS=1`), and ToshLLM MC's
  **Concurrent requests** setting does not change that. Several slots (`FLASH_MAX_SEQS`, see
  [What ToshLLM MC passes on](#what-toshllm-mc-passes-on)) have not been measured on macOS.

## Credits and license

QEngine is by Krzysztof Jagus (MIT). The CUDA shim comes from intel-mac-cuda, macuda and tinygrad (MIT). See
[NOTICE.md](NOTICE.md) and [LICENSE](LICENSE).
