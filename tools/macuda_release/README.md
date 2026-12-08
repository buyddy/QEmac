# QEmac for Intel Macs with an NVIDIA card

This release runs [QEngine](https://github.com/bpx03/QEngine)'s Qwen4-35B-A3B engine and its OpenAI- and
Anthropic-compatible server on an NVIDIA GeForce RTX 30 card in an Intel Mac or Hackintosh, through
[intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda). Everything is built already. It contains
`qemac-llama-server-mc`, a launcher that lets ToshLLM use QEmac as its external engine.

## What you need

- An Intel Mac or Hackintosh with an RTX 30 series card (Ampere, `sm_86`), and 64 GB of RAM. Other NVIDIA cards
  are not supported by this build.
- intel-mac-cuda's driver kit, installed and running: `tinygpu-fw-server status` shows your card. Start its server
  with `--client-dma-mib 2560` (its LaunchAgent's arguments): QEngine pins about 2.4 GB of host memory.
- Python 3.10, 3.11, 3.12 or 3.13, from [python.org](https://www.python.org/downloads/macos/) or Homebrew
  (`brew install python@3.12`). With the version named in `python/PYTHON-VERSION`, the install is offline; with
  another, the installer downloads the Python packages from PyPI. If none is installed, the installer says so and
  stops.
- A QEngine model folder: [bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine)
  (checkpoint A, the one QEmac was measured with), optionally with the DFlash2 drafter in its `dflash2/` folder
  (`hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir <model folder>/dflash2`).
- Optional, for images: [PolyStrata-mc](https://github.com/simplexai-labs/PolyStrata) installed (its `strata-vision`
  encodes images on the Mac's own GPU through Metal), and the model's vision projector (mmproj GGUF).

## Install

```sh
unzip QEmac-X86-mac-cuda-<version>.zip
cd QEmac-<version>
sh install.sh
```

- As your user, it installs to `~/.local/qemac` and links `~/.local/bin/qemac-llama-server-mc` and
  `~/.local/bin/qemac-make-pointer`.
- With `sudo`, it installs to `/usr/local/qemac` and links the same two in `/usr/local/bin`.
- `QEMAC_INSTALL_DIR=/some/folder` picks another place. `PYTHON=/path/to/python3` picks the Python.
- The server's Python environment is made inside the install folder (`venv`).

## Use it from ToshLLM

1. In ToshLLM, open Settings → Engine, choose **External**, and set **External llama-server path** to the launcher
   the installer printed (for example `/Users/<you>/.local/bin/qemac-llama-server-mc`).
2. ToshLLM's library lists GGUF files only, so give the QEngine folder a pointer, a small GGUF that stands for it:

   ```sh
   ~/.local/bin/qemac-make-pointer /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine --mmproj /path/to/model.mmproj.gguf
   ```

   It is written into the folder, named after it, and shows in ToshLLM with QEngine as its maker. `--mmproj` is the
   vision projector to use (optional; without it, a `*mmproj*.gguf` in the folder is used if there is one). A projector
   from elsewhere gets a link beside the pointer, so ToshLLM pairs it: the Vision badge and the model's settings.
3. Pick the pointer in ToshLLM's library (it shows under the folder's name) and start the server as usual.

From ToshLLM's command line the launcher takes only these; every other setting is ignored:

| argument | meaning |
|---|---|
| `-m` / `--model` | a QEngine pointer, the QEngine model folder, or any file in it |
| `--mmproj` | the vision projector (default: the pointer's); images are encoded on the Mac's GPU |
| `--host`, `--port` | where the server listens |
| `-c` / `--ctx-size` | the context in tokens (`131072`, or `128K`); `0` or none: the profile's (215K, every expert in VRAM with drafting on) |

Every other model (a `.gguf` file) and ToshLLM's tool calls go to `strata-llama-server-mc`, then `llama-server-mc`,
then ToshLLM's own llama-server, so one path serves all three.

It also runs without ToshLLM:

```sh
~/.local/bin/qemac-llama-server-mc -m /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine \
    --mmproj /path/to/Qwen4-35B-A3B.mmproj.gguf --port 8080 -c 131072
```

The API is at `http://127.0.0.1:8080/v1` (OpenAI) and `/v1/messages` (Anthropic); live monitoring at
`http://127.0.0.1:9393`.

## Settings

`~/Library/Application Support/QEmac/profiles.json` holds everything else: the engine settings, extra server options
(for example `"--mtp-k", "0"` to turn drafting off), the default context (`max_ctx`), the thinking level of
requests that name none (`reasoning_effort`: `xhigh`, `high`, `low` or `none`; a request's own level wins), the
image encoder, the firmware server's socket and the fallback list. Its first lines explain each key. The next
server start uses it. The first start copies it from `profiles.json` in the install folder, which stays the default:
delete your copy (or empty it) to go back to it. Installing a new release does not change your copy.

Measured on an RTX 3090 (power limit 300 W) with 64 GB of RAM: about 370 tokens/s writing code with drafting at
short context, 181 without drafting; 215K context with every expert in VRAM (308K without drafting).

## Logs

- `~/Library/Logs/QEmac/qemac-launch.log`: one line per start.
- `~/Library/Application Support/QEmac/models/<model>/qemac.log`: the server's output, every run appended, and the
  last run's settings in `config.json` beside it.
- The launcher's own output, which ToshLLM shows: the server's, with llama-server's `slot print_timing:` lines after
  every request.

## Uninstall

```sh
sh ~/.local/qemac/uninstall.sh            # sudo sh /usr/local/qemac/uninstall.sh for the system-wide install
```

Your settings and the logs in `~/Library/Application Support/QEmac` are kept.

## Licenses

QEngine is MIT (`LICENSE`); the CUDA shim comes from intel-mac-cuda, macuda and tinygrad (MIT), and LLVM's
demangler is linked in (Apache-2.0 with LLVM Exceptions). See `NOTICE.md` and `licenses/`.
