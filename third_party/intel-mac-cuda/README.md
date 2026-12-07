# intel-mac-cuda's macuda CUDA shim (vendored)

QEmac links these libraries in place of NVIDIA's CUDA runtime:

- **libtinycudart**: the CUDA runtime API, including stream capture and graphs
- **libtinycublas**: the cuBLAS calls (QEngine's Qwen4 engine does not use them)
- **libtinynv**: the user-space driver underneath them

They talk to the card through intel-mac-cuda's kernel extension and its firmware server, `tinygpu-fw-server`. Both
must be installed first; see [docs/macos.md](../../docs/macos.md).

**Source:** <https://github.com/buyddy/intel-mac-cuda>, branch `multi-device`, at commit `71c539c`
("cuda-shim + fw-server: several CUDA devices in one process; host memory shared between cards"). Copied unchanged, in the same layout as
there, so the shim's relative includes work as they are:

- `vendor/macuda/`: only the files git tracks there
- `driver/fw-server/fw_proto.h`: the firmware server's wire protocol, which libtinynv's client includes
- `LICENSE`: intel-mac-cuda's own

The copy is kept here so this repository builds on its own, whatever intel-mac-cuda's later versions change.

**Firmware server.** The shim speaks to the `tinygpu-fw-server` that came with intel-mac-cuda's driver kit, not
with this repository. QEmac needs version 1.4.1 or later, started with `--client-dma-mib 2560` (see the guide).

**To update:** copy the same paths from a newer intel-mac-cuda commit (`git archive <commit> vendor/macuda driver/fw-server/fw_proto.h LICENSE`).
Then rebuild the shim (`tools/macuda/build_shim.sh`) and the engine (`tools/macuda/build.sh`), and change the
commit above.

**Not included:**
- **NVIDIA's CUDA Toolkit headers.** They are covered by the CUDA Toolkit EULA. `tools/macuda/build_shim.sh` copies
  them into `vendor/macuda/cuda-shim/cuda-13/` (gitignored), out of the same Docker image that compiles the device
  code.
- **The build outputs.** `vendor/macuda/cuda-shim/.gitignore` and `.gitignore` here keep them out of git.

**License:** MIT, both intel-mac-cuda and macuda. libtinynv is a C port of tinygrad's user-space NVIDIA driver, also
MIT. See the `LICENSE`, `vendor/macuda/LICENSE`, `vendor/macuda/LICENSE.tinygrad` and `vendor/macuda/NOTICE` files.
