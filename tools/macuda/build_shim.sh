#!/usr/bin/env bash
# build_shim.sh: build the vendored macuda CUDA shim (third_party/intel-mac-cuda/vendor/macuda/cuda-shim) for an Ampere
# card (sm_86): the libraries tools/macuda/build.sh links in place of NVIDIA's CUDA runtime. Run it once before the
# first build, and again after updating third_party/intel-mac-cuda.
#
#   tools/macuda/build_shim.sh [LLVM_PREFIX]
#
# LLVM_PREFIX: an LLVM 20 install with clang, clang++ and lib/libLLVMDemangle.a (the toolchain build.sh uses too).
# Default: $LLVM_PREFIX, else toolchain/llvm next to this checkout. The CUDA headers are copied first, out of the
# nvidia/cuda Docker image the device compile uses, so Docker Desktop has to be running the first time.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SHIM="$ROOT/third_party/intel-mac-cuda/vendor/macuda/cuda-shim"
LLVM="${1:-${LLVM_PREFIX:-$(cd "$ROOT/.." && pwd)/toolchain/llvm}}"

if [ ! -x "$LLVM/bin/clang" ] || [ ! -f "$LLVM/lib/libLLVMDemangle.a" ]; then
  echo "build_shim.sh: no LLVM toolchain at $LLVM (needs bin/clang and lib/libLLVMDemangle.a)." >&2
  echo "  Pass its prefix: tools/macuda/build_shim.sh /path/to/llvm" >&2
  exit 1
fi

# The CUDA headers (CUDA Toolkit EULA: fetched, never committed). The vendored fetch script mounts its own cuda-13/ into
# the container, and Docker Desktop may not be allowed to mount folders under ~/Documents or ~/Desktop (macOS privacy
# settings): it runs from a copy in a temporary folder instead, and the headers are moved in after.
if [ ! -f "$SHIM/cuda-13/include/cuda_runtime.h" ] || [ ! -f "$SHIM/cuda-13/include/cublas_v2.h" ]; then
  stage="$(mktemp -d /tmp/qemac-cuda-headers.XXXXXX)"
  trap 'rm -rf "$stage"' EXIT
  mkdir -p "$stage/build"
  cp "$SHIM/build/fetch-cuda-headers.sh" "$SHIM/build/container-runtime.sh" "$stage/build/"
  sh "$stage/build/fetch-cuda-headers.sh"
  rm -rf "$SHIM/cuda-13"
  mv "$stage/cuda-13" "$SHIM/cuda-13"
fi
# the firmware directory compiled in: intel-mac-cuda's installed one (QEmac reaches the card through tinygpu-fw-server, which
# loads the firmware itself; this is only the default of the direct path), not this checkout's path
make -C "$SHIM" BUILD=build/shim-sm_86 CUBIN_ARCH=sm_86 LLVM_PREFIX="$LLVM" TINYNV_FW_DEFAULT_DIR=/usr/local/share/tinygpu-fw/firmware -j"$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
echo "build_shim.sh: built $SHIM/build/shim-sm_86"
