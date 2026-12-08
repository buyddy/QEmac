#!/bin/bash
# hostcc.sh SRC OUT [defines...]: compile one QEngine source for macOS against the macuda shim.
# .cu: clang host-only, embedding the sm_86 fatbin nvcc built in Docker (tools/macuda/devbuild.sh); .cpp: clang++.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
S="$ROOT/third_party/intel-mac-cuda/vendor/macuda/cuda-shim"
CUDA="$S/cuda-13"
CLANG="${MACUDA_CLANG:-$ROOT/../toolchain/llvm/bin/clang++}"
FAT="${QE_FATBINS:-/tmp/qengine-nvcc/out}"
SYSROOT="$(xcrun --show-sdk-path)"
src=$1; out=$2; shift 2
# -ffile-prefix-map: source paths (__FILE__ in error messages) relative to the checkout, so no build folder ends up in a release
common=(-std=c++20 -O2 -DNDEBUG -fPIC -ffile-prefix-map="$ROOT/"= -isysroot "$SYSROOT" -mavx2 -mfma -mf16c -D_ALLOW_UNSUPPORTED_LIBCPP
        -Wno-unknown-cuda-version -Wno-deprecated-declarations -DQE_CUDA_ARCHS='"86"' -DQE_MACUDA=1
        -I"$ROOT/src/compat/mac" -include "$ROOT/src/compat/mac/qe_mac_compat.h" -I"$ROOT/src" -I"$ROOT/build-macuda/gen" "$@")
case "$src" in
  *.cu)
    tag=$(basename "$src" .cu); for d in "$@"; do [ "$d" = -DQE_Q35=1 ] && tag=${tag}_q35; done
    exec "$CLANG" "${common[@]}" -x cuda --cuda-host-only --offload-arch=sm_86 --cuda-path="$CUDA" -nocudalib \
      -I"$S/compat-x86_64" -I"$CUDA/include/cccl" -include "$S/spike/tinycudart_compat.h" -include "$ROOT/tools/macuda/qe_macuda_compat.h" \
      -Xclang -fcuda-include-gpubinary -Xclang "$FAT/$tag.fatbin" -c "$ROOT/$src" -o "$out" ;;
  *)
    exec "$CLANG" "${common[@]}" -I"$CUDA/include" -I"$CUDA/include/cccl" -include "$S/spike/tinycudart_compat.h" -include "$ROOT/tools/macuda/qe_macuda_compat.h" \
      -c "$ROOT/$src" -o "$out" ;;
esac
