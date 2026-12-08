#!/bin/bash
# build.sh: host-compile and link QEngine's Qwen4 engine (flash_run_q35, libqflash_q35) for macOS + macuda.
# The fatbins come first from tools/macuda/devbuild.sh (nvcc in Docker).
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
B=build-macuda; mkdir -p $B/obj $B/gen $B/log
echo "#define QE_BUILD_ID \"$(git rev-parse --short=7 HEAD)-macuda\"" > $B/gen/qe_build_id.h
jobs=()
for f in src/kernels/*.cu src/safetensors.cpp src/build_id.cpp; do jobs+=("$f|$(basename ${f%.*}).o|"); done
for f in src/flash/flash.cu src/flash/flash_seq.cu src/flash/card_probe.cu src/flash/flash_pp.cpp src/flash/flash_main.cpp \
         src/flash/flash_capi.cpp; do jobs+=("$f|$(basename ${f%.*})_q35.o|-DQE_Q35=1"); done
printf '%s\n' "${jobs[@]}" | xargs -P ${QE_JOBS:-6} -n1 tools/macuda/compile1.sh

# link: flash_run_q35 (the engine's own command-line runner) and libqflash_q35.dylib (the server's C API)
S=third_party/intel-mac-cuda/vendor/macuda/cuda-shim
CLANGXX="${MACUDA_CLANG:-$ROOT/../toolchain/llvm/bin/clang++}"; CLANGC="$(dirname "$CLANGXX")/clang"
"$CLANGC" -O2 -fPIC -ffile-prefix-map="$ROOT/"= -isysroot "$(xcrun --show-sdk-path)" -I$S/cuda-13/include -I$S/libtinynv/include -I$S/include \
  -c tools/macuda/macuda_compat.c -o $B/obj/macuda_compat.o || exit 1
"$CLANGC" -O2 -fPIC -ffile-prefix-map="$ROOT/"= -isysroot "$(xcrun --show-sdk-path)" -I$S/cuda-13/include -c tools/macuda/qe_shim_extra.c \
  -o $B/obj/qe_shim_extra.o || exit 1
O=$B/obj
KOBJ=$(ls $O/*.o | grep -v -E '_q35\.o$|macuda_compat\.o$|qe_shim_extra\.o$')
LIBS=("$O/macuda_compat.o" "$O/qe_shim_extra.o" "$S/build/shim-sm_86/libtinycudart.a" "$S/build/shim-sm_86/nv/libtinynv.a"
      "$(dirname "$CLANGXX")/../lib/libLLVMDemangle.a" -lc++ -framework IOKit -framework CoreFoundation)
ENG="$O/flash_q35.o $O/flash_seq_q35.o $O/flash_pp_q35.o $O/card_probe_q35.o"
"$CLANGXX" -isysroot "$(xcrun --show-sdk-path)" -o $B/flash_run_q35 $ENG $O/flash_main_q35.o $KOBJ "${LIBS[@]}" \
  > $B/log/link_run.log 2>&1 && echo "ok   flash_run_q35" || echo "FAIL flash_run_q35 (see $B/log/link_run.log)"
"$CLANGXX" -isysroot "$(xcrun --show-sdk-path)" -dynamiclib -install_name @rpath/libqflash_q35.dylib \
  -o $B/libqflash_q35.dylib $ENG $O/flash_capi_q35.o $KOBJ "${LIBS[@]}" \
  > $B/log/link_lib.log 2>&1 && echo "ok   libqflash_q35.dylib" || echo "FAIL libqflash_q35.dylib (see $B/log/link_lib.log)"
