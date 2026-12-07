#!/bin/bash
# devbuild.sh: device-compile QEngine's Qwen4 engine sources to sm_86 fatbins with nvcc in Docker
# (nvidia/cuda:13.0.3-devel-ubuntu24.04, no network), for tools/macuda/hostcc.sh to embed.
# The sources are synced to /tmp first: Docker Desktop may not be allowed to mount folders under ~/Documents.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
W="${QE_NVCC_WORK:-/tmp/qengine-nvcc}"; IMG="${QE_CUDA_IMAGE:-nvidia/cuda:13.0.3-devel-ubuntu24.04}"; C=qengine-nvcc
DOCKER="$(command -v docker || echo /Applications/Docker.app/Contents/Resources/bin/docker)"
mkdir -p "$W/repo" "$W/out" && rsync -rt --delete "$ROOT/src/" "$W/repo/src/"
cat > "$W/nvcc1.sh" <<'EON'
#!/bin/bash
f=$1; shift; tag=$(basename $f .cu); for d in "$@"; do [ "$d" = -DQE_Q35=1 ] && tag=${tag}_q35; done
nvcc --fatbin --no-compress -gencode arch=compute_86,code=sm_86 -std=c++20 --use_fast_math -lineinfo \
  --expt-relaxed-constexpr --extended-lambda -I/work/repo/src -DQE_CUDA_ARCHS='"86"' "$@" \
  -o /work/out/$tag.fatbin /work/repo/$f > /work/out/$tag.log 2>&1 && echo "ok   $tag" || echo "FAIL $tag (see $W/out/$tag.log)"
EON
chmod +x "$W/nvcc1.sh"
[ "$("$DOCKER" inspect -f '{{.State.Running}}' $C 2>/dev/null)" = true ] || {
  "$DOCKER" rm -f $C >/dev/null 2>&1
  "$DOCKER" run -d --name $C --network=none --platform linux/amd64 -v "$W:/work" "$IMG" sleep infinity >/dev/null; }
run() { "$DOCKER" exec -u "$(id -u):$(id -g)" $C /work/nvcc1.sh "$@"; }
export -f run 2>/dev/null; export DOCKER C
( cd "$ROOT"; ls src/kernels/*.cu ) | xargs -P ${QE_JOBS:-6} -I{} "$DOCKER" exec -u "$(id -u):$(id -g)" $C /work/nvcc1.sh {}
printf '%s\n' src/flash/flash.cu src/flash/flash_seq.cu src/flash/card_probe.cu | \
  xargs -P 3 -I{} "$DOCKER" exec -u "$(id -u):$(id -g)" $C /work/nvcc1.sh {} -DQE_Q35=1
