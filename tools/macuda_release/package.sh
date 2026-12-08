#!/bin/sh
# Make the QEmac release zip (Intel Mac, RTX 30 card through intel-mac-cuda): sh tools/macuda_release/package.sh VERSION
# Build first (docs/macos.md): tools/macuda/build_shim.sh, tools/macuda/devbuild.sh, tools/macuda/build.sh. The Python
# packages are copied from PY_SITE (default: the site-packages of the checkout's .venv) and install offline on the
# same Python minor version. Output: release/artifacts/QEmac-X86-mac-cuda-VERSION.zip and its .sha256 (RELEASE_OUT
# to change).
set -eu
[ "$#" -eq 1 ] || { echo "Usage: sh $0 VERSION" >&2; exit 1; }
version=$1
case "$version" in ''|*[!a-zA-Z0-9_.-]*|*..*) echo "Invalid version" >&2; exit 1;; esac
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
root=$(CDPATH= cd -- "$here/../.." && pwd)
out=${RELEASE_OUT:-$root/release/artifacts}
case "$out" in /*) ;; *) echo "RELEASE_OUT must be an absolute path" >&2; exit 1 ;; esac
lib=${QE_LIB:-$root/build-macuda/libqflash_q35.dylib}
venv_py=$root/.venv/bin/python
[ -f "$lib" ] || { echo "Missing $lib (build it first: tools/macuda/build.sh)" >&2; exit 1; }
if [ -z "${PY_SITE:-}" ]; then
    [ -x "$venv_py" ] || { echo "No .venv in the checkout: set PY_SITE to a site-packages folder" >&2; exit 1; }
    PY_SITE=$("$venv_py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    PY_TAG=$("$venv_py" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
fi
: "${PY_TAG:?Set PY_TAG to the Python version of PY_SITE, such as 3.10}"
mkdir -p "$out"
name="QEmac-X86-mac-cuda-$version.zip"
[ ! -e "$out/$name" ] && [ ! -e "$out/$name.sha256" ] || { echo "Release file already exists" >&2; exit 1; }
stage=$(mktemp -d "$out/.package.XXXXXX")
trap 'rm -rf "$stage"' EXIT
trap 'exit 1' HUP INT TERM
dist="$stage/QEmac-$version"
mkdir -p "$dist/bin" "$dist/lib" "$dist/server" "$dist/python" "$dist/licenses"

install -m 755 "$root/tools/macuda/qemac-llama-server-mc" "$dist/bin/"
install -m 644 "$root/tools/macuda/qemac_launch.py" "$dist/lib/"
install -m 755 "$root/tools/macuda/qemac-make-pointer" "$dist/bin/"
install -m 644 "$root/tools/macuda/qemac_pointer.py" "$dist/lib/"
install -m 755 "$lib" "$dist/lib/libqflash_q35.dylib"
# Debug symbols name the build machine's folders; the code is unchanged without them.
strip -S "$dist/lib/libqflash_q35.dylib"
install -m 644 "$root/tools/macuda/qemac-profiles.json" "$dist/profiles.json"
install -m 644 "$root/requirements-macos.txt" "$root/VERSION" "$root/LICENSE" "$root/NOTICE.md" "$dist/"
install -m 644 "$here/README.md" "$dist/README.md"
install -m 755 "$here/install.sh" "$here/uninstall.sh" "$dist/"

# The server: server/ without caches and the Linux start script.
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude 'run.sh' "$root/server/" "$dist/server/"

# The Python packages, for an offline install on Python $PY_TAG.
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude 'pip' --exclude 'pip-*' --exclude 'setuptools' \
    --exclude 'setuptools-*' --exclude 'pkg_resources' --exclude '_distutils_hack' --exclude 'distutils-precedence.pth' \
    "$PY_SITE/" "$dist/python/site-packages/"
printf '%s\n' "$PY_TAG" > "$dist/python/PYTHON-VERSION"

install -m 644 "$root/third_party/intel-mac-cuda/LICENSE" "$dist/licenses/LICENSE-intel-mac-cuda"
install -m 644 "$root/third_party/intel-mac-cuda/vendor/macuda/LICENSE" "$dist/licenses/LICENSE-macuda"
install -m 644 "$root/third_party/intel-mac-cuda/vendor/macuda/LICENSE.tinygrad" "$dist/licenses/LICENSE-tinygrad"
install -m 644 "$root/third_party/intel-mac-cuda/vendor/macuda/NOTICE" "$dist/licenses/NOTICE-macuda"
install -m 644 "$here/licenses/LICENSE-llvm" "$dist/licenses/LICENSE-llvm"

commit=$(git -C "$root" rev-parse --short HEAD)
dirty=$(git -C "$root" status --porcelain --untracked-files=no | head -1)
shim=$(grep -m1 -o 'at commit `[0-9a-f]*' "$root/third_party/intel-mac-cuda/README.md" | grep -o '[0-9a-f]*$' || true)
{
    echo "QEmac $version"
    echo "QEngine $(cat "$root/VERSION"); source: $commit${dirty:+, with uncommitted changes}"
    echo "macuda shim: third_party/intel-mac-cuda${shim:+, intel-mac-cuda commit $shim}"
    echo "CUDA kernels: sm_86 (RTX 30 series)"
    echo "libqflash_q35.dylib: $(shasum -a 256 "$dist/lib/libqflash_q35.dylib" | awk '{print $1}')"
    echo "Python packages: for Python $PY_TAG, macOS x86_64"
    echo "built: $(date -u '+%Y-%m-%d %H:%M UTC') on macOS $(sw_vers -productVersion)"
} > "$dist/BUILD-INFO.txt"
printf '%s\n' "$version" > "$dist/RELEASE-VERSION"

# Nothing in the release may name the build machine's home folder.
if leaks=$(grep -r -l -a -F "$HOME" "$dist"); then
    echo "These files contain $HOME; not packaging:" >&2
    echo "$leaks" >&2
    exit 1
fi

ditto -c -k --norsrc --keepParent "$dist" "$stage/$name"
mv "$stage/$name" "$out/$name"
(cd "$out" && shasum -a 256 "$name" > "$name.sha256")
echo "Created $out/$name and $name.sha256"
