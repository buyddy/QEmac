#!/bin/sh
# Install QEmac from this unpacked release: sh install.sh
#   as a user: ~/.local/qemac, launcher ~/.local/bin/qemac-llama-server-mc
#   with sudo: /usr/local/qemac, launcher /usr/local/bin/qemac-llama-server-mc
#   QEMAC_INSTALL_DIR=/some/dir picks another place (the launcher goes in its parent's bin/).
# Python: the installer finds a Python 3.10 to 3.13 (python.org or Homebrew) and makes the server's environment in the
# install folder (venv). On the Python version the release was packaged with, the packages that come in it install
# offline; on another, pip downloads them from PyPI. PYTHON=/path/to/python3 picks one. Without a Python it says how
# to install one, and stops.
set -eu

fail() { echo "$*" >&2; exit 1; }

[ "$#" -eq 0 ] || fail "Usage: sh install.sh"
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = x86_64 ] || fail "Intel macOS required."
source_dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
if [ "$(id -u)" -eq 0 ]; then
    default_destination=/usr/local/qemac
else
    default_destination="$HOME/.local/qemac"
fi
destination=${QEMAC_INSTALL_DIR:-$default_destination}
case "$destination" in /*) ;; *) fail "QEMAC_INSTALL_DIR must be an absolute path." ;; esac
leaf=$(basename "$destination")
case "$leaf" in /|.|..) fail "Invalid install directory." ;; esac
parent=$(dirname "$destination")
mkdir -p "$parent"
parent=$(CDPATH= cd -- "$parent" && pwd -P)
destination="$parent/$leaf"
link="$parent/bin/qemac-llama-server-mc"
pointer_link="$parent/bin/qemac-make-pointer"
[ ! -e "$destination" ] && [ ! -L "$destination" ] || fail "Already installed at $destination. Run its uninstall.sh first."

[ -f "$source_dir/RELEASE-VERSION" ] || fail "Run install.sh from the unpacked QEmac release."
VERSION=$(cat "$source_dir/RELEASE-VERSION")
for file in bin/qemac-llama-server-mc bin/qemac-make-pointer lib/qemac_launch.py lib/qemac_pointer.py lib/libqflash_q35.dylib server/app.py profiles.json \
    requirements-macos.txt uninstall.sh VERSION; do
    [ -f "$source_dir/$file" ] || fail "Missing $file."
done
[ -x "$source_dir/bin/qemac-llama-server-mc" ] || fail "Missing executable permissions."

# The Python the server runs on: 3.10 to 3.13 (the packages it needs have builds for those). Apple's /usr/bin/python3
# is skipped: it is 3.9, and without the command line tools running it opens an install dialog.
py_version() { "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null; }
python=
offline=0
bundled_tag=$(cat "$source_dir/python/PYTHON-VERSION" 2>/dev/null || true)
if [ -n "${PYTHON:-}" ]; then
    command -v "$PYTHON" >/dev/null 2>&1 || fail "PYTHON=$PYTHON not found."
    python=$(command -v "$PYTHON")
else
    for c in ${bundled_tag:+"python$bundled_tag"} \
        ${bundled_tag:+"/Library/Frameworks/Python.framework/Versions/$bundled_tag/bin/python$bundled_tag"} \
        ${bundled_tag:+"/usr/local/bin/python$bundled_tag"} ${bundled_tag:+"/usr/local/opt/python@$bundled_tag/bin/python$bundled_tag"} \
        python3.13 python3.12 python3.11 python3.10 \
        /Library/Frameworks/Python.framework/Versions/3.1[0-3]/bin/python3 /usr/local/opt/python@3.1[0-3]/bin/python3 \
        python3; do
        p=$(command -v "$c" 2>/dev/null) || continue
        case "$p" in /usr/bin/*) continue ;; esac
        v=$(py_version "$p") || continue
        case "$v" in 3.1[0-3]) python=$p; break ;; esac
    done
fi
if [ -z "$python" ]; then
    cat >&2 <<EOF
QEmac's server needs Python 3.10, 3.11, 3.12 or 3.13, and none was found.

Install one, then run sh install.sh again:
  - from python.org: https://www.python.org/downloads/macos/ (the macOS 64-bit universal2 installer)${bundled_tag:+
    Python $bundled_tag installs this release's packages offline; any of the others downloads them.}
  - or with Homebrew: brew install python@3.12
If it is installed somewhere this did not look, name it: PYTHON=/path/to/python3 sh install.sh
EOF
    if [ -t 0 ] && [ -t 1 ]; then
        printf 'Open the python.org download page now? [y/N] '
        read -r answer || answer=
        case "$answer" in [yY]*) open "https://www.python.org/downloads/macos/" ;; esac
    fi
    exit 1
fi
pyv=$(py_version "$python")
case "$pyv" in 3.1[0-3]) ;; *) fail "$python is Python $pyv; QEmac needs 3.10 to 3.13." ;; esac
if [ -n "$bundled_tag" ] && [ "$pyv" = "$bundled_tag" ] && [ -d "$source_dir/python/site-packages" ]; then
    offline=1
fi

if [ ! -x /usr/local/bin/tinygpu-fw-server ]; then
    echo "Note: intel-mac-cuda's driver kit (tinygpu-fw-server) is not installed; QEmac needs it to reach the card."
fi

publish=
lock="$destination.install-lock"
locked=0
installed=0
cleanup() {
    if [ -n "$publish" ]; then rm -rf "$publish"; fi
    if [ "$installed" -eq 1 ]; then rm -rf "$destination"; fi
    if [ "$locked" -eq 1 ]; then rmdir "$lock"; fi
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

mkdir "$lock" || fail "Installation is locked: $lock"
locked=1
[ ! -e "$destination" ] && [ ! -L "$destination" ] || fail "Already installed at $destination."
mkdir -p "$(dirname "$link")"
[ ! -e "$link" ] && [ ! -L "$link" ] || fail "Launcher path already exists: $link"
[ ! -e "$pointer_link" ] && [ ! -L "$pointer_link" ] || fail "Path already exists: $pointer_link"
publish=$(mktemp -d "$parent/.qemac.XXXXXX")
for item in RELEASE-VERSION BUILD-INFO.txt VERSION README.md LICENSE NOTICE.md licenses bin lib server profiles.json \
    requirements-macos.txt install.sh uninstall.sh; do
    if [ -e "$source_dir/$item" ]; then cp -RP "$source_dir/$item" "$publish/"; fi
done
chmod 755 "$publish"
mv "$publish" "$destination"
publish=
installed=1

# The server's Python environment, made in the install folder where it stays (a venv records its own path).
if [ "$offline" -eq 1 ]; then
    "$python" -m venv --without-pip "$destination/venv"
    site=$("$destination/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    cp -RP "$source_dir/python/site-packages/." "$site/"
    echo "Python $pyv ($python): installed the packages that come with this release."
else
    echo "Python $pyv ($python): the packages in this release are for Python ${bundled_tag:-?}; downloading them from PyPI with pip."
    "$python" -m venv "$destination/venv"
    "$destination/venv/bin/python" -m pip install --disable-pip-version-check -q -r "$destination/requirements-macos.txt"
fi
"$destination/venv/bin/python" -I -c 'import fastapi, uvicorn, jinja2, tokenizers, numpy, PIL, safetensors, rich' ||
    fail "The Python packages did not install."

xattr -dr com.apple.quarantine "$destination" 2>/dev/null || true
ln -sh "$destination/bin/qemac-llama-server-mc" "$link"
ln -sh "$destination/bin/qemac-make-pointer" "$pointer_link"
installed=0
echo "Installed QEmac $VERSION at $destination"
echo "Launcher linked at $link (pointer tool: $pointer_link)"
echo "Settings: ~/Library/Application Support/QEmac/profiles.json (the first start copies $destination/profiles.json there)"
if [ ! -x "$HOME/.local/polystrata-mc/bin/strata-vision" ] && [ ! -x /usr/local/polystrata-mc/bin/strata-vision ]; then
    echo "Note: PolyStrata-mc's strata-vision is not installed, so images are off. Install PolyStrata-mc to turn them on."
fi
echo
echo "ToshLLM: Settings > Engine > External, \"External llama-server path\" = $link"
echo "A QEngine model folder runs on QEmac; every other model goes to strata-llama-server-mc or llama-server-mc."
echo "ToshLLM's library lists GGUF files: give a QEngine folder a pointer GGUF it can list with"
echo "  $pointer_link /path/to/Model-QEngine [--mmproj FILE]"
