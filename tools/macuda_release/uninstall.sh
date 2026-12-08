#!/bin/sh
# Remove QEmac: sh ~/.local/qemac/uninstall.sh (sudo sh /usr/local/qemac/uninstall.sh for the system-wide install).
# It removes the installation it sits in; QEMAC_INSTALL_DIR names another one.
# Your settings and the per-model logs, in ~/Library/Application Support/QEmac, are kept.
set -eu

[ "$#" -eq 0 ] || { echo "Usage: sh uninstall.sh" >&2; exit 1; }
uid=$(id -u)
if [ "$uid" -eq 0 ]; then
    default_destination=/usr/local/qemac
else
    default_destination="$HOME/.local/qemac"
fi
script_dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd -P)
if [ "$uid" -ne 0 ] && [ "$script_dir" = /usr/local/qemac ]; then
    echo "Run sudo sh /usr/local/qemac/uninstall.sh for the system-wide install." >&2
    exit 1
fi
is_install() {   # an installed copy: the release files plus the venv install.sh made (an unzipped release has none)
    [ -d "$1" ] && [ ! -L "$1" ] && [ -f "$1/RELEASE-VERSION" ] && [ -f "$1/lib/qemac_launch.py" ] && [ -d "$1/venv" ]
}
if is_install "$script_dir"; then
    default_destination=$script_dir
fi
destination=${QEMAC_INSTALL_DIR:-$default_destination}
case "$destination" in /|''|[!/]*) echo "Invalid install directory." >&2; exit 1;; esac
leaf=$(basename "$destination")
case "$leaf" in /|.|..) echo "Invalid install directory." >&2; exit 1;; esac
parent=$(CDPATH= cd -- "$(dirname "$destination")" && pwd -P)
destination="$parent/$leaf"
link="$parent/bin/qemac-llama-server-mc"
pointer_link="$parent/bin/qemac-make-pointer"
is_install "$destination" ||
    { echo "No QEmac installation at $destination" >&2; exit 1; }
lock="$destination.install-lock"
mkdir "$lock" || { echo "Installation is locked: $lock" >&2; exit 1; }
trap 'rmdir "$lock"' EXIT
trap 'exit 1' HUP INT TERM
procs=$(ps -axo command=)   # listed before the grep runs, so the grep's own command line is not in it
if printf '%s\n' "$procs" | grep -Fq -e "$destination/server/app.py" -e "$destination/lib/qemac_launch.py"; then
    echo "Stop the running QEmac server (quit ToshLLM's server) before uninstalling." >&2
    exit 1
fi
rm -rf "$destination"
if [ -L "$link" ] && [ "$(readlink "$link")" = "$destination/bin/qemac-llama-server-mc" ]; then
    rm "$link"
fi
if [ -L "$pointer_link" ] && [ "$(readlink "$pointer_link")" = "$destination/bin/qemac-make-pointer" ]; then
    rm "$pointer_link"
fi
echo "Removed $destination"
echo "If ToshLLM's external engine points at $link, set it back to Bundled, or to strata-llama-server-mc or llama-server-mc."
echo "Your settings (profiles.json) and the per-model logs are kept in ~/Library/Application Support/QEmac."
