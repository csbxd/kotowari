#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test -x build/kotowari && test -x target/release/kotowari || {
    echo 'Build the Rust host and CUDA worker before installing.' >&2
    exit 1
}

# Make systemd resolve the relative executables from this checkout.
unit_dir="$HOME/.config/systemd/user"
mkdir -p "$unit_dir"
tmp=$(mktemp "$unit_dir/.kotowari.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
root=$(pwd -P)
if [[ "$root" == *$'\n'* || "$root" == *$'\r'* || "$root" == *\\* || "$root" == *' ' ]]; then
    echo 'Choose a checkout path without a line break, backslash or trailing space.' >&2
    exit 1
fi
while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ "$line" == WorkingDirectory=* ]]; then
        printf 'WorkingDirectory=%s\n' "${root//%/%%}"
    else
        printf '%s\n' "$line"
    fi
done <deploy/kotowari.service >"$tmp"
chmod 644 "$tmp"
mv -f -- "$tmp" "$unit_dir/kotowari.service"
systemctl --user daemon-reload
systemctl --user enable kotowari.service
systemctl --user restart kotowari.service
echo 'Check /health after the worker has loaded its weights and completed startup checks.'
