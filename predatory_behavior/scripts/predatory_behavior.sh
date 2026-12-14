#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

gnome-terminal -- bash -c "
echo nvidia|sudo -S chmod +777 /dev/ttyTHS1
cd \"$PKG_DIR\"
python3 src/main.py
"
