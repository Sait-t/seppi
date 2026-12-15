#!/usr/bin/env bash
# Seppi installer for Linux (and macOS). Installs seppi.mjs as a `seppi` command.
# Usage: ./install.sh   (from the release zip or a source checkout)
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${HOME}/.local/bin"
ENTRY="$SRC_DIR/seppi.mjs"

if ! command -v node >/dev/null 2>&1; then
  echo "Node.js >= 20 is required but was not found on PATH." >&2
  echo "Install it with your package manager (e.g. sudo apt install nodejs npm)." >&2
  exit 1
fi

NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
if [ "$NODE_MAJOR" -lt 20 ]; then
  echo "Node.js >= 20 is required (found $(node -v))." >&2
  exit 1
fi

if [ ! -f "$ENTRY" ]; then
  echo "Cannot find seppi.mjs next to this installer." >&2
  exit 1
fi

mkdir -p "$BIN_DIR"
# A tiny wrapper keeps the source path working after moves and needs no build step.
cat >"$BIN_DIR/seppi" <<EOF
#!/bin/sh
exec node "$ENTRY" "\$@"
EOF
chmod +x "$BIN_DIR/seppi"

echo "Installed seppi -> $BIN_DIR/seppi"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "Add it to your PATH:  export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
esac
echo "Usage: seppi            (start the server, pick a coding agent)"
echo "       seppi --help     (all commands)"