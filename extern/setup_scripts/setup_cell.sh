#!/usr/bin/env bash
# Clone and install CELL (NetGAN without GAN, Heidrich et al.).
# Run from the repo root: bash extern/setup_scripts/setup_cell.sh
set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [ ! -d extern/CELL ]; then
    git clone https://github.com/hheidrich/CELL.git extern/CELL
    echo "Cloned CELL to extern/CELL/."
else
    echo "extern/CELL already exists, skipping."
fi
echo "CELL ready. (No installation needed; cell_wrapper.py adds extern/CELL/src to sys.path.)"
