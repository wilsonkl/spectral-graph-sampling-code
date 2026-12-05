#!/usr/bin/env bash
# Clone SKSG (Shine & Kempe, "Generative Graph Models based on Laplacian
# Spectra"), vendor the dependencies upstream does not ship, patch it, and
# compile its MEX files.
# Run from the repo root: bash extern/setup_scripts/setup_sksg.sh
#
# Produces extern/SKSG/ containing spectralGen.m, read_gml, and the compiled
# MEX binaries. Requires MATLAB (with a working C compiler) and curl.
#
# Upstream ships only spectralGen.m + 2 .c files and does not build as
# distributed. Four gaps are closed here; see SKSG_README.md for the evidence:
#   1. heap.{h,c}   -- the "modified" c-minheap the README refers to was never
#                      published; extern/sksg_support/ supplies our own.
#   2. uthash.h     -- referenced but not vendored.
#   3. read_gml     -- MATLAB File Exchange 45741, called by spectralGen.m.
#   4. cplexlp.m    -- spectralGen.m calls IBM CPLEX, an undocumented
#                      dependency whose MATLAB connector IBM discontinued;
#                      we shim it onto linprog (Optimization Toolbox).
#   5. sksg_fixes.patch -- restores a missing brace and an undefined min(),
#                      without which upstream does not compile at all, and
#                      makes recordSpec emit surviving vertex indices.
# The README also lists "largest component" (FEX 30926), but spectralGen.m
# never calls it, so it is deliberately not fetched.
set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

SKSG=extern/SKSG
SUPPORT=extern/sksg_support
SCRIPTS=extern/setup_scripts

UTHASH_URL=https://raw.githubusercontent.com/troydhanson/uthash/master/src/uthash.h
READ_GML_URL=https://www.mathworks.com/matlabcentral/mlc-downloads/downloads/submissions/45741/versions/1/download/zip

# --- 1. clone + patch ------------------------------------------------------
# Staged in a temp dir and moved into place only once patched, so an
# interrupted run cannot leave a clone that later re-runs would skip while
# still unpatched.
if [ ! -d "$SKSG" ]; then
    STAGE="$(mktemp -d)"
    trap 'rm -rf "$STAGE"' EXIT
    git clone --depth=1 https://github.com/alanadakotashine/spectral_generation.git \
        "$STAGE/SKSG"
    rm -rf "$STAGE/SKSG/.git"
    patch -p1 -d "$STAGE/SKSG" < "$SCRIPTS/sksg_fixes.patch"
    mv "$STAGE/SKSG" "$SKSG"
    echo "Cloned and patched SKSG to $SKSG/."
else
    echo "$SKSG already exists, skipping clone/patch."
fi

# --- 2. uthash.h -----------------------------------------------------------
if [ ! -f "$SKSG/uthash.h" ]; then
    curl -sfL -o "$SKSG/uthash.h" "$UTHASH_URL"
    echo "Fetched uthash.h."
fi

# --- 3. our heap + build script -------------------------------------------
# Copied rather than symlinked so extern/SKSG/ stays a self-contained build dir
# (it is gitignored; extern/sksg_support/ is the tracked source of truth).
cp "$SUPPORT/heap.h" "$SUPPORT/heap.c" "$SUPPORT/build_mex.m" \
   "$SUPPORT/cplexlp.m" "$SUPPORT/sksg_run.m" "$SKSG/"

# --- 4. read_gml (File Exchange 45741) ------------------------------------
# Downloads without a MathWorks login. Ships read_gml.m + get_adjacency_matrix.m,
# both called by spectralGen.m.
if [ ! -f "$SKSG/read_gml.m" ]; then
    ZIP="$(mktemp -d)/read_gml.zip"
    curl -sfL -o "$ZIP" "$READ_GML_URL"
    unzip -oq "$ZIP" -d "$SKSG"
    rm -rf "$(dirname "$ZIP")"
    echo "Fetched read_gml (FEX 45741)."
fi

for f in read_gml.m get_adjacency_matrix.m uthash.h heap.c heap.h; do
    [ -f "$SKSG/$f" ] || { echo "ERROR: missing $SKSG/$f" >&2; exit 1; }
done

# --- 5. compile MEX --------------------------------------------------------
echo "Compiling MEX files..."
matlab -batch "cd('$REPO_ROOT/$SKSG'); build_mex"

echo "SKSG ready in $SKSG/."
