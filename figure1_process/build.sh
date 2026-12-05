#!/usr/bin/env bash
# Build Figure 1's TikZ flowchart, as PDF and PNG.
#
# Requires latexmk and pdftoppm (poppler-utils).
# The upstream repo's version of this script also copied the output into the
# manuscript's figs/ directory; the manuscript is not part of this release, so
# that step is omitted here.
set -e
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

latexmk -pdf -interaction=nonstopmode "sgs_flowchart.tex"
pdftoppm -png -r 300 -singlefile "sgs_flowchart.pdf" "sgs_flowchart"

echo "Built: sgs_flowchart.pdf, sgs_flowchart.png"
