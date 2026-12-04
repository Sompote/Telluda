#!/bin/sh
# Rebuild figures and manu.pdf
cd "$(dirname "$0")" && python3 make_figs.py && python3 make_arch.py && tectonic manu.tex
