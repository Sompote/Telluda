#!/bin/sh
# Rebuild figures and manu.pdf
cd "$(dirname "$0")" && python3 make_figs.py && python3 make_arch.py && tectonic manu.tex && python3 make_overview.py && python3 make_connflow.py && tectonic manu2.tex
