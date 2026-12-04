#!/bin/sh
# Run a Granum example binary (built from granum/dem) against telluda instead of NVIDIA CUDA.
# usage: granum/run.sh <example> [args...]
D="$(cd "$(dirname "$0")/.." && pwd)"
C="$D/target/release"
export DYLD_LIBRARY_PATH="$C" TELLUSDEM_NVRTC="$C/libtelluda.dylib" TELLUSDEM_CUDA_GRAPH=0
ex="$1"; shift
exec "$D/granum/target/release/examples/$ex" "$@"
