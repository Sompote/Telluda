#!/bin/sh
# Run Tellus3D's factorbench (built unmodified from ~/ENV3/Tellus/Tellus3D into tellus3d/target)
# with telluda standing in for the CUDA runtime and cuDSS.
# usage: tellus3d/run.sh K.bin MODE[,MODE...]     modes: cpu, gpu64, gpu32
D="$(cd "$(dirname "$0")/.." && pwd)"
C="$D/target/release"
export TELLUS3D_CUDART="$C/libtelluda.dylib" TELLUS3D_CUDSS="$C/libtelluda.dylib"
exec "$D/tellus3d/target/release/examples/factorbench" "$@"
