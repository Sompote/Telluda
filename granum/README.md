# Granum on Telluda

Granum is a private discrete element code, so its source is not in this repository. The test used a copy of
its solver crate in `granum/dem` with one edit in `src/cuda.rs`: the check that refuses CUDA outside Linux and
Windows is lifted when `TELLUSDEM_NVRTC` is set.

`run.sh <example> [args]` runs an example built from that copy (into `granum/target`) with Telluda standing in
for the CUDA driver and NVRTC:

```sh
cd granum/dem && CARGO_TARGET_DIR=../target cargo build --release --example chung_ooi --example bench_cuda --example t2
granum/run.sh chung_ooi /tmp/out
```

The benchmark outputs behind the paper's Granum table and figure are in `paper/data`.
