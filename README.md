# Telluda

Telluda connects programs written for NVIDIA GPUs to the GPU of an Intel-based Mac, without changes inside
them. A program plugs in at one of three points:

| Connection point | For programs that ... | Example here | What the user changes |
|---|---|---|---|
| CUDA driver interface, NVRTC, CUDA runtime | bring their own CUDA kernels | Granum, discrete elements | nothing (library path) |
| cuDSS interface | call NVIDIA's sparse direct solver | Tellus3D, finite elements | nothing (library path) |
| PyTorch backend `telluda_torch` | are PyTorch models | Ultralytics YOLOv8n | one line: `model = telluda_torch.compile(model)` |

The first two are one dynamic library in Rust that is reachable under NVIDIA's library names; it translates PTX
kernels into Metal Shading Language and carries its own sparse Cholesky solver. The third is a Python package
that runs the graph of an unmodified model as CUDA kernels through the first. Work runs on the Mac's GPU through
Apple Metal, or on idle CPU cores.

![Overall benchmark: Granum, Tellus3D and YOLOv8n through Telluda against the same programs on the CPU](docs/img/fig0_overview.png)

| Program, unchanged inside | Connection point | On the CPU | Through Telluda | Ratio | Agreement with the CPU run |
|---|---|---|---|---|---|
| Granum, 23,599 particles | CUDA driver interface | 2.26 M particle-steps/s (16 threads) | 12.8 M | 5.7 | within 2.4e-3 on four impact benchmarks |
| Tellus3D, 333,234 unknowns | cuDSS | 47.6 s | 14.4 s (factorisation) | 3.3 | residual 1.1e-15 after refinement |
| YOLOv8n inference, 640 x 640 | PyTorch backend | 101 ms | 12.3 ms | 8.2 | within 1.6e-3 of a largest value of 640 |
| YOLOv8n training step, batch 4 at 320 x 320 | PyTorch backend | 476 ms | 198 ms | 2.4 | 183 gradient tensors within 1.8e-5 |

Read these with four qualifications. The CPU is the reference because it is what these programs otherwise use
on this machine, not because it is the strongest competitor: Granum's own wgpu engine reaches 23.0 M
particle-steps/s, ONNX Runtime runs the exported network in 31.7 ms and PyTorch's Metal backend in 42.8 ms.
The sparse factorisation is about 70 times slower than NVIDIA's solver on a current NVIDIA card. The training
ratio was measured under load and is expected nearer 1.5 to 2 on an idle machine. Everything was measured on
one machine: a 16-inch MacBook Pro, Intel Core i9-9880H, 32 GB, Radeon Pro 5500M 8 GB, macOS 14.4.1.

This is a research prototype that covers what the tested programs needed, not a complete CUDA. The paper is
[`paper/manu2.pdf`](paper/manu2.pdf), "Telluda: connecting CUDA, cuDSS and PyTorch programs to Apple Metal".

![Architecture of Telluda in four layers](docs/img/fig_arch.png)

*Unmodified host programs (layer 1) plug into the connection points (layer 2): the CUDA interfaces that Telluda
exports and the PyTorch backend. The core (layer 3) translates kernels, keeps device memory, supplies double
precision and a sparse solver, and routes every launch. The work runs on the Metal GPU or on host cores (layer 4).*

## Contents

- [What it does and what it does not](#what-it-does-and-what-it-does-not)
- [Results at a glance](#results-at-a-glance)
- [Build](#build)
- [Using it with a CUDA program](#using-it-with-a-cuda-program)
- [Using it with a PyTorch model](#using-it-with-a-pytorch-model)
- [How it works](#how-it-works)
- [Workloads and benchmarks](#workloads-and-benchmarks)
- [Settings](#settings)
- [Metal behaviour that shaped the design](#metal-behaviour-that-shaped-the-design)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Paper](#paper)
- [License](#license)

## What it does and what it does not

| A program that ... | Runs on Telluda? | How |
|---|---|---|
| ships its own CUDA kernels as PTX and calls the driver API | yes | PTX is translated to Metal |
| compiles CUDA C at run time through NVRTC (Granum) | yes | clang (NVPTX target) behind the NVRTC entry points |
| calls cuDSS for a sparse SPD solve (Tellus3D) | yes | Telluda's own sparse Cholesky behind the cuDSS interface |
| is an unmodified PyTorch model (Ultralytics YOLOv8n), inference or training | yes | `telluda_torch.compile(model)`: the model's graph runs as CUDA kernels |
| is written as CUDA kernels driven from Python (the kernel-study programs in `yolo/`) | yes | driver API through `ctypes` |
| expects `device="cuda"` inside PyTorch, or cuDNN, cuBLAS, TensorRT | **no** | closed NVIDIA libraries; no macOS CUDA build of PyTorch exists (use the backend above) |
| needs double-precision `sin`, `exp`, `log`, `pow` in a kernel | **no** | not implemented |
| needs calls to non-inlined device functions | **no** | kernels must inline fully |

## Results at a glance

All on the Radeon Pro 5500M unless stated. Timings moved by up to a factor of two with other load on the
machine, so only numbers from the same session compare.

| Workload | Check | Speed |
|---|---|---|
| 16 test kernels (float, double, atomics, shared memory, loops) | identical to a CPU reference | — |
| Software doubles (`softfloat64`) | 0 mismatches in 20 million operand sets per operation | `daxpy` 1.4 ms, `dnorm` 4.8 ms for 4 M elements |
| Granum (discrete elements) | CPU engine vs CUDA engine within 2.4e-3 on four impact benchmarks | 5.7x a 16-thread CPU at 23,599 particles |
| Tellus3D (sparse Cholesky, 333,234 unknowns) | residual 1.1e-15 after refinement | factorisation 14.4 s vs 47.6 s on 16 CPU threads |
| YOLOv8n, unmodified, through the PyTorch backend: inference | output within 1.6e-3 of PyTorch CPU | 12.0-12.3 ms/image; ONNX Runtime CPU 31.7 ms, PyTorch MPS 42.8 ms, PyTorch CPU 101 ms |
| YOLOv8n, unmodified, through the PyTorch backend: training | 183 gradient tensors within 1.8e-5 | step 191-278 ms vs 383-658 ms PyTorch CPU (2.0-2.4 times) |
| Kernel study: YOLOv8n rewritten as a CUDA program (`yolo/`) | same 5 detections as ONNX Runtime; 126 gradients within 2e-5 | inference 12.6-13.3 ms; training step 133-183 ms |

## Build

Requirements: macOS on an Intel Mac with a Metal GPU, Rust (stable), Xcode Command Line Tools.

```sh
cargo build --release          # target/release/libtelluda.dylib
# the CUDA library names that host programs look for point at the same file
cd target/release && for l in libcuda.dylib libcuda.so.1 libnvrtc.so libcudart.so.12 libcudss.so.0; do ln -sf libtelluda.dylib $l; done
```

`cargo build --release --examples` builds only the examples and does **not** refresh the dylib.

Two external tools are optional and are found at run time:

| Tool | Needed for | Where Telluda looks |
|---|---|---|
| clang with the NVPTX target (LLVM 15.0.7 was used) | NVRTC, i.e. compiling CUDA C to PTX | `TELLUDA_CLANG`, else `toolchain/*/bin/clang++` in this folder. Homebrew has no LLVM bottle for Intel macOS 14; the official `clang+llvm-15.0.7-x86_64-apple-darwin21.0` release works. |
| METIS (`libmetis.dylib`, 32-bit indices) | nested-dissection ordering in the sparse solver | `TELLUDA_METIS`, else `/usr/local/lib`, `/opt/homebrew/lib`. Without it the solver falls back to AMD, which needs about twice the memory on 3D meshes. |

Tests:

```sh
cargo test --release -- --nocapture                      # 9 kernels from hand-written PTX, on the GPU
TELLUDA_PTX=basic.ptx cargo test --release               # 6 of the 7 kernels compiled by clang
cargo run --release --example reduce_stress              # the seventh (reduce42), 2,000 launches
TELLUDA_ROUTE=cpu cargo test --release                   # the same on host cores
clang++ -O2 -std=c++17 -ffp-contract=off tests/softfloat_cpu.cpp -o tests/softfloat_cpu && ./tests/softfloat_cpu
```

## Using it with a CUDA program

A program that loads CUDA with `dlopen` needs only to find Telluda under the name it asks for:

```sh
export DYLD_LIBRARY_PATH=/path/to/telluda/target/release     # libcuda.so.1, libnvrtc.so, ... resolve here
./my_cuda_program
```

A program that links at build time uses the header in `include/` (a subset of `cuda.h`):

```sh
clang -O2 -Iinclude examples/daxpy.c -Ltarget/release -lcuda -Wl,-rpath,@executable_path/../target/release -o examples/daxpy
./examples/daxpy kernels/hand.ptx      # 4 million doubles: y = a*x + y, checked bit for bit against CPU fma
```

Kernel source compiled outside NVRTC uses `include/telluda_cuda.h` in place of NVIDIA's headers:

```sh
toolchain/*/bin/clang++ -x cuda --cuda-device-only -nocudainc -nocudalib -fms-extensions -O2 \
    -mllvm -inline-threshold=100000 -Iinclude -S kernels/basic.cu -o kernels/basic.ptx
```

Entry points that exist: `cuInit`, `cuDeviceGet*`, `cuCtxCreate/Destroy/Synchronize`, `cuMemAlloc/Free/GetInfo`,
`cuMemcpyHtoD/DtoH/DtoD` (and `Async`), `cuMemsetD8/D32`, `cuModuleLoad/LoadData/Unload/GetFunction/GetGlobal`,
`cuLaunchKernel`, `cuStream*` (serial), `cuMemHostAlloc`; `nvrtcCreateProgram/CompileProgram/GetPTX/GetProgramLog`;
`cudaMalloc/Free/Memcpy/DeviceSynchronize`; `cudssCreate/ConfigCreate/DataCreate/MatrixCreateCsr/MatrixCreateDn/Execute/DataGet`.
Stream capture and graphs return "not supported". Two extensions report on Telluda itself:
`telludaLastError(buf, len)` and `telludaRouterStats(buf, len)`.

## Using it with a PyTorch model

PyTorch for macOS has no CUDA build, so a PyTorch program never calls a CUDA library. `telluda_torch` is the
route by which it reaches Telluda: it takes the graph that PyTorch produces for a model and runs it as kernels.

```python
import sys; sys.path.insert(0, "/path/to/telluda/connect")
import telluda_torch
model = telluda_torch.compile(model)     # the model object, its loss and the optimiser stay as they are
```

```sh
cd yolo                                              # the folder with yolov8n.pt (see section 5 for the venv)
venv/bin/python ../connect/bench_yolo.py 12          # inference against PyTorch CPU, PyTorch MPS, ONNX Runtime
venv/bin/python ../connect/test_yolo_train.py 10     # training steps against PyTorch CPU, with a gradient check
TELLUDA_TORCH_VERBOSE=1 venv/bin/python ../connect/test_yolo_infer.py   # reports what runs on the GPU and on the CPU
```

Operations without a kernel stay in PyTorch on the CPU, so a model is never rejected. For training, compute the
gradient before the same model runs forward again (saved activations stay in device memory).

## How it works

![Path of a kernel through Telluda](docs/img/fig1_pipeline.png)

**PTX in, Metal out** (`src/ptx.rs`, `src/msl.rs`). PTX is the assembly every CUDA compiler emits. It is small and
regular, so one translator serves any front end, and C++ itself is left to clang. Each PTX entry becomes one Metal
kernel function; a CUDA block maps to a Metal thread group and the grid to the thread-group grid.

**Linear device memory** (`src/rt.rs`). The whole CUDA address space is one Metal buffer and a device pointer is a
byte offset into it, so pointer arithmetic and pointers stored in memory work unchanged. Shared (`__shared__`) and
stack memory carry a tag in the top two address bits so generic PTX loads still resolve. Every access goes through
32-bit words with bit-casts; differently typed pointers to the same bytes let the Metal compiler reorder accesses.

**Exact doubles** (`shaders/softfloat64.h`). Metal has no `double`. IEEE-754 binary64 add, subtract, multiply,
divide, square root, fused multiply-add, compare and convert are computed on 64-bit integers, round-to-nearest-even.
The file compiles both as C++ and as Metal, so the CPU test checks the code the GPU runs. On the CPU route the
hardware FPU is used instead.

**Structured control flow** (`src/cfg.rs`). PTX has arbitrary branches and Metal has none. Blocks are laid out so
that every natural loop is contiguous; a loop becomes `while (true) { ... break; }` and every other forward branch
targets the end of a `do { ... } while (false);` scope. A dispatch loop (`switch` in `while`) remains as fallback
for irreducible graphs only.

**Atomics.** 32-bit integer atomics map directly, float atomics use a compare-and-swap loop, and 64-bit atomics use
an address-hashed lock table whose steps are chained on the values returned, because GPU writes complete
asynchronously.

**Job router** (`src/rt.rs`, `src/cpu.rs`, `src/cap.rs`). The translated Metal source also compiles as C++ through
a 77-line prelude, so the same kernel can run on host threads. Device memory exists twice at the same offsets, a
private GPU buffer and a host mirror, and each allocation records which copy is current. For every large launch
the router predicts the time on each device from the speed it has measured for that kernel, the number of idle
cores (from the system's CPU tick counters, one core held in reserve) and the bytes that would have to move, and
takes the smaller. Kernels with `__syncthreads` always run on the GPU.

**Sparse direct solver** (`src/dss.rs`, `shaders/dss.metal`, `src/cudss.rs`). Analysis on the host: nested
dissection (METIS) on a compressed graph, elimination tree, Gilbert-Ng-Peyton column counts, supernodes, a level
schedule. Factorisation on the GPU in single precision: supernodal Cholesky level by level, blocked panels,
16 x 16 tiled updates for wide supernodes, atomic adds into ancestors. Solve on the host; an FP64 request is served
by double-precision iterative refinement and fails cleanly (so the caller can fall back) if the residual stays
above 1e-9.

## Workloads and benchmarks

### 1. Test kernels

`kernels/hand.ptx` (9 kernels, written by hand in the compiler's layout) and `kernels/basic.ptx` (7 kernels,
clang output of `kernels/basic.cu`) are launched through the driver API and compared with a CPU reference.

| Kernel | Exercises | Result |
|---|---|---|
| `saxpy`, `daxpy` | float and double fused multiply-add | 100,000 of 100,000 bit-identical |
| `dnorm` | double multiply, sqrt, divide, abs | 100,000 of 100,000 bit-identical |
| `block_sum` | shared memory, barriers, tree reduction | 391 of 391 blocks bit-identical |
| `reduce42` | 43 kB shared memory, stack array | 2,000 of 2,000 launches bit-identical |
| `histogram`, `accum` | 32-bit, 64-bit, double and float atomics | exact sums |
| `collatz`, `mix`, `localtest` | loops, conversions, stack arrays, globals | all equal |

Fixed costs (`cargo run --release --example overhead`): one launch and wait 0.18 ms; a write, six launches and a
read 0.48 ms. Cost of software doubles on 4 M elements (`--example fpcost`): `saxpy` 0.63 ms (native float),
`daxpy` 1.37 ms, `dnorm` 4.76 ms.

### 2. Granum: discrete element method

Granum compiles 906 lines of CUDA C at run time and runs 13 kernels. Its kernel source is unchanged; the test
used a copy of its solver crate with one edit (the "CUDA is for Linux and Windows" check is lifted when
`TELLUSDEM_NVRTC` is set). Granum is a private code, so that copy (`granum/dem`) is not in this repository;
the commands below apply where it is present, and the benchmark outputs are in `paper/data`.

```sh
cd granum/dem && CARGO_TARGET_DIR=../target cargo build --release --example chung_ooi --example bench_cuda --example t2
granum/run.sh chung_ooi /tmp/out        # Chung and Ooi (2011) impact benchmarks, CPU engine and CUDA engine
granum/run.sh bench_cuda 20000          # speed of the CPU, wgpu and CUDA engines
```

| Chung and Ooi test | Quantities | Largest CPU-vs-GPU relative difference |
|---|---|---|
| 1: two glass spheres, elastic | 4 | 1.1e-5 |
| 2: sphere on a rigid plane | 4 | 8.8e-4 |
| 3: restitution 0 to 1 | 11 | 2.5e-5 |
| 4: oblique impact, 17 angles | 3 per angle | 2.4e-3 |

<img src="docs/img/fig2_test2.png" width="440" alt="Wall force in test 2, CPU engine and CUDA engine on Telluda">

*Test 2: wall force from Granum's CPU engine and from its CUDA engine on the Radeon, and their difference.*

<img src="docs/img/fig3_speed.png" width="440" alt="Throughput of the three Granum engines">

| Particles | CPU, 16 threads | Granum's wgpu engine | CUDA engine on Telluda |
|---|---|---|---|
| 2,368 | 1,070 us/step | 179 us/step | 336 us/step |
| 23,599 | 10,460 us/step | 1,028 us/step | 1,849 us/step |

Structured control flow decided this workload: with the dispatch loop the contact-force kernel took 15 ms per
launch, with structured code 0.5 ms. Only the sphere and wall paths are exercised; the clay, bond and
pore-pressure kernels compile but were not run.

### 3. Job router

```sh
TELLUDA_ROUTE=auto TELLUDA_STATS=1 ./my_program          # placement report at context destroy
cargo run --release --example router 200                 # the workload below
```

<img src="docs/img/fig4_router.png" width="440" alt="Time per launch on the GPU route, the CPU route and with the router">

200 launches of 4 M elements per kernel, one session:

| Kernel | GPU route | CPU route | Router | Share of work the router put on the CPU |
|---|---|---|---|---|
| `saxpy` (float) | 0.47 ms | 2.22 ms | 0.77 ms | 1.5 % |
| `daxpy` (double) | 1.44 ms | 3.90 ms | 1.96 ms | 2.9 % |
| `dnorm` (double, sqrt, divide) | 7.72 ms | 5.41 ms | 6.16 ms | 81.9 % |

With 12 of 16 cores kept busy by other processes the CPU route dropped from 12 threads to 1, and the router sent
94 % of the `dnorm` work back to the GPU. The router pays off only for kernels that are slow on the GPU (software
doubles). It gave no gain for Granum, and splitting one launch across both devices (`TELLUDA_HEAP=shared`) was
slower overall, because a GPU buffer in shared storage made the Radeon 2.5 to 10 times slower.

### 4. Tellus3D: sparse Cholesky behind cuDSS

Tellus3D has no kernels of its own; its GPU path calls cuDSS. It runs unmodified with two environment variables.

```sh
tellus3d/run.sh K.bin cpu,gpu32,gpu64       # Tellus3D's own factorbench, built unmodified into tellus3d/target
cargo run --release --example dss_test 40   # stand-alone: 40^3 grid Laplacian
cargo run --release --example t3dk info K.bin   # symbolic analysis of a dumped Tellus3D matrix
```

For Tellus3D itself: `TELLUS3D_CUDART` and `TELLUS3D_CUDSS` both set to `target/release/libtelluda.dylib`.

![Factorisation rate against size, and factorisation time against Tellus3D's CPU solver](docs/img/fig5_dss.png)

Real stiffness matrix, 333,234 unknowns, 13.9 million stored entries, one run each:

| Solver | Analysis | Factorisation | One solve | Residual |
|---|---|---|---|---|
| Tellus3D Cholesky, 16 CPU threads, FP64 | 1.6 s | 47.6 s | 0.51 s | 2.5e-15 |
| Telluda, Radeon Pro 5500M, FP32 factor | 3.5 s | 14.4 s | 1.4 s | 1.1e-15 after refinement |
| cuDSS, NVIDIA RTX 5090, FP32 (earlier record) | 1.2 s | 0.20 s | 0.007 s | 1.1e-15 after refinement |

Grid Laplacians (nested dissection, second factorisation):

| Unknowns | Factor entries | Factorisation | GFLOP/s |
|---|---|---|---|
| 27,000 | 4.1e6 | 0.139 s | 18.6 |
| 64,000 | 1.5e7 | 0.493 s | 33.6 |
| 125,000 | 3.7e7 | 1.289 s | 49.4 |
| 216,000 | 8.9e7 | 5.851 s | 39.6 |

Not supported: symmetric indefinite matrices (consolidation), hybrid memory mode, factors above one Metal buffer
(3.5 GB). With AMD ordering the real matrix needs 4.0 GB and does not fit; with METIS it needs 2.0 GB.

### 5. Kernel study: YOLOv8n rewritten as a CUDA program (ablation)

`yolo/cuyolo.py` runs YOLOv8n from its ONNX export without PyTorch: 234 operations of 14 kinds as CUDA C kernels
(`yolo/kernels.cu`), launched from Python. Three methods are taken from TensorRT: fusion and memory planning
(104 launches per image instead of 156), per-layer timing of six convolution kernels with the fastest kept in
`yolo/yolov8n.plan.json`, and one shape-specialised kernel per convolution layer.

Two further steps brought the time from 35 ms to 13 ms per image. **Row tiling**: one thread computes four pixels
of an output row for four or eight output channels, keeps the 16 or 32 sums in registers, and reads each input
row segment once per input channel and kernel row. Threads are ordered channel-major, so a wave of threads shares
its weights and reads consecutive input values. The packed four-channel layout of mobile inference engines was
measured too and was slower on this card (`cargo run --release --example convbench`). **Launch replay**: once
shapes and kernel choices are settled, the launch list of one inference is recorded and replayed.

```sh
python3 -m venv --system-site-packages yolo/venv && yolo/venv/bin/pip install ultralytics onnxruntime "numpy<2"
# the model and the test image are not in the repository: export them once with Ultralytics
cd yolo && venv/bin/python -c "from ultralytics import YOLO; from ultralytics.utils import ASSETS; import shutil; YOLO('yolov8n.pt').export(format='onnx', opset=12, simplify=True, imgsz=640); shutil.copy(str(ASSETS / 'bus.jpg'), 'bus.jpg')" && cd ..
yolo/venv/bin/python yolo/cuyolo.py 20          # CUYOLO_RETUNE=1 repeats the tuning
```

![Convolution kernels compared, and four inference engines](docs/img/fig6_yolo.png)

| Engine (640 x 640, quiet machine) | Time per image |
|---|---|
| Telluda, row tiling + replay (4 runs, medians of 50 images) | 12.5 to 13.3 ms |
| ONNX Runtime 1.22, CPU (same 4 runs) | 24.8 to 30.6 ms |
| Telluda before row tiling (specialised kernels) | 34.7 to 36.0 ms |

| Engines taking turns in one process (medians of 60 images) | Time per image | Ratio |
|---|---|---|
| Telluda on the Radeon | 13.2 ms | 1.0 |
| PyTorch 2.2.2, MPS, same GPU | 39.0 ms | 3.0 |
| ONNX Runtime, CPU | 48.3 ms | 3.7 |
| PyTorch 2.2.2, CPU, 8 threads | 116 ms | 8.8 |

Under a load average near 28 the same comparison gave 48.9, 167, 207 and 719 ms, so the ratio to PyTorch on the
same GPU held (3.0 quiet, 3.4 loaded) while the CPU ratios grew. In the second table the two CPU engines slow each other down. The layers at 20 x 20 and 40 x 40 stay near 0.1 ms
each whatever the kernel, which is why the result is 2.7 times and not more. The same principle rebuilt the training kernels (see section 6).

Same five detections as ONNX Runtime on `bus.jpg`, boxes within 0.5 px, raw outputs within 3.2e-3.

### PyTorch backend `telluda_torch`: the unmodified YOLOv8n (main result)

`connect/telluda_torch` plugs Telluda into existing PyTorch programs without changes inside them. The model, the
loss and the data pipeline stay as they are; one line hands the model to the backend:

```python
import telluda_torch
model = telluda_torch.compile(model)        # an unmodified torch.nn.Module, e.g. YOLO("yolov8n.pt").model
```

![Flow of the PyTorch backend](docs/img/fig_connflow.png)

*Back row, once per graph: the model's graph is captured and every operation is planned. Middle row: each
operation becomes a kernel, part of a fused pattern, a constant uploaded once, or stays in PyTorch on the CPU.
Front row, every call: changed weights are uploaded, the launch list runs on the GPU, saved values stay there,
and outputs are copied when read.*

PyTorch gives the backend the graph of tensor operations of the model, and in training also the graph of its
gradient. The backend runs the operations it has kernels for on the GPU through Telluda's CUDA driver interface
(convolution with batch normalisation and activation fused in, activations, element-wise arithmetic,
concatenation, split, max pooling, nearest upsampling, reshapes) and leaves every other operation to PyTorch on
the CPU, so a model is never rejected for an operation that is missing. Weights are graph inputs and are uploaded
again only when they change.

| Unmodified Ultralytics YOLOv8n, 640 x 640 (`connect/bench_yolo.py`, medians of 60 images) | Load 9 | Load 9 | Load 4.4-6.5 |
|---|---|---|---|
| Telluda connector on the Radeon, all 129 operations on the GPU | 13.5 ms | 15.2 ms | **12.0 ms** |
| ONNX Runtime, CPU | 49.2 ms | 61.9 ms | 31.9 ms |
| PyTorch 2.2.2 MPS, same GPU | 63.3 ms | 75.7 ms | 44.9 ms |
| PyTorch 2.2.2 CPU | 157.5 ms | 201.3 ms | 109.1 ms |

The output differs from PyTorch on the CPU by at most 1.6e-3 where the largest value is about 640. A later run at load 3.3-5.1 gave 12.3, 31.7, 42.8 and 101 ms. Load favours the GPU, so the
last column is the one to quote: 2.7 times faster than ONNX Runtime, 3.7 times faster than PyTorch's Metal
backend on the same GPU and 9.1 times faster than PyTorch on the CPU. The first version of the connector took 26.7 ms; in-place concatenation, lazy
outputs (each returned tensor is copied to the host only when read), constants uploaded once and kernels for
the detection head brought it level with the hand-built engine of section 5 (13.3 ms).

| Training the same model, unmodified, batch 4 at 320 x 320 (`connect/test_yolo_train.py`) | Result |
|---|---|
| loss of the first step | 26.17862 in both |
| 183 gradient tensors against PyTorch | largest relative difference 1.8e-5, median 5.5e-6 |
| ten further SGD steps | both fall from 26.18 to 8.53 |
| time per step, six runs | **191-278 ms through the connector, 383-658 ms in PyTorch on the CPU (2.0-2.4 times)** |
| by phase, one run (connector / PyTorch CPU) | forward 57 / 146 ms, loss 36 / 30 ms, backward 99 / 293 ms, step 198 / 476 ms |

| How the training step got there | Connector | PyTorch CPU, same run |
|---|---|---|
| gradients and batch norm on the CPU | 973 ms | 483 ms |
| values saved for the gradient kept in device memory | 484 ms | 281 ms |
| kernels for batch norm (training mode), its gradient, the convolution gradient, pooling gradient | 276 ms | 301 ms |
| gradients copied to the host in one transfer; one kernel for the SiLU gradient | 242 ms | 359 ms |
| upsampling and its gradient as kernels | 191 ms | 383 ms |
| one shared parameter buffer, weights read in PyTorch's layout | 216-278 ms | 492-658 ms |

All tensor operations of the forward and the gradient graph now run on the GPU. One restriction: the gradient
must be computed before the same model runs forward again, because saved activations stay in device memory and
are overwritten by the next forward pass (`TELLUDA_TORCH_RESIDENT=0` switches this off, at half the speed).
Other limits: the graph is captured by running the model
once per input shape, so data-dependent Python branches are frozen. `torch.compile(model, backend="telluda")`
is registered as well, but PyTorch 2.2's own tracer returns wrong values for Ultralytics' SPPF and C2f blocks
with every backend (it mis-traces `list.extend(generator)`), which is why `telluda_torch.compile` exists.
PyTorch for macOS has no CUDA build, so this connector is the route by which PyTorch programs reach Telluda.
`TELLUDA_TORCH_VERBOSE=1` reports what runs where and `TELLUDA_TORCH_PROFILE=1` times the steps.

### 6. Kernel study: gradient kernels for training (ablation)

`yolo/cutrain.py` and `yolo/train.cu`: forward pass, backward pass and SGD update on the GPU; the YOLO loss is
Ultralytics' own, evaluated on the host for the three head outputs. Batch normalisation is folded into the
convolutions and frozen, so this fine-tunes a pretrained network and does not train from scratch.

**Backward pass, rebuilt.** A profile of one step (launch list replayed by kernel family) showed the weight
gradient at 94 of 118 ms. What limits it is how many separate memory regions one wave of 64 threads touches per
load, not how many loads it makes: a register-block kernel with 3.5 times fewer loads gave no gain, while giving
each thread one output column, so that a wave reads 64 consecutive values, gave 3.5 times.

| Backward pass on the GPU (batch 4 at 320 x 320) | Time |
|---|---|
| sliced kernels, slice index fastest (before) | 118 ms (weight gradient 94, input gradient 23) |
| weight index fastest, 16,384 threads | weight gradient 64 ms |
| register block, input channel fastest | weight gradient 83 ms |
| register block, one column per thread + row-tiled input gradient | 44-47 ms (weight gradient 27, input gradient 9) |

| One training step (medians of 10 steps, 3 runs, load 4-14) | Forward | Backward | Loss (host) | Step |
|---|---|---|---|---|
| Telluda, new kernels + launch replay | 18-25 ms | 62-90 ms | 52-71 ms | 133-183 ms |
| Telluda, earlier kernels (one run) | 73 ms | 184 ms | 91 ms | 350 ms |
| PyTorch 2.2.2 CPU, 8 threads | 117-199 ms | 277-472 ms | 32-58 ms | 437-750 ms |

Switches: `CUTRAIN_WT`, `CUTRAIN_COL`, `CUTRAIN_ROW_X`, `CUTRAIN_ROW`, `CUTRAIN_REPLAY` (all on), `CUTRAIN_SPREAD`.

```sh
yolo/venv/bin/python yolo/check_train.py                               # forward and all 126 gradients vs PyTorch
yolo/venv/bin/python yolo/train_demo.py 100 coco8.yaml 320 4 0.00005   # training, mirrored in PyTorch
yolo/venv/bin/python yolo/bench_train.py 10                            # time per phase, vs PyTorch on the CPU
yolo/venv/bin/python yolo/repeat_check.py 40                           # determinism of the passes
```

<img src="docs/img/fig7_train.png" width="440" alt="Training loss on Telluda and in PyTorch, and their relative difference">

| Check (batch of 4 at 320 px) | Result |
|---|---|
| Head outputs vs PyTorch | within 7.6e-5 |
| Loss on the first batch | 13.3807 in both |
| 126 gradient tensors vs autograd | within 2.1e-5 relative |
| 100 SGD steps on `coco8` | loss 13.38 to 9.65; PyTorch on the same batches 9.75 |

| Three alternating runs on a loaded machine | Backward | Whole step |
|---|---|---|
| Telluda, first gradient kernels (`CUTRAIN_FAST=0`) | 694 to 856 ms | 865 to 1,066 ms |
| Telluda, restructured gradient kernels | 320 to 406 ms | 494 to 613 ms |
| PyTorch 2.2.2 CPU, same runs | 442 to 550 ms | 727 to 872 ms |

The recipe is a demonstration only: on four validation images mAP50 fell from 0.618 (pretrained) to 0.356
(0.364 in PyTorch with the same recipe). On a quiet machine the first kernels took 446 ms per step against
286 ms for PyTorch; the restructured kernels were not timed in a quiet session. A learning rate of 2e-3 diverges
in both engines without batch normalisation.

## Settings

Environment variables read by the library:

| Variable | Default | Meaning |
|---|---|---|
| `TELLUDA_ROUTE` | `gpu` | `gpu`: every launch on the GPU; `cpu`: on idle host cores where possible; `auto`: router |
| `TELLUDA_HEAP` | two copies | `shared`: one shared buffer, so a launch may be split across devices (GPU much slower on it) |
| `TELLUDA_HEAP_MB` | 1024 | size of the device address space (at most 3,584 on the 5500M) |
| `TELLUDA_DEVICE` | discrete GPU | substring of a Metal device name, e.g. `intel` |
| `TELLUDA_CPU_THREADS`, `TELLUDA_CPU_RESERVE` | all cores, 1 | cap on host threads; cores kept free |
| `TELLUDA_TRACK` | on | `off`: treat every launch as touching all allocations |
| `TELLUDA_STATS`, `TELLUDA_PROFILE`, `TELLUDA_DEBUG` | off | placement report; per-launch timing; solver and launch trace |
| `TELLUDA_DUMP` | — | folder that receives the generated Metal and C++ source |
| `TELLUDA_CLANG`, `TELLUDA_CLANG_FLAGS` | `toolchain/` | clang++ with NVPTX for NVRTC; extra flags |
| `TELLUDA_HOST_CXX`, `TELLUDA_CACHE` | `/usr/bin/clang++`, `~/Library/Caches/telluda` | host compiler and cache of CPU builds |
| `TELLUDA_METIS`, `TELLUDA_ORDER` | search, `metis` | METIS library path; `amd` forces minimum degree |
| `TELLUDA_DISPATCH`, `TELLUDA_MSL_OVERRIDE`, `TELLUDA_COUNT`, `TELLUDA_QUIET` | off | translator debugging: force the dispatch loop, substitute Metal source, count loop passes, silence errors |

The YOLO programs read `CUYOLO_CONV` (`auto`, `direct`, `direct4`, `direct8`, `direct16`, `tiled`, `spec`),
`CUYOLO_RETUNE`, `CUYOLO_CUDA` / `CUYOLO_NVRTC` (library paths, to run on NVIDIA's libraries; not tried),
`CUTRAIN_FAST`, `CUTRAIN_SPREAD` (threads per layer in the weight gradient, best at 4096), `CUTRAIN_BLOCK`.

## Metal behaviour that shaped the design

Observed on the Radeon Pro 5500M under macOS 14.4.1; each first showed up as wrong results.

| Observation | Response |
|---|---|
| A `switch` inside a loop costs about the whole kernel body per pass | rebuild loops and block scopes (`src/cfg.rs`) |
| Wrong values with `switch` fall-through into a loop target, and with stores to an uninitialised stack array | no fall-through; stack arrays zero-initialised |
| Differently typed pointer accesses to the same bytes are reordered | all accesses through `uint` words with bit-casts |
| Device writes and unused-result atomics complete asynchronously; plain reads may be stale | lock steps are atomic exchanges chained on returned values |
| The default shading-language version follows the SDK the *host program* was built with | the runtime requests version 3.0 explicitly |

## Limitations

- One machine, mostly single timing runs, no comparison against an NVIDIA GPU for the translated kernels.
- No calls to user device functions; only single-precision math calls are mapped; no double `sin`/`exp`/`log`/`pow`.
- No cuBLAS, cuSOLVER, cuDNN, textures, stream capture; the CUDA runtime and cuDSS parts are what one program uses.
- One heap buffer of at most 3.5 GB; shared memory must have a compile-time size.
- Router: barrier kernels are GPU-only; a launch is split only with the shared buffer and without atomics; allocation
  tracking assumes kernels reach memory through their arguments; math functions differ in the last bits by route.
- Sparse solver: positive definite only; double precision by refinement; solves on the host; needs METIS for large 3D meshes.
- PyTorch backend: one tested model; a small set of operations on the GPU (others fall back to the CPU); data-dependent
  Python branches are frozen at the first run; the gradient must be taken before the next forward pass; a full
  Ultralytics `train` or `predict` command has not been run through it, only the model, the loss and the optimiser.
- Kernel study (`yolo/`): one model, one image for inference, eight images for training, frozen batch normalisation.
- Intel UHD 630: contended 64-bit and float atomics timed out in an early build and were not retested.
- One Granum run returned wrong wall forces on a build that was correct in 17 later runs; never reproduced or explained.

## Repository layout

| Path | Content |
|---|---|
| `src/ptx.rs`, `src/msl.rs`, `src/cfg.rs` | PTX parser, PTX to Metal translator, control-flow structuring |
| `src/rt.rs`, `src/cpu.rs`, `src/cap.rs` | runtime and job router, CPU backend, idle-core monitor |
| `src/capi.rs`, `src/nvrtc.rs`, `src/cudss.rs` | driver API, NVRTC, CUDA runtime and cuDSS entry points |
| `src/dss.rs`, `shaders/dss.metal` | sparse Cholesky: analysis, GPU kernels, host solve and refinement |
| `shaders/softfloat64.h`, `shaders/cpu_prelude.h` | software doubles (C++ and Metal); prelude that compiles Metal source as C++ |
| `include/` | `cuda.h` subset for host programs, `telluda_cuda.h` for kernel source |
| `kernels/`, `tests/`, `examples/` | test kernels, GPU and softfloat tests, small benchmarks and tools |
| `connect/telluda_torch/` | the PyTorch backend (graph planner, kernels, gradient kernels); `connect/*.py` are its tests and benchmarks |
| `granum/`, `tellus3d/` | launch scripts for the two connected simulation codes |
| `yolo/` | the stand-alone YOLOv8n programs of the kernel study (ablation) |
| `paper/` | manuscripts (`manu2.tex`/`manu2.pdf` current, `manu.tex`/`manu.pdf` earlier arrangement), figure scripts, benchmark data; `paper/build.sh` rebuilds both |
| `docs/img/` | the figures used on this page |

Not in the repository: `toolchain/` (LLVM), `target/` folders, `yolo/venv`, the YOLO model files and test image,
the generated test matrices (`tellus3d/k`, made by `cargo run --release --example t3dk grid 30 out.bin`), and the
Granum source copy (`granum/dem`).

## Paper

[`paper/manu2.pdf`](paper/manu2.pdf): "Telluda: connecting CUDA, cuDSS and PyTorch programs to Apple Metal"
(draft of 5 December 2026, version 2). It opens with the overall benchmark, presents the three connected programs
as the main results, and reports the job router and the stand-alone kernel studies as ablation studies. Its 32
references were checked against Crossref and arXiv. `paper/manu.pdf` is the earlier arrangement of the same
material. The figures on this page are generated by `paper/make_overview.py`, `paper/make_figs.py` and
`paper/make_arch.py`; `paper/data/` holds the benchmark outputs behind them.

## License

Telluda is released under the MIT License (see `LICENSE`).

The programs in `yolo/` import the Ultralytics package and use its YOLOv8n weights at run time. Those are
separate works under their own licence (AGPL-3.0) and are not included in this repository. METIS and LLVM, which
Telluda can call at run time, are also separate works under their own licences.
