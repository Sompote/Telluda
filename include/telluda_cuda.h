// Minimal CUDA kernel-side header for clang's CUDA mode without the NVIDIA SDK.
#pragma once
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__   __attribute__((host))
#define __shared__ __attribute__((shared))
#define __forceinline__ __attribute__((always_inline)) inline
struct __cm_tid  { __declspec(property(get=gx)) unsigned x; __declspec(property(get=gy)) unsigned y; __declspec(property(get=gz)) unsigned z;
  __device__ unsigned gx() const { return __nvvm_read_ptx_sreg_tid_x(); } __device__ unsigned gy() const { return __nvvm_read_ptx_sreg_tid_y(); } __device__ unsigned gz() const { return __nvvm_read_ptx_sreg_tid_z(); } };
struct __cm_ntid { __declspec(property(get=gx)) unsigned x; __declspec(property(get=gy)) unsigned y; __declspec(property(get=gz)) unsigned z;
  __device__ unsigned gx() const { return __nvvm_read_ptx_sreg_ntid_x(); } __device__ unsigned gy() const { return __nvvm_read_ptx_sreg_ntid_y(); } __device__ unsigned gz() const { return __nvvm_read_ptx_sreg_ntid_z(); } };
struct __cm_ctaid { __declspec(property(get=gx)) unsigned x; __declspec(property(get=gy)) unsigned y; __declspec(property(get=gz)) unsigned z;
  __device__ unsigned gx() const { return __nvvm_read_ptx_sreg_ctaid_x(); } __device__ unsigned gy() const { return __nvvm_read_ptx_sreg_ctaid_y(); } __device__ unsigned gz() const { return __nvvm_read_ptx_sreg_ctaid_z(); } };
struct __cm_nctaid { __declspec(property(get=gx)) unsigned x; __declspec(property(get=gy)) unsigned y; __declspec(property(get=gz)) unsigned z;
  __device__ unsigned gx() const { return __nvvm_read_ptx_sreg_nctaid_x(); } __device__ unsigned gy() const { return __nvvm_read_ptx_sreg_nctaid_y(); } __device__ unsigned gz() const { return __nvvm_read_ptx_sreg_nctaid_z(); } };
static const __cm_tid threadIdx; static const __cm_ntid blockDim;
static const __cm_ctaid blockIdx; static const __cm_nctaid gridDim;

// ---- vector types (layout and alignment as in CUDA's vector_types.h) ----
struct float2 { float x, y; } __attribute__((aligned(8)));
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; } __attribute__((aligned(16)));
struct int2 { int x, y; } __attribute__((aligned(8)));
struct int3 { int x, y, z; };
struct int4 { int x, y, z, w; } __attribute__((aligned(16)));
struct uint2 { unsigned x, y; } __attribute__((aligned(8)));
struct uint3 { unsigned x, y, z; };
struct uint4 { unsigned x, y, z, w; } __attribute__((aligned(16)));
struct double2 { double x, y; } __attribute__((aligned(16)));
typedef uint3 dim3;
#define __CM_F __device__ __forceinline__
__CM_F float2 make_float2(float x, float y) { float2 r; r.x = x; r.y = y; return r; }
__CM_F float3 make_float3(float x, float y, float z) { float3 r; r.x = x; r.y = y; r.z = z; return r; }
__CM_F float4 make_float4(float x, float y, float z, float w) { float4 r; r.x = x; r.y = y; r.z = z; r.w = w; return r; }
__CM_F int2 make_int2(int x, int y) { int2 r; r.x = x; r.y = y; return r; }
__CM_F int3 make_int3(int x, int y, int z) { int3 r; r.x = x; r.y = y; r.z = z; return r; }
__CM_F int4 make_int4(int x, int y, int z, int w) { int4 r; r.x = x; r.y = y; r.z = z; r.w = w; return r; }
__CM_F uint2 make_uint2(unsigned x, unsigned y) { uint2 r; r.x = x; r.y = y; return r; }
__CM_F uint3 make_uint3(unsigned x, unsigned y, unsigned z) { uint3 r; r.x = x; r.y = y; r.z = z; return r; }
__CM_F uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { uint4 r; r.x = x; r.y = y; r.z = z; r.w = w; return r; }
__CM_F double2 make_double2(double x, double y) { double2 r; r.x = x; r.y = y; return r; }

// ---- min / max ----
__CM_F int min(int a, int b) { return a < b ? a : b; }
__CM_F unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
__CM_F unsigned min(int a, unsigned b) { return (unsigned)a < b ? (unsigned)a : b; }
__CM_F unsigned min(unsigned a, int b) { return a < (unsigned)b ? a : (unsigned)b; }
__CM_F long long min(long long a, long long b) { return a < b ? a : b; }
__CM_F unsigned long long min(unsigned long long a, unsigned long long b) { return a < b ? a : b; }
__CM_F float min(float a, float b) { return __builtin_fminf(a, b); }
__CM_F double min(double a, double b) { return __builtin_fmin(a, b); }
__CM_F int max(int a, int b) { return a > b ? a : b; }
__CM_F unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
__CM_F unsigned max(int a, unsigned b) { return (unsigned)a > b ? (unsigned)a : b; }
__CM_F unsigned max(unsigned a, int b) { return a > (unsigned)b ? a : (unsigned)b; }
__CM_F long long max(long long a, long long b) { return a > b ? a : b; }
__CM_F unsigned long long max(unsigned long long a, unsigned long long b) { return a > b ? a : b; }
__CM_F float max(float a, float b) { return __builtin_fmaxf(a, b); }
__CM_F double max(double a, double b) { return __builtin_fmax(a, b); }

// ---- single-precision math: PTX-native where it exists, otherwise a call that
//      telluda maps to the Metal function of the same name ----
extern "C" {
__device__ float __cm_sinf(float); __device__ float __cm_cosf(float); __device__ float __cm_tanf(float);
__device__ float __cm_asinf(float); __device__ float __cm_acosf(float); __device__ float __cm_atanf(float);
__device__ float __cm_atan2f(float, float); __device__ float __cm_expf(float); __device__ float __cm_exp2f(float);
__device__ float __cm_logf(float); __device__ float __cm_log2f(float); __device__ float __cm_log10f(float);
__device__ float __cm_powf(float, float); __device__ float __cm_tanhf(float); __device__ float __cm_sinhf(float);
__device__ float __cm_coshf(float); __device__ float __cm_fmodf(float, float); __device__ float __cm_cbrtf(float);
}
__CM_F float sinf(float x) { return __cm_sinf(x); }
__CM_F float cosf(float x) { return __cm_cosf(x); }
__CM_F float tanf(float x) { return __cm_tanf(x); }
__CM_F float asinf(float x) { return __cm_asinf(x); }
__CM_F float acosf(float x) { return __cm_acosf(x); }
__CM_F float atanf(float x) { return __cm_atanf(x); }
__CM_F float atan2f(float y, float x) { return __cm_atan2f(y, x); }
__CM_F float expf(float x) { return __cm_expf(x); }
__CM_F float exp2f(float x) { return __cm_exp2f(x); }
__CM_F float logf(float x) { return __cm_logf(x); }
__CM_F float log2f(float x) { return __cm_log2f(x); }
__CM_F float log10f(float x) { return __cm_log10f(x); }
__CM_F float powf(float x, float y) { return __cm_powf(x, y); }
__CM_F float tanhf(float x) { return __cm_tanhf(x); }
__CM_F float sinhf(float x) { return __cm_sinhf(x); }
__CM_F float coshf(float x) { return __cm_coshf(x); }
__CM_F float fmodf(float x, float y) { return __cm_fmodf(x, y); }
__CM_F float cbrtf(float x) { return __cm_cbrtf(x); }
__CM_F float log1pf(float x) { float u = 1.0f + x; return u == 1.0f ? x : __cm_logf(u) * x / (u - 1.0f); }
__CM_F float expm1f(float x) { float u = __cm_expf(x); return u == 1.0f ? x : (u - 1.0f == -1.0f ? -1.0f : (u - 1.0f) * x / __cm_logf(u)); }
__CM_F float fminf(float a, float b) { return __builtin_fminf(a, b); }
__CM_F float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
__CM_F float floorf(float x) { return __builtin_floorf(x); }
__CM_F float ceilf(float x) { return __builtin_ceilf(x); }
__CM_F float truncf(float x) { return __builtin_truncf(x); }
__CM_F float rintf(float x) { return __builtin_rintf(x); }
__CM_F float roundf(float x) { return __builtin_truncf(x + __builtin_copysignf(0.5f, x)); }
__CM_F float copysignf(float x, float y) { return __builtin_copysignf(x, y); }
__CM_F float rsqrtf(float x) { return 1.0f / __builtin_sqrtf(x); }
__CM_F float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
__CM_F double fmin(double a, double b) { return __builtin_fmin(a, b); }
__CM_F double fmax(double a, double b) { return __builtin_fmax(a, b); }
__CM_F double floor(double x) { return __builtin_floor(x); }
__CM_F double ceil(double x) { return __builtin_ceil(x); }
__CM_F bool isnan(float x) { return x != x; }
__CM_F bool isnan(double x) { return x != x; }
__CM_F float atomicAdd(float* p, float v) { return __nvvm_atom_add_gen_f(p, v); }
__CM_F double atomicAdd(double* p, double v) { return __nvvm_atom_add_gen_d(p, v); }
__CM_F unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { return __sync_fetch_and_add(p, v); }
__CM_F int atomicMin(int* p, int v) { return __sync_fetch_and_min(p, v); }
__CM_F int atomicMax(int* p, int v) { return __sync_fetch_and_max(p, v); }
__CM_F unsigned atomicMin(unsigned* p, unsigned v) { return __sync_fetch_and_umin(p, v); }
__CM_F unsigned atomicMax(unsigned* p, unsigned v) { return __sync_fetch_and_umax(p, v); }
__CM_F int atomicExch(int* p, int v) { return __sync_lock_test_and_set(p, v); }
__CM_F unsigned atomicExch(unsigned* p, unsigned v) { return __sync_lock_test_and_set(p, v); }
__CM_F int atomicCAS(int* p, int c, int v) { return __sync_val_compare_and_swap(p, c, v); }
__CM_F unsigned atomicCAS(unsigned* p, unsigned c, unsigned v) { return __sync_val_compare_and_swap(p, c, v); }
__device__ __forceinline__ int   atomicAdd(int* p, int v)     { return __sync_fetch_and_add(p, v); }
__device__ __forceinline__ unsigned atomicAdd(unsigned* p, unsigned v) { return __sync_fetch_and_add(p, v); }
__device__ __forceinline__ float  sqrtf(float x)  { return __builtin_sqrtf(x); }
__device__ __forceinline__ double sqrt(double x)  { return __builtin_sqrt(x); }
__device__ __forceinline__ float  fabsf(float x)  { return __builtin_fabsf(x); }
__device__ __forceinline__ double fabs(double x)  { return __builtin_fabs(x); }
__device__ __forceinline__ double fma(double a, double b, double c) { return __builtin_fma(a,b,c); }
