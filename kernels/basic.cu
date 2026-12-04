#include "telluda_cuda.h"
extern "C" {
__global__ void saxpy(int n, float a, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}
__global__ void daxpy(int n, double a, const double* x, double* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}
// block-wise sum with shared memory and a tree reduction
__global__ void block_sum(int n, const float* x, float* out) {
    __shared__ float s[256];
    unsigned t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    s[t] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (t < w) s[t] += s[t + w];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = s[0];
}
__global__ void histogram(int n, const unsigned* v, unsigned* bins, unsigned nb) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&bins[v[i] % nb], 1u);
}
// per-thread loop with data-dependent trip count (Collatz steps) + local array
__global__ void collatz(int n, const unsigned long long* v, unsigned* steps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long x = v[i]; unsigned c = 0;
    while (x != 1) { x = (x & 1) ? 3 * x + 1 : x >> 1; ++c; }
    steps[i] = c;
}
__global__ void dnorm(int n, const double* x, const double* y, double* r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = sqrt(x[i] * x[i] + y[i] * y[i]) / (1.0 + fabs(x[i] - y[i]));
}
}
// the shape of Granum's k_reduce: 42 values per thread in shared memory, uneven work, tree reduction
#define NV 42
extern "C" __global__ void reduce42(unsigned n, const float* x, float* outv) {
    __shared__ float sh[256 * NV];
    unsigned lid = threadIdx.x;
    float acc[NV];
    for (int k = 0; k < NV; k++) acc[k] = 0.f;
    acc[41] = 1e30f;
    for (unsigned i = lid; i < n; i += 256u) {
        for (unsigned k = 0; k < 41u; k++) { float v = x[i] * (float)(k + 1u); if (k == 12u) acc[k] = fmaxf(acc[k], v); else acc[k] += v; }
        acc[41] = fminf(acc[41], x[i]);
    }
    for (int k = 0; k < NV; k++) sh[lid * NV + k] = acc[k];
    __syncthreads();
    for (unsigned s = 128u; s > 0u; s /= 2u) {
        if (lid < s) for (int k = 0; k < NV; k++) {
            float a2 = sh[lid * NV + k], b2 = sh[(lid + s) * NV + k];
            sh[lid * NV + k] = (k == 12) ? fmaxf(a2, b2) : ((k == 41) ? fminf(a2, b2) : a2 + b2);
        }
        __syncthreads();
    }
    if (lid == 0u) for (int k = 0; k < NV; k++) outv[blockIdx.x * NV + k] = sh[k];
}
