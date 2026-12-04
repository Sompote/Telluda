/* Ordinary CUDA driver-API host program: double-precision y = a*x + y on the GPU. */
#include <cuda.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define CK(x) do { CUresult r_ = (x); if (r_) { char e[512]; telludaLastError(e, 512); printf("%s -> %d %s\n", #x, r_, e); return 1; } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char** argv) {
    int n = argc > 2 ? atoi(argv[2]) : 4000000;
    CUdevice dev; CUcontext ctx; CUmodule mod; CUfunction fn; CUdeviceptr dx, dy; char name[128];
    CK(cuInit(0)); CK(cuDeviceGet(&dev, 0)); CK(cuDeviceGetName(name, 128, dev)); CK(cuCtxCreate(&ctx, 0, dev));
    printf("device: %s, n = %d\n", name, n);
    CK(cuModuleLoad(&mod, argv[1])); CK(cuModuleGetFunction(&fn, mod, "daxpy"));
    double a = 1.0 / 3.0, *x = malloc(8 * (size_t)n), *y = malloc(8 * (size_t)n), *r = malloc(8 * (size_t)n);
    for (int i = 0; i < n; i++) { x[i] = sin(i * 0.001) * 1e3; y[i] = cos(i * 0.002); }
    CK(cuMemAlloc(&dx, 8 * (size_t)n)); CK(cuMemAlloc(&dy, 8 * (size_t)n));
    CK(cuMemcpyHtoD(dx, x, 8 * (size_t)n)); CK(cuMemcpyHtoD(dy, y, 8 * (size_t)n));
    void* args[] = { &n, &a, &dx, &dy };
    CK(cuCtxSynchronize());
    double t0 = now();
    CK(cuLaunchKernel(fn, (n + 255) / 256, 1, 1, 256, 1, 1, 0, 0, args, 0)); CK(cuCtxSynchronize());
    double t1 = now();
    CK(cuMemcpyDtoH(r, dy, 8 * (size_t)n));
    long bad = 0; for (int i = 0; i < n; i++) if (memcmp(&r[i], &(double){ fma(a, x[i], y[i]) }, 8)) bad++;
    printf("kernel time %.1f ms, results not bit-identical to CPU fma: %ld of %d\n", (t1 - t0) * 1e3, bad, n);
    CK(cuMemFree(dx)); CK(cuMemFree(dy)); CK(cuModuleUnload(mod)); CK(cuCtxDestroy(ctx));
    return bad != 0;
}
