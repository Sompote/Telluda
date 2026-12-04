// telluda CPU backend: makes the Metal source that the translator emits compile as C++,
// so the same translated kernel runs on host cores. Double precision uses hardware doubles.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
using std::fmin; using std::fmax; using std::fabs; using std::sqrt; using std::rint; using std::trunc; using std::floor; using std::ceil;
using std::fma; using std::sin; using std::cos; using std::tan; using std::asin; using std::acos; using std::atan; using std::atan2;
using std::exp; using std::exp2; using std::log; using std::log2; using std::log10; using std::pow; using std::tanh; using std::sinh;
using std::cosh; using std::fmod; using std::copysign; using std::isnan; using std::isinf; using std::isfinite; using std::abs;
using std::min; using std::max;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long long ulong;
#define device
#define thread
#define threadgroup
#define constant const
#define kernel static
#define CM_TG_DECL static thread_local
struct uint3 { uint x, y, z; uint3(uint a, uint b, uint c) : x(a), y(b), z(c) {} };
template <class T, class U> static inline T as_type(U u) { T t; std::memcpy(&t, &u, sizeof(T)); return t; }
static inline float rsqrt(float x) { return 1.0f / std::sqrt(x); }
static inline float sign(float x) { return (float)((x > 0.0f) - (x < 0.0f)); }
static inline uint clz(uint x) { return x ? (uint)__builtin_clz(x) : 32u; }
static inline ulong clz(ulong x) { return x ? (ulong)__builtin_clzll(x) : 64ul; }
static inline uint popcount(uint x) { return (uint)__builtin_popcount(x); }
static inline ulong popcount(ulong x) { return (ulong)__builtin_popcountll(x); }
static inline uint reverse_bits(uint x) { return __builtin_bitreverse32(x); }
static inline ulong reverse_bits(ulong x) { return __builtin_bitreverse64(x); }
static inline int mulhi(int a, int b) { return (int)(((long long)a * b) >> 32); }
static inline uint mulhi(uint a, uint b) { return (uint)(((unsigned long long)a * b) >> 32); }
static inline long mulhi(long a, long b) { return (long)(((__int128)a * b) >> 64); }
static inline ulong mulhi(ulong a, ulong b) { return (ulong)(((unsigned __int128)a * b) >> 64); }
// atomics on plain words of the heap
struct atomic_uint { uint v; };
struct atomic_int { int v; };
enum { memory_order_relaxed = 0 };
#define CM_ATOMIC(T, A) \
static inline T atomic_load_explicit(A* p, int) { return __atomic_load_n(&p->v, __ATOMIC_SEQ_CST); } \
static inline void atomic_store_explicit(A* p, T x, int) { __atomic_store_n(&p->v, x, __ATOMIC_SEQ_CST); } \
static inline T atomic_exchange_explicit(A* p, T x, int) { return __atomic_exchange_n(&p->v, x, __ATOMIC_SEQ_CST); } \
static inline bool atomic_compare_exchange_weak_explicit(A* p, T* e, T x, int, int) { return __atomic_compare_exchange_n(&p->v, e, x, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); } \
static inline T atomic_fetch_add_explicit(A* p, T x, int) { return __atomic_fetch_add(&p->v, x, __ATOMIC_SEQ_CST); } \
static inline T atomic_fetch_sub_explicit(A* p, T x, int) { return __atomic_fetch_sub(&p->v, x, __ATOMIC_SEQ_CST); } \
static inline T atomic_fetch_and_explicit(A* p, T x, int) { return __atomic_fetch_and(&p->v, x, __ATOMIC_SEQ_CST); } \
static inline T atomic_fetch_or_explicit(A* p, T x, int) { return __atomic_fetch_or(&p->v, x, __ATOMIC_SEQ_CST); } \
static inline T atomic_fetch_xor_explicit(A* p, T x, int) { return __atomic_fetch_xor(&p->v, x, __ATOMIC_SEQ_CST); } \
static inline T atomic_fetch_min_explicit(A* p, T x, int) { T o = __atomic_load_n(&p->v, __ATOMIC_SEQ_CST); while (x < o && !__atomic_compare_exchange_n(&p->v, &o, x, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {} return o; } \
static inline T atomic_fetch_max_explicit(A* p, T x, int) { T o = __atomic_load_n(&p->v, __ATOMIC_SEQ_CST); while (x > o && !__atomic_compare_exchange_n(&p->v, &o, x, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {} return o; }
CM_ATOMIC(uint, atomic_uint)
CM_ATOMIC(int, atomic_int)
namespace mem_flags { enum { mem_threadgroup = 0 }; }
static inline void threadgroup_barrier(int) {}
// the tested software routines stay available under other names; the hot ones use the host FPU
#define f64_add sf64_add
#define f64_sub sf64_sub
#define f64_mul sf64_mul
#define f64_div sf64_div
#define f64_sqrt sf64_sqrt
#define f64_fma sf64_fma
// SOFTFLOAT_HERE
#undef f64_add
#undef f64_sub
#undef f64_mul
#undef f64_div
#undef f64_sqrt
#undef f64_fma
static inline double cm_d(u64 a) { double d; std::memcpy(&d, &a, 8); return d; }
static inline u64 cm_b(double d) { u64 a; std::memcpy(&a, &d, 8); return a; }
static inline u64 f64_add(u64 a, u64 b) { return cm_b(cm_d(a) + cm_d(b)); }
static inline u64 f64_sub(u64 a, u64 b) { return cm_b(cm_d(a) - cm_d(b)); }
static inline u64 f64_mul(u64 a, u64 b) { return cm_b(cm_d(a) * cm_d(b)); }
static inline u64 f64_div(u64 a, u64 b) { return cm_b(cm_d(a) / cm_d(b)); }
static inline u64 f64_sqrt(u64 a) { return cm_b(std::sqrt(cm_d(a))); }
static inline u64 f64_fma(u64 a, u64 b, u64 c) { return cm_b(std::fma(cm_d(a), cm_d(b), cm_d(c))); }
