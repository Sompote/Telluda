// telluda sparse direct solver: supernodal Cholesky kernels in single precision.
//
// The factor L is stored by supernodes. Supernode s owns columns [c0, c0+nc) and has nr rows
// (the first nc are its own columns); its panel is a dense nr x nc block, row-major, at element
// offset `off`. sup[5s..] = c0, nc, nr, off, rp, where rows[rp..rp+nr] are the row indices.
#include <metal_stdlib>
using namespace metal;
#define BW 32u   // width of one blocked factorisation step
#define CH 32u   // columns handled by one thread of an update

struct Step { uint kb; uint job_off; uint njobs; uint pref_off; uint ubeg; uint uend; uint t0; uint pad; };

static inline uint find_job(const device uint* pref, uint base, uint n, uint u) {
    uint lo = 0u, hi = n;
    while (hi - lo > 1u) { uint m = (lo + hi) / 2u; if (pref[base + m] <= u) lo = m; else hi = m; }
    return lo;
}

// L[pos[k]] = vals[k]: the matrix values into the zeroed panels
kernel void k_scatter(device float* L [[buffer(0)]], const device uint* pos [[buffer(1)]], const device float* vals [[buffer(2)]],
                      constant Step& p [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) {
    uint k = p.ubeg + gid.x;
    if (k >= p.uend) return;
    L[pos[k]] = vals[k];
}

// dense Cholesky of the diagonal block [kb, kb+bw) of every supernode in the job list
kernel void k_potrf(device float* L [[buffer(0)]], const device uint* sup [[buffer(2)]], const device uint* jobs [[buffer(4)]],
                    device atomic_uint* info [[buffer(5)]], constant Step& p [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.njobs) return;
    uint s = jobs[p.job_off + gid.x];
    uint c0 = sup[5u * s], nc = sup[5u * s + 1u], off = sup[5u * s + 3u];
    uint kb = p.kb, ke = min(kb + BW, nc);
    device float* A = L + off;
    for (uint j = kb; j < ke; ++j) {
        float d = A[j * nc + j];
        for (uint k = kb; k < j; ++k) { float v = A[j * nc + k]; d -= v * v; }
        if (!(d > 0.0f)) { atomic_fetch_min_explicit(info, c0 + j + 1u, memory_order_relaxed); d = 1.0f; }
        d = sqrt(d);
        A[j * nc + j] = d;
        float inv = 1.0f / d;
        for (uint i = j + 1u; i < ke; ++i) {
            float v = A[i * nc + j];
            for (uint k = kb; k < j; ++k) v -= A[i * nc + k] * A[j * nc + k];
            A[i * nc + j] = v * inv;
        }
    }
}

// rows below the diagonal block: row_i <- row_i * L11^-T, one thread per row
kernel void k_trsm(device float* L [[buffer(0)]], const device uint* sup [[buffer(2)]], const device uint* jobs [[buffer(4)]],
                   constant Step& p [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) {
    uint u = p.ubeg + gid.x;
    if (u >= p.uend) return;
    uint jb = find_job(jobs, p.pref_off, p.njobs, u);
    uint s = jobs[p.job_off + jb];
    uint nc = sup[5u * s + 1u], off = sup[5u * s + 3u];
    uint kb = p.kb, ke = min(kb + BW, nc);
    uint i = ke + (u - jobs[p.pref_off + jb]);
    device float* A = L + off;
    for (uint j = kb; j < ke; ++j) {
        float v = A[i * nc + j];
        for (uint k = kb; k < j; ++k) v -= A[i * nc + k] * A[j * nc + k];
        A[i * nc + j] = v / A[j * nc + j];
    }
}

// trailing update inside the panel: L[i,j] -= L[i,kb..ke) . L[j,kb..ke), one thread per (row, column chunk)
kernel void k_syrk(device float* L [[buffer(0)]], const device uint* sup [[buffer(2)]], const device uint* jobs [[buffer(4)]],
                   constant Step& p [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) {
    uint u = p.ubeg + gid.x;
    if (u >= p.uend) return;
    uint jb = find_job(jobs, p.pref_off, p.njobs, u);
    uint s = jobs[p.job_off + jb];
    uint nc = sup[5u * s + 1u], off = sup[5u * s + 3u];
    uint kb = p.kb, ke = min(kb + BW, nc);
    uint lu = u - jobs[p.pref_off + jb];
    uint nch = (nc - ke + CH - 1u) / CH;
    uint i = ke + lu / nch;
    uint j0 = ke + (lu % nch) * CH, j1 = min(j0 + CH, nc);
    device float* A = L + off;
    for (uint j = j0; j < j1 && j <= i; ++j) {
        float acc = 0.0f;
        for (uint k = kb; k < ke; ++k) acc += A[i * nc + k] * A[j * nc + k];
        A[i * nc + j] -= acc;
    }
}

// update of an ancestor: for task (d, s, p0, p1), rows i >= p0 of descendant d and columns j in
// [p0, p1) (the rows of d that are columns of s): L_s[row_i, row_j] -= L_d[i,:] . L_d[j,:].
// Several descendants of one level may hit the same entry, so the subtraction is atomic.
kernel void k_push(const device float* L [[buffer(0)]], device atomic_uint* LA [[buffer(1)]], const device uint* sup [[buffer(2)]],
                   const device uint* rows [[buffer(3)]], const device uint* tasks [[buffer(4)]],
                   constant Step& p [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) {
    uint u = p.ubeg + gid.x;
    if (u >= p.uend) return;
    uint tk = find_job(tasks, p.pref_off, p.njobs, u);
    uint t = p.t0 + tk;
    uint lu = u - tasks[p.pref_off + tk];
    uint d = tasks[4u * t], s = tasks[4u * t + 1u], p0 = tasks[4u * t + 2u], p1 = tasks[4u * t + 3u];
    uint dnc = sup[5u * d + 1u], doff = sup[5u * d + 3u], drp = sup[5u * d + 4u];
    uint sc0 = sup[5u * s], snc = sup[5u * s + 1u], snr = sup[5u * s + 2u], soff = sup[5u * s + 3u], srp = sup[5u * s + 4u];
    uint nch = (p1 - p0 + CH - 1u) / CH;
    uint i = p0 + lu / nch;
    uint j0 = p0 + (lu % nch) * CH, j1 = min(j0 + CH, p1);
    uint ri = rows[drp + i];
    uint li;
    if (ri < sc0 + snc) { li = ri - sc0; }
    else {
        uint lo = snc, hi = snr;   // rows[srp+lo] <= ri < rows[srp+hi]
        while (hi - lo > 1u) { uint m = (lo + hi) / 2u; if (rows[srp + m] <= ri) lo = m; else hi = m; }
        li = lo;
    }
    const device float* a = L + doff + i * dnc;
    for (uint j = j0; j < j1 && j <= i; ++j) {
        const device float* b = L + doff + j * dnc;
        float acc = 0.0f;
        for (uint k = 0u; k < dnc; ++k) acc += a[k] * b[k];
        device atomic_uint* q = LA + soff + li * snc + (rows[drp + j] - sc0);
        uint o = atomic_load_explicit(q, memory_order_relaxed);
        while (!atomic_compare_exchange_weak_explicit(q, &o, as_type<uint>(as_type<float>(o) - acc), memory_order_relaxed, memory_order_relaxed)) {}
    }
}

// ---- tiled versions for wide supernodes: a 16x16 thread group computes a 16x16 tile of entries and
// shares the factor rows it needs through thread-group memory, so each loaded value is used 16 times ----
#define TS 16u

// trailing update inside the panel of supernode p.job_off, step p.kb; tile rows start at p.ubeg
kernel void k_syrk_t(device float* L [[buffer(0)]], const device uint* sup [[buffer(2)]], constant Step& p [[buffer(6)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup float SA[TS * BW];
    threadgroup float SB[TS * BW];
    uint s = p.job_off;
    uint nc = sup[5u * s + 1u], nr = sup[5u * s + 2u], off = sup[5u * s + 3u];
    uint kb = p.kb, ke = min(kb + BW, nc), w = ke - kb;
    uint i0 = ke + (p.ubeg + tg.y) * TS, j0 = ke + tg.x * TS;
    if (j0 > i0 + TS - 1u) return;                       // the whole tile is above the diagonal
    device float* A = L + off;
    uint ti = lt.y, tj = lt.x;
    uint ia = i0 + ti, jb = j0 + ti;                      // this thread loads row ia for SA and row jb for SB
    for (uint h = 0u; h < BW; h += TS) {
        uint k = h + tj;
        SA[ti * BW + k] = (ia < nr && k < w) ? A[ia * nc + kb + k] : 0.0f;
        SB[ti * BW + k] = (jb < nc && k < w) ? A[jb * nc + kb + k] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint i = i0 + ti, j = j0 + tj;
    if (i < nr && j < nc && j <= i) {
        float acc = 0.0f;
        for (uint k = 0u; k < BW; ++k) acc += SA[ti * BW + k] * SB[tj * BW + k];
        A[i * nc + j] -= acc;
    }
}

// ancestor update of task p.t0; tile rows start at p.ubeg
kernel void k_push_t(const device float* L [[buffer(0)]], device atomic_uint* LA [[buffer(1)]], const device uint* sup [[buffer(2)]],
                     const device uint* rows [[buffer(3)]], const device uint* tasks [[buffer(4)]], constant Step& p [[buffer(6)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup float SA[TS * TS];
    threadgroup float SB[TS * TS];
    uint t = p.t0;
    uint d = tasks[4u * t], s = tasks[4u * t + 1u], p0 = tasks[4u * t + 2u], p1 = tasks[4u * t + 3u];
    uint dnc = sup[5u * d + 1u], dnr = sup[5u * d + 2u], doff = sup[5u * d + 3u], drp = sup[5u * d + 4u];
    uint i0 = p0 + (p.ubeg + tg.y) * TS, j0 = p0 + tg.x * TS;
    if (j0 > i0 + TS - 1u) return;
    uint ti = lt.y, tj = lt.x;
    uint ia = i0 + ti, jb = j0 + ti;
    bool va = ia < dnr, vb = jb < p1;
    const device float* a = L + doff + ia * dnc;
    const device float* b = L + doff + jb * dnc;
    float acc = 0.0f;
    for (uint kb = 0u; kb < dnc; kb += TS) {
        uint k = kb + tj;
        SA[ti * TS + tj] = (va && k < dnc) ? a[k] : 0.0f;
        SB[ti * TS + tj] = (vb && k < dnc) ? b[k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0u; q < TS; ++q) acc += SA[ti * TS + q] * SB[tj * TS + q];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint i = i0 + ti, j = j0 + tj;
    if (i < dnr && j < p1 && j <= i) {
        uint sc0 = sup[5u * s], snc = sup[5u * s + 1u], snr = sup[5u * s + 2u], soff = sup[5u * s + 3u], srp = sup[5u * s + 4u];
        uint ri = rows[drp + i];
        uint li;
        if (ri < sc0 + snc) { li = ri - sc0; }
        else {
            uint lo = snc, hi = snr;
            while (hi - lo > 1u) { uint m = (lo + hi) / 2u; if (rows[srp + m] <= ri) lo = m; else hi = m; }
            li = lo;
        }
        device atomic_uint* q = LA + soff + li * snc + (rows[drp + j] - sc0);
        uint o = atomic_load_explicit(q, memory_order_relaxed);
        while (!atomic_compare_exchange_weak_explicit(q, &o, as_type<uint>(as_type<float>(o) - acc), memory_order_relaxed, memory_order_relaxed)) {}
    }
}
