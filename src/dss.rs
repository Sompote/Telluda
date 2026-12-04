//! Sparse direct solver on Metal: supernodal Cholesky of a symmetric positive definite matrix,
//! factorised on the GPU in single precision, solved on the host.
//!
//! Analysis (host): AMD ordering, elimination tree, postorder, supernodes and their row
//! structures, and a level schedule of the supernodal tree. Factorisation (GPU): level by
//! level, each supernode panel is factorised in blocked steps, then its update is subtracted
//! from its ancestors with atomic adds. Solve (host): triangular solves with the downloaded
//! factor, and double-precision iterative refinement when the caller's data is FP64.

use metal::*;
use std::ffi::c_void;

pub const BW: u32 = 32;
pub const CH: u32 = 32;
const SRC: &str = include_str!("../shaders/dss.metal");
const NONE: u32 = u32::MAX;
/// supernodes at least this wide use the tiled kernels
pub const WIDE: u32 = 64;
const TS: u64 = 16;
/// host threads and the panel size (elements below the diagonal block) from which the solves use them
const THREADS: usize = 8;
const PAR: usize = 400_000;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StepP { kb: u32, job_off: u32, njobs: u32, pref_off: u32, ubeg: u32, uend: u32, t0: u32, pad: u32 }

/// one blocked step of the panels of a level
#[derive(Clone)]
struct Step { kb: u32, job_off: u32, njobs: u32, trsm_pref: u32, trsm_units: u32, syrk_pref: u32, syrk_units: u32, wide: Vec<u32> }

struct Level { steps: Vec<Step>, t0: u32, nt: u32, push_pref: u32, push_units: u64, wide: Vec<u32> }

pub struct Symbolic {
    pub n: usize,
    /// new index -> old index, and its inverse
    pub perm: Vec<u32>,
    pub pinv: Vec<u32>,
    pub nsup: usize,
    /// per supernode: c0, nc, nr, element offset of its panel, offset of its rows
    pub sup: Vec<u32>,
    pub rows: Vec<u32>,
    /// elements of the panel storage and structural nonzeros of L
    pub lsize: u64,
    pub lnz: u64,
    pub flops: f64,
    levels: Vec<Level>,
    /// 4 per task (d, s, p0, p1), then the per-level prefix sums of their work units
    tasks: Vec<u32>,
    /// job lists and prefix sums of the factorisation steps
    jobs: Vec<u32>,
    /// element of L that receives input entry k
    pub pos: Vec<u32>,
    pub max_nc: u32,
}

/// pattern of P A P' as lower-by-rows (for row j the columns c < j) and lower-by-columns, with
/// the etree; `ent` gives (column, row) of every input entry in the new numbering
fn permuted(n: usize, rp: &[i32], ci: &[i32], pinv: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<(u32, u32)>) {
    let mut ent = Vec::with_capacity(ci.len());
    let mut cnt = vec![0u32; n + 1];
    for j in 0..n {
        for k in rp[j] as usize..rp[j + 1] as usize {
            let (a, b) = (pinv[j], pinv[ci[k] as usize]);
            let (r, c) = (a.max(b), a.min(b));
            ent.push((c, r));
            if r != c { cnt[r as usize + 1] += 1; }
        }
    }
    for i in 0..n { cnt[i + 1] += cnt[i]; }
    let rptr = cnt.clone();
    let mut fill = cnt;
    let mut rcol = vec![0u32; rptr[n] as usize];
    for &(c, r) in &ent { if r != c { rcol[fill[r as usize] as usize] = c; fill[r as usize] += 1; } }
    // elimination tree (Liu) with path compression
    let mut parent = vec![NONE; n];
    let mut anc = vec![NONE; n];
    for j in 0..n {
        for k in rptr[j]..rptr[j + 1] {
            let mut i = rcol[k as usize];
            while i != NONE && (i as usize) < j {
                let next = anc[i as usize];
                anc[i as usize] = j as u32;
                if next == NONE { parent[i as usize] = j as u32; }
                i = next;
            }
        }
    }
    (rptr, rcol, parent, ent)
}

fn postorder(parent: &[u32]) -> Vec<u32> {
    let n = parent.len();
    let mut head = vec![NONE; n];
    let mut next = vec![NONE; n];
    for j in (0..n).rev() { if parent[j] != NONE { next[j] = head[parent[j] as usize]; head[parent[j] as usize] = j as u32; } }
    let mut post = Vec::with_capacity(n);
    let mut stack = Vec::new();
    for r in 0..n {
        if parent[r] != NONE { continue; }
        stack.push(r as u32);
        while let Some(&v) = stack.last() {
            let c = head[v as usize];
            if c != NONE { head[v as usize] = next[c as usize]; stack.push(c); } else { post.push(v); stack.pop(); }
        }
    }
    post
}

extern "C" {
    fn dlopen(path: *const std::ffi::c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
}

/// Nested-dissection ordering (new -> old) from METIS_NodeND, loaded at run time. `TELLUDA_ORDER=amd`
/// skips it and `TELLUDA_METIS` names the library. METIS must be built with 32-bit indices.
fn metis_order(n: usize, rp: &[i32], ci: &[i32]) -> Option<Vec<i32>> {
    if std::env::var("TELLUDA_ORDER").is_ok_and(|v| v == "amd") { return None; }
    let mut names: Vec<String> = std::env::var("TELLUDA_METIS").ok().into_iter().collect();
    names.extend(["libmetis.dylib", "/usr/local/lib/libmetis.dylib", "/opt/homebrew/lib/libmetis.dylib"].map(String::from));
    let h = names.iter().find_map(|nm| { let c = std::ffi::CString::new(nm.as_str()).ok()?; let h = unsafe { dlopen(c.as_ptr(), 2) }; if h.is_null() { None } else { Some(h) } })?;
    let f = unsafe { dlsym(h, c"METIS_NodeND".as_ptr()) };
    if f.is_null() { return None; }
    let node_nd: unsafe extern "C" fn(*mut i32, *mut i32, *mut i32, *mut i32, *mut i32, *mut i32, *mut i32) -> i32 = unsafe { std::mem::transmute(f) };
    // full adjacency without the diagonal
    let mut xadj = vec![0i32; n + 1];
    for j in 0..n { for k in rp[j] as usize..rp[j + 1] as usize { let i = ci[k] as usize; if i != j { xadj[i + 1] += 1; xadj[j + 1] += 1; } } }
    for i in 0..n { xadj[i + 1] += xadj[i]; }
    let mut fill = xadj.clone();
    let mut adj = vec![0i32; xadj[n] as usize];
    for j in 0..n { for k in rp[j] as usize..rp[j + 1] as usize { let i = ci[k] as usize; if i != j {
        adj[fill[i] as usize] = j as i32; fill[i] += 1;
        adj[fill[j] as usize] = i as i32; fill[j] += 1;
    } } }
    // Compress: unknowns with the same closed neighbourhood (the degrees of freedom of one mesh node)
    // become one vertex, which makes the graph several times smaller for METIS.
    let mix = |v: u64| { let mut z = v.wrapping_add(0x9E3779B97F4A7C15); z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z ^ (z >> 27) };
    let mut key: Vec<(u64, u32)> = (0..n).map(|v| {
        let mut h = mix(v as u64);
        for &u in &adj[xadj[v] as usize..xadj[v + 1] as usize] { h = h.wrapping_add(mix(u as u64)); }
        (h ^ ((xadj[v + 1] - xadj[v]) as u64) << 48, v as u32)
    }).collect();
    key.sort_unstable();
    let mut group = vec![u32::MAX; n];
    let mut reps: Vec<u32> = Vec::new();
    let mut mark = vec![u32::MAX; n];
    let mut a = 0;
    while a < n {
        let mut b = a;
        while b < n && key[b].0 == key[a].0 { b += 1; }
        // within one hash bucket, vertices join the first representative whose closed neighbourhood is equal
        let mut bucket: Vec<u32> = Vec::new();
        for &(_, v) in &key[a..b] {
            let v = v as usize;
            let mut found = None;
            for &r in &bucket {
                let r = r as usize;
                if xadj[r + 1] - xadj[r] != xadj[v + 1] - xadj[v] { continue; }
                mark[r] = v as u32;
                for &u in &adj[xadj[r] as usize..xadj[r + 1] as usize] { mark[u as usize] = v as u32; }
                if mark[v] == v as u32 && adj[xadj[v] as usize..xadj[v + 1] as usize].iter().all(|&u| mark[u as usize] == v as u32) { found = Some(r); break; }
            }
            match found { Some(r) => group[v] = group[r], None => { group[v] = reps.len() as u32; reps.push(v as u32); bucket.push(v as u32); } }
        }
        a = b;
    }
    let ng = reps.len();
    let mut wgt = vec![0i32; ng];
    for v in 0..n { wgt[group[v] as usize] += 1; }
    let (mut gx, mut ga) = (vec![0i32; ng + 1], Vec::<i32>::new());
    let mut seen = vec![u32::MAX; ng];
    for g in 0..ng {
        let r = reps[g] as usize;
        seen[g] = g as u32;
        for &u in &adj[xadj[r] as usize..xadj[r + 1] as usize] { let h = group[u as usize]; if seen[h as usize] != g as u32 { seen[h as usize] = g as u32; ga.push(h as i32); } }
        gx[g + 1] = ga.len() as i32;
    }
    let (mut nv, mut gperm, mut giperm) = (ng as i32, vec![0i32; ng], vec![0i32; ng]);
    let st = unsafe { node_nd(&mut nv, gx.as_mut_ptr(), ga.as_mut_ptr(), wgt.as_mut_ptr(), std::ptr::null_mut(), gperm.as_mut_ptr(), giperm.as_mut_ptr()) };
    // expand: the members of a group stay together, in the order METIS gave the groups
    let mut start = vec![0usize; ng + 1];
    for k in 0..ng { start[k + 1] = start[k] + wgt[gperm[k] as usize] as usize; }
    let mut perm = vec![0i32; n];
    let mut at: Vec<usize> = (0..ng).map(|g| start[giperm[g] as usize]).collect();
    for v in 0..n { let g = group[v] as usize; perm[at[g]] = v as i32; at[g] += 1; }
    if std::env::var("TELLUDA_DEBUG").is_ok() { eprintln!("telluda dss:   graph compressed from {} to {} vertices", n, ng); }
    if st == 1 { Some(perm) } else { None }
}

pub fn analyse(n: usize, rp: &[i32], ci: &[i32]) -> Result<Symbolic, String> {
    let dbg = std::env::var("TELLUDA_DEBUG").is_ok();
    let mut tm = std::time::Instant::now();
    let mut lap = |what: &str| { if dbg { eprintln!("telluda dss:   {:<28} {:.3} s", what, tm.elapsed().as_secs_f64()); } tm = std::time::Instant::now(); };
    // fill-reducing ordering: nested dissection by METIS when the library is present (much less
    // fill on 3D meshes), otherwise approximate minimum degree
    let p: Vec<i32> = match metis_order(n, rp, ci) {
        Some(p) => p,
        None => amd::order::<i32>(n as i32, rp, ci, &amd::Control::default()).map_err(|e| format!("AMD ordering failed: {:?}", e))?.0,
    };
    lap("ordering");
    let mut pinv = vec![0u32; n];
    for (k, &o) in p.iter().enumerate() { pinv[o as usize] = k as u32; }
    let (_, _, parent, _) = permuted(n, rp, ci, &pinv);
    // relabel in postorder of the etree, so that every subtree and supernode is contiguous
    let post = postorder(&parent);
    let perm: Vec<u32> = post.iter().map(|&k| p[k as usize] as u32).collect();
    for (k, &o) in perm.iter().enumerate() { pinv[o as usize] = k as u32; }
    let (rptr, rcol, parent, ent) = permuted(n, rp, ci, &pinv);
    lap("etree and postorder");
    // lower pattern by columns (rows r > c of every column)
    let mut cptr = vec![0u32; n + 1];
    for &(c, r) in &ent { if r != c { cptr[c as usize + 1] += 1; } }
    for i in 0..n { cptr[i + 1] += cptr[i]; }
    let mut fill = cptr.clone();
    let mut crow = vec![0u32; cptr[n] as usize];
    for &(c, r) in &ent { if r != c { crow[fill[c as usize] as usize] = r; fill[c as usize] += 1; } }
    // column counts of L in near-linear time (Gilbert, Ng and Peyton; the etree is already postordered,
    // so the first descendant of j is found by walking up from each leaf)
    let mut count = vec![0u32; n];
    {
        let mut first = vec![NONE; n];
        let mut delta = vec![0i64; n];
        for k in 0..n {
            delta[k] = if first[k] == NONE { 1 } else { 0 };
            let mut j = k as u32;
            while j != NONE && first[j as usize] == NONE { first[j as usize] = k as u32; j = parent[j as usize]; }
        }
        let mut anc: Vec<u32> = (0..n as u32).collect();
        let mut maxfirst = vec![NONE; n];
        let mut prevleaf = vec![NONE; n];
        for j in 0..n {
            if parent[j] != NONE { delta[parent[j] as usize] -= 1; }
            for q in cptr[j]..cptr[j + 1] {
                let i = crow[q as usize] as usize;
                // is j a leaf of the row subtree of i?
                if maxfirst[i] != NONE && first[j] <= maxfirst[i] { continue; }
                maxfirst[i] = first[j];
                let jprev = prevleaf[i];
                prevleaf[i] = j as u32;
                delta[j] += 1;
                if jprev != NONE {
                    let mut q2 = jprev;
                    while q2 != anc[q2 as usize] { q2 = anc[q2 as usize]; }
                    let mut sx = jprev;
                    while sx != q2 { let sp = anc[sx as usize]; anc[sx as usize] = q2; sx = sp; }
                    delta[q2 as usize] -= 1;
                }
            }
            if parent[j] != NONE { anc[j] = parent[j]; }
        }
        for j in 0..n { if parent[j] != NONE { delta[parent[j] as usize] += delta[j]; } count[j] = delta[j] as u32; }
    }
    lap("column counts");
    // supernodes: consecutive columns with nested structure
    let mut sup_of = vec![0u32; n];
    let mut c0s: Vec<u32> = Vec::new();
    for j in 0..n {
        let join = j > 0 && parent[j - 1] == j as u32 && count[j - 1] == count[j] + 1;
        if !join { c0s.push(j as u32); }
        sup_of[j] = c0s.len() as u32 - 1;
    }
    let nsup = c0s.len();
    c0s.push(n as u32);
    // row structure of every supernode: its columns, then the merged rows of A and of its children
    let mut sup = vec![0u32; 5 * nsup];
    let mut rows: Vec<u32> = Vec::new();
    let mut child_head = vec![NONE; nsup];
    let mut child_next = vec![NONE; nsup];
    let mut mk = vec![NONE; n];
    let (mut lsize, mut lnz, mut flops, mut max_nc) = (0u64, 0u64, 0f64, 0u32);
    for s in 0..nsup {
        let (c0, c1) = (c0s[s], c0s[s + 1]);
        let nc = c1 - c0;
        let rp0 = rows.len();
        rows.extend(c0..c1);
        let mut add = |r: u32, rows: &mut Vec<u32>| { if r >= c1 && mk[r as usize] != s as u32 { mk[r as usize] = s as u32; rows.push(r); } };
        for c in c0..c1 { for k in cptr[c as usize]..cptr[c as usize + 1] { add(crow[k as usize], &mut rows); } }
        let mut ch = child_head[s];
        while ch != NONE {
            let (crp, cnc, cnr) = (sup[5 * ch as usize + 4] as usize, sup[5 * ch as usize + 1] as usize, sup[5 * ch as usize + 2] as usize);
            for q in crp + cnc..crp + cnr { let r = rows[q]; add(r, &mut rows); }
            ch = child_next[ch as usize];
        }
        rows[rp0 + nc as usize..].sort_unstable();
        let nr = (rows.len() - rp0) as u32;
        if nr != count[c0 as usize] { return Err(format!("symbolic factorisation is inconsistent at supernode {} ({} rows, expected {})", s, nr, count[c0 as usize])); }
        if lsize + nr as u64 * nc as u64 > u32::MAX as u64 { return Err("the factor is too large for 32-bit panel offsets".into()); }
        sup[5 * s..5 * s + 5].copy_from_slice(&[c0, nc, nr, lsize as u32, rp0 as u32]);
        lsize += nr as u64 * nc as u64;
        lnz += nr as u64 * nc as u64 - nc as u64 * (nc as u64 - 1) / 2;
        for k in 0..nc as u64 { let m = (nr as u64 - k) as f64; flops += m * m; }
        max_nc = max_nc.max(nc);
        if nr > nc {
            let ps = sup_of[rows[rp0 + nc as usize] as usize] as usize;
            child_next[s] = child_head[ps];
            child_head[ps] = s as u32;
        }
    }
    lap("supernode structures");
    // levels of the supernodal tree: a supernode is above all its descendants
    let mut level = vec![0u32; nsup];
    for s in 0..nsup {
        let (nc, nr, rp0) = (sup[5 * s + 1], sup[5 * s + 2], sup[5 * s + 4] as usize);
        if nr > nc { let ps = sup_of[rows[rp0 + nc as usize] as usize] as usize; level[ps] = level[ps].max(level[s] + 1); }
    }
    let nlev = level.iter().copied().max().map_or(0, |m| m as usize + 1);
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); nlev];
    for s in 0..nsup { members[level[s] as usize].push(s as u32); }
    // update tasks of every level, with prefix sums of their units; factorisation steps
    let mut tasks: Vec<u32> = Vec::new();
    let mut tl: Vec<(u32, u32)> = Vec::new();
    let mut units: Vec<u64> = Vec::new();
    for m in &members {
        let t0 = (tasks.len() / 4) as u32;
        for &d in m {
            let (nc, nr, rp0) = (sup[5 * d as usize + 1], sup[5 * d as usize + 2], sup[5 * d as usize + 4] as usize);
            let mut i = nc;
            while i < nr {
                let s = sup_of[rows[rp0 + i as usize] as usize];
                let mut e = i + 1;
                while e < nr && sup_of[rows[rp0 + e as usize] as usize] == s { e += 1; }
                tasks.extend_from_slice(&[d, s, i, e]);
                units.push(if nc >= WIDE { 0 } else { (nr - i) as u64 * ((e - i + CH - 1) / CH) as u64 });
                i = e;
            }
        }
        tl.push((t0, (tasks.len() / 4) as u32 - t0));
    }
    let mut jobs: Vec<u32> = Vec::new();
    let mut levels = Vec::with_capacity(nlev);
    for (l, m) in members.iter().enumerate() {
        let (t0, nt) = tl[l];
        // prefix sums of this level's task units, appended to the task buffer
        let push_pref = tasks.len() as u32;
        let mut acc = 0u64;
        for t in t0..t0 + nt { tasks.push(acc as u32); acc += units[t as usize]; }
        tasks.push(acc as u32);
        if acc > u32::MAX as u64 { return Err("a level has too many update units".into()); }
        let wmax = m.iter().map(|&s| sup[5 * s as usize + 1]).max().unwrap_or(0);
        let mut steps = Vec::new();
        let mut kb = 0u32;
        while kb < wmax {
            let act: Vec<u32> = m.iter().copied().filter(|&s| sup[5 * s as usize + 1] > kb).collect();
            let job_off = jobs.len() as u32;
            jobs.extend_from_slice(&act);
            let trsm_pref = jobs.len() as u32;
            let mut a = 0u64;
            for &s in &act { jobs.push(a as u32); let (nc, nr) = (sup[5 * s as usize + 1], sup[5 * s as usize + 2]); a += (nr - (kb + BW).min(nc)) as u64; }
            jobs.push(a as u32);
            let syrk_pref = jobs.len() as u32;
            let mut b = 0u64;
            for &s in &act {
                jobs.push(b as u32);
                let (nc, nr) = (sup[5 * s as usize + 1], sup[5 * s as usize + 2]);
                let ke = (kb + BW).min(nc);
                if nc < WIDE { b += (nr - ke) as u64 * ((nc - ke + CH - 1) / CH) as u64; }
            }
            let wide: Vec<u32> = act.iter().copied().filter(|&s| { let nc = sup[5 * s as usize + 1]; nc >= WIDE && nc > kb + BW }).collect();
            jobs.push(b as u32);
            if a > u32::MAX as u64 || b > u32::MAX as u64 { return Err("a factorisation step has too many units".into()); }
            steps.push(Step { kb, job_off, njobs: act.len() as u32, trsm_pref, trsm_units: a as u32, syrk_pref, syrk_units: b as u32, wide });
            kb += BW;
        }
        let wide: Vec<u32> = (t0..t0 + nt).filter(|&t| sup[5 * tasks[4 * t as usize] as usize + 1] >= WIDE).collect();
        levels.push(Level { steps, t0, nt, push_pref, push_units: acc, wide });
    }
    lap("levels, tasks, steps");
    // where every input entry goes in the panels
    let mut pos = Vec::with_capacity(ent.len());
    for &(c, r) in &ent {
        let s = sup_of[c as usize] as usize;
        let (c0, nc, nr, off, rp0) = (sup[5 * s], sup[5 * s + 1], sup[5 * s + 2], sup[5 * s + 3], sup[5 * s + 4] as usize);
        let li = if r < c0 + nc { r - c0 } else {
            match rows[rp0 + nc as usize..rp0 + nr as usize].binary_search(&r) { Ok(q) => nc + q as u32, Err(_) => return Err("matrix entry outside the symbolic structure".into()) }
        };
        pos.push(off + li * nc + (c - c0));
    }
    lap("entry positions");
    Ok(Symbolic { n, perm, pinv, nsup, sup, rows, lsize, lnz, flops, levels, tasks, jobs, pos, max_nc })
}

/// GPU objects of one analysed matrix.
pub struct Numeric {
    pub sym: Symbolic,
    device: Device,
    queue: CommandQueue,
    pso: [ComputePipelineState; 7],
    l: Buffer,
    lhost: Buffer,
    b_sup: Buffer,
    b_rows: Buffer,
    b_tasks: Buffer,
    b_jobs: Buffer,
    b_pos: Buffer,
    b_vals: Buffer,
    b_info: Buffer,
    /// symmetric scaling 1/sqrt|a_ii| (old numbering)
    pub scale: Vec<f64>,
    /// 0, or 1 + the first column (new numbering) whose pivot was not positive
    pub info: u32,
    pub factored: bool,
    pub dispatches: u64,
}

unsafe impl Send for Numeric {}

fn private_copy(dev: &Device, q: &CommandQueue, data: &[u32]) -> Buffer {
    let bytes = (data.len().max(1) * 4) as u64;
    let s = dev.new_buffer_with_data(if data.is_empty() { [0u32].as_ptr() } else { data.as_ptr() } as *const c_void, bytes, MTLResourceOptions::StorageModeShared);
    let p = dev.new_buffer(bytes, MTLResourceOptions::StorageModePrivate);
    let cb = q.new_command_buffer();
    let b = cb.new_blit_command_encoder();
    b.copy_from_buffer(&s, 0, &p, 0, bytes);
    b.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    p
}

impl Numeric {
    pub fn new(device: &Device, sym: Symbolic) -> Result<Numeric, String> {
        let bytes = sym.lsize.max(1) * 4;
        if bytes > device.max_buffer_length() { return Err(format!("the factor needs {:.2} GB, more than one Metal buffer holds ({:.2} GB)", bytes as f64 / 1e9, device.max_buffer_length() as f64 / 1e9)); }
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        // the default language version follows the SDK the host program was built with; pin it
        opts.set_language_version(MTLLanguageVersion::V3_0);
        let lib = device.new_library_with_source(SRC, &opts).map_err(|e| format!("solver kernels failed to compile: {}", e))?;
        let mk = |n: &str| -> Result<ComputePipelineState, String> { let f = lib.get_function(n, None)?; device.new_compute_pipeline_state_with_function(&f) };
        let pso = [mk("k_scatter")?, mk("k_potrf")?, mk("k_trsm")?, mk("k_syrk")?, mk("k_push")?, mk("k_syrk_t")?, mk("k_push_t")?];
        let queue = device.new_command_queue();
        let l = device.new_buffer(bytes, MTLResourceOptions::StorageModePrivate);
        let lhost = device.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
        let b_sup = private_copy(device, &queue, &sym.sup);
        let b_rows = private_copy(device, &queue, &sym.rows);
        let b_tasks = private_copy(device, &queue, &sym.tasks);
        let b_jobs = private_copy(device, &queue, &sym.jobs);
        let b_pos = private_copy(device, &queue, &sym.pos);
        let b_vals = device.new_buffer((sym.pos.len().max(1) * 4) as u64, MTLResourceOptions::StorageModeShared);
        let b_info = device.new_buffer(16, MTLResourceOptions::StorageModeShared);
        Ok(Numeric { sym, device: device.clone(), queue, pso, l, lhost, b_sup, b_rows, b_tasks, b_jobs, b_pos, b_vals, b_info, scale: Vec::new(), info: 0, factored: false, dispatches: 0 })
    }

    /// Factorise: `vals[k]` is the value of input entry k and `diag[i]` the diagonal of row i (old numbering).
    pub fn factor(&mut self, vals: &[f64], diag: &[f64], rp: &[i32], ci: &[i32]) -> Result<(), String> {
        let n = self.sym.n;
        self.scale = diag.iter().map(|&d| if d.abs() > 0.0 { 1.0 / d.abs().sqrt() } else { 1.0 }).collect();
        // scaled values in single precision
        let dst = unsafe { std::slice::from_raw_parts_mut(self.b_vals.contents() as *mut f32, vals.len()) };
        for j in 0..n { for k in rp[j] as usize..rp[j + 1] as usize { dst[k] = (vals[k] * self.scale[j] * self.scale[ci[k] as usize]) as f32; } }
        unsafe { *(self.b_info.contents() as *mut u32) = u32::MAX };
        let mut nd = 0u64;
        let mut nd2 = 0u64;
        let mut failed = None;
        objc::rc::autoreleasepool(|| {
            let mut cb = self.queue.new_command_buffer().to_owned();
            let bl = cb.new_blit_command_encoder();
            bl.fill_buffer(&self.l, NSRange { location: 0, length: self.sym.lsize.max(1) * 4 }, 0);
            bl.end_encoding();
            let mut enc = cb.new_compute_command_encoder().to_owned();
            let mut in_cb = 0u32;
            let mut run = |enc: &ComputeCommandEncoder, k: usize, p: StepP, threads: u64, group: u64| {
                if threads == 0 { return; }
                enc.set_compute_pipeline_state(&self.pso[k]);
                enc.set_buffer(0, Some(&self.l), 0);
                match k {
                    0 => { enc.set_buffer(1, Some(&self.b_pos), 0); enc.set_buffer(2, Some(&self.b_vals), 0); }
                    4 => { enc.set_buffer(1, Some(&self.l), 0); enc.set_buffer(2, Some(&self.b_sup), 0); enc.set_buffer(3, Some(&self.b_rows), 0); enc.set_buffer(4, Some(&self.b_tasks), 0); }
                    _ => { enc.set_buffer(2, Some(&self.b_sup), 0); enc.set_buffer(4, Some(&self.b_jobs), 0); enc.set_buffer(5, Some(&self.b_info), 0); }
                }
                enc.set_bytes(6, std::mem::size_of::<StepP>() as u64, &p as *const StepP as *const c_void);
                enc.dispatch_thread_groups(MTLSize { width: (threads + group - 1) / group, height: 1, depth: 1 }, MTLSize { width: group, height: 1, depth: 1 });
                nd += 1;
            };
            // tiled kernels: a grid of 16 x 16 thread groups, sliced by tile rows to bound one dispatch
            let mut tiled = |enc: &ComputeCommandEncoder, k: usize, mut p: StepP, gx: u64, gy: u64, flops_per_tile: f64| {
                if gx == 0 || gy == 0 { return; }
                enc.set_compute_pipeline_state(&self.pso[k]);
                enc.set_buffer(0, Some(&self.l), 0);
                enc.set_buffer(1, Some(&self.l), 0);
                enc.set_buffer(2, Some(&self.b_sup), 0);
                enc.set_buffer(3, Some(&self.b_rows), 0);
                enc.set_buffer(4, Some(&self.b_tasks), 0);
                let rows_per = ((2.0e10 / (flops_per_tile * gx as f64).max(1.0)) as u64).max(1);
                let mut y = 0u64;
                while y < gy {
                    let h = rows_per.min(gy - y);
                    p.ubeg = y as u32;
                    enc.set_bytes(6, std::mem::size_of::<StepP>() as u64, &p as *const StepP as *const c_void);
                    enc.dispatch_thread_groups(MTLSize { width: gx, height: h, depth: 1 }, MTLSize { width: TS, height: TS, depth: 1 });
                    nd2 += 1;
                    y += h;
                }
            };
            // a long dispatch can hit the GPU watchdog, so large jobs go in slices of this many units
            let slice = |units: u64, per_unit: f64| -> u64 { ((2.0e9 / per_unit.max(1.0)) as u64).max(4096).min(units.max(1)) };
            run(&enc, 0, StepP { uend: self.sym.pos.len() as u32, ..Default::default() }, self.sym.pos.len() as u64, 64);
            for lv in &self.sym.levels {
                for st in &lv.steps {
                    let base = StepP { kb: st.kb, job_off: st.job_off, njobs: st.njobs, ..Default::default() };
                    run(&enc, 1, base, st.njobs as u64, 1);
                    run(&enc, 2, StepP { pref_off: st.trsm_pref, uend: st.trsm_units, ..base }, st.trsm_units as u64, 64);
                    let sl = slice(st.syrk_units as u64, (CH * BW * 2) as f64);
                    let mut u = 0u64;
                    while u < st.syrk_units as u64 {
                        let e = (u + sl).min(st.syrk_units as u64);
                        run(&enc, 3, StepP { pref_off: st.syrk_pref, ubeg: u as u32, uend: e as u32, ..base }, e - u, 64);
                        u = e;
                    }
                    for &sn in &st.wide {
                        let (nc, nr) = (self.sym.sup[5 * sn as usize + 1] as u64, self.sym.sup[5 * sn as usize + 2] as u64);
                        let ke = (st.kb + BW) as u64;
                        tiled(&enc, 5, StepP { kb: st.kb, job_off: sn, ..Default::default() }, (nc - ke + TS - 1) / TS, (nr - ke + TS - 1) / TS, (TS * TS * 2 * BW as u64) as f64);
                        in_cb += 1;
                    }
                    in_cb += 3;
                }
                for &t in &lv.wide {
                    let tk = &self.sym.tasks[4 * t as usize..4 * t as usize + 4];
                    let (dnc, dnr) = (self.sym.sup[5 * tk[0] as usize + 1] as u64, self.sym.sup[5 * tk[0] as usize + 2] as u64);
                    let (p0, p1) = (tk[2] as u64, tk[3] as u64);
                    tiled(&enc, 6, StepP { t0: t, ..Default::default() }, (p1 - p0 + TS - 1) / TS, (dnr - p0 + TS - 1) / TS, (TS * TS * 2 * dnc) as f64);
                    in_cb += 1;
                }
                // updates of the ancestors by this level's supernodes
                let sl = slice(lv.push_units, (CH as f64) * 2.0 * (self.sym.max_nc as f64).min(256.0));
                let mut u = 0u64;
                while u < lv.push_units {
                    let e = (u + sl).min(lv.push_units);
                    run(&enc, 4, StepP { njobs: lv.nt, pref_off: lv.push_pref, ubeg: u as u32, uend: e as u32, t0: lv.t0, ..Default::default() }, e - u, 64);
                    u = e;
                    in_cb += 1;
                }
                // keep the GPU fed while the rest is encoded
                if in_cb >= 256 {
                    enc.end_encoding();
                    cb.commit();
                    cb = self.queue.new_command_buffer().to_owned();
                    enc = cb.new_compute_command_encoder().to_owned();
                    in_cb = 0;
                }
            }
            enc.end_encoding();
            // the factor to host memory for the solves
            let bl = cb.new_blit_command_encoder();
            bl.copy_from_buffer(&self.l, 0, &self.lhost, 0, self.sym.lsize.max(1) * 4);
            bl.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            if cb.status() == MTLCommandBufferStatus::Error { failed = Some("GPU execution of the factorisation failed".to_string()); }
        });
        self.dispatches = nd + nd2;
        if let Some(e) = failed { return Err(e); }
        let info = unsafe { *(self.b_info.contents() as *const u32) };
        self.info = if info == u32::MAX { 0 } else { info };
        self.factored = true;
        let _ = &self.device;
        Ok(())
    }

    /// x <- (L L')^-1 x for the scaled, permuted system: `y` is in the new numbering.
    fn tri_solve(&self, y: &mut [f64]) {
        let s = &self.sym;
        let l = unsafe { std::slice::from_raw_parts(self.lhost.contents() as *const f32, s.lsize as usize) };
        let mut x = vec![0f64; s.max_nc as usize];
        for k in 0..s.nsup {
            let (c0, nc, nr, off, rp) = (s.sup[5 * k] as usize, s.sup[5 * k + 1] as usize, s.sup[5 * k + 2] as usize, s.sup[5 * k + 3] as usize, s.sup[5 * k + 4] as usize);
            for j in 0..nc {
                let row = &l[off + j * nc..off + j * nc + nc];
                let mut v = y[c0 + j];
                for q in 0..j { v -= row[q] as f64 * x[q]; }
                x[j] = v / row[j] as f64;
                y[c0 + j] = x[j];
            }
            if (nr - nc) * nc >= PAR {
                // rows below the diagonal block are independent: their dot products run on threads
                let xs = &x[..nc];
                let mut dots = vec![0f64; nr - nc];
                let per = (nr - nc).div_ceil(THREADS);
                std::thread::scope(|sc| {
                    for (t, out) in dots.chunks_mut(per).enumerate() {
                        sc.spawn(move || for (k, o) in out.iter_mut().enumerate() {
                            let i = nc + t * per + k;
                            let row = &l[off + i * nc..off + i * nc + nc];
                            let mut v = 0f64;
                            for q in 0..nc { v += row[q] as f64 * xs[q]; }
                            *o = v;
                        });
                    }
                });
                for i in nc..nr { y[s.rows[rp + i] as usize] -= dots[i - nc]; }
            } else {
                for i in nc..nr {
                    let row = &l[off + i * nc..off + i * nc + nc];
                    let mut v = 0f64;
                    for q in 0..nc { v += row[q] as f64 * x[q]; }
                    y[s.rows[rp + i] as usize] -= v;
                }
            }
        }
        for k in (0..s.nsup).rev() {
            let (c0, nc, nr, off, rp) = (s.sup[5 * k] as usize, s.sup[5 * k + 1] as usize, s.sup[5 * k + 2] as usize, s.sup[5 * k + 3] as usize, s.sup[5 * k + 4] as usize);
            for j in 0..nc { x[j] = y[c0 + j]; }
            if (nr - nc) * nc >= PAR {
                let per = (nr - nc).div_ceil(THREADS);
                let yr: &[f64] = y;
                let parts: Vec<Vec<f64>> = std::thread::scope(|sc| {
                    let hs: Vec<_> = (0..THREADS).map(|t| sc.spawn(move || {
                        let mut acc = vec![0f64; nc];
                        for i in (nc + t * per).min(nr)..(nc + (t + 1) * per).min(nr) {
                            let row = &l[off + i * nc..off + i * nc + nc];
                            let yi = yr[s.rows[rp + i] as usize];
                            if yi != 0.0 { for q in 0..nc { acc[q] += row[q] as f64 * yi; } }
                        }
                        acc
                    })).collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for a in &parts { for q in 0..nc { x[q] -= a[q]; } }
            } else {
                for i in nc..nr {
                    let row = &l[off + i * nc..off + i * nc + nc];
                    let yi = y[s.rows[rp + i] as usize];
                    if yi != 0.0 { for q in 0..nc { x[q] -= row[q] as f64 * yi; } }
                }
            }
            for j in (0..nc).rev() {
                let mut v = x[j];
                for i in j + 1..nc { v -= l[off + i * nc + j] as f64 * x[i]; }
                x[j] = v / l[off + j * nc + j] as f64;
                y[c0 + j] = x[j];
            }
        }
    }

    /// One application of the single-precision factor: x ~ A^-1 b (old numbering).
    pub fn apply(&self, b: &[f64]) -> Vec<f64> {
        let s = &self.sym;
        let mut y: Vec<f64> = s.perm.iter().map(|&o| b[o as usize] * self.scale[o as usize]).collect();
        self.tri_solve(&mut y);
        let mut x = vec![0f64; s.n];
        for (k, &o) in s.perm.iter().enumerate() { x[o as usize] = y[k] * self.scale[o as usize]; }
        x
    }
}

/// y = A x for A given by its lower triangle by rows.
pub fn matvec(n: usize, rp: &[i32], ci: &[i32], ax: &[f64], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0f64; n];
    for j in 0..n {
        let mut acc = 0f64;
        for k in rp[j] as usize..rp[j + 1] as usize {
            let i = ci[k] as usize;
            acc += ax[k] * x[i];
            if i != j { y[i] += ax[k] * x[j]; }
        }
        y[j] += acc;
    }
    y
}

/// Solve with double-precision iterative refinement. Returns (x, steps, relative residual).
pub fn solve_refined(num: &Numeric, n: usize, rp: &[i32], ci: &[i32], ax: &[f64], b: &[f64], max_steps: usize) -> (Vec<f64>, usize, f64) {
    let nb = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(f64::MIN_POSITIVE);
    let mut x = num.apply(b);
    let mut res = f64::INFINITY;
    let mut steps = 0;
    loop {
        let ax_ = matvec(n, rp, ci, ax, &x);
        let r: Vec<f64> = b.iter().zip(&ax_).map(|(b, y)| b - y).collect();
        let now = r.iter().map(|v| v * v).sum::<f64>().sqrt() / nb;
        if !(now < res) { break; }
        res = now;
        if res < 1e-14 || steps >= max_steps { break; }
        let d = num.apply(&r);
        let xn: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a + b).collect();
        let prev = std::mem::replace(&mut x, xn);
        steps += 1;
        // keep the better iterate if the next residual turns out worse
        let chk = matvec(n, rp, ci, ax, &x);
        let nn = b.iter().zip(&chk).map(|(b, y)| (b - y) * (b - y)).sum::<f64>().sqrt() / nb;
        if !(nn < res) { x = prev; steps -= 1; break; }
    }
    (x, steps, res)
}
