//! cuDSS and CUDA-runtime entry points, backed by the Metal sparse Cholesky of `dss`.
//!
//! The subset is what a host program needs to analyse, factorise and solve one symmetric positive
//! definite system in CSR form (cuDSS 0.8 calling sequence). The factor is single precision on
//! the GPU. When the caller's data is FP64 the solve refines in double precision on the host and
//! fails (so the caller can fall back) if the refined residual stays above 1e-9.
#![allow(non_snake_case, clippy::missing_safety_doc)]

use crate::capi::{ensure_rt, with_rt};
use crate::dss::{self, Numeric};
use std::ffi::{c_char, c_void};

type P = *mut c_void;
const OK: i32 = 0;
const ALLOC_FAILED: i32 = 2;
const INVALID: i32 = 3;
const NOT_SUPPORTED: i32 = 4;
const EXEC_FAILED: i32 = 5;
const R_32F: i32 = 0;
const R_64F: i32 = 1;
const MTYPE_SPD: i32 = 3;

struct Config { ir_steps: i32 }
struct Csr { n: usize, nnz: usize, row_start: u64, col: u64, vals: u64, vtype: i32, mtype: i32 }
struct Dn { vals: u64, vtype: i32 }
enum Matrix { Csr(Csr), Dn(Dn) }
#[derive(Default)]
struct Data { num: Option<Numeric>, rp: Vec<i32>, ci: Vec<i32>, ax: Vec<f64>, info: i32 }

fn debug() -> bool { std::env::var("TELLUDA_DEBUG").is_ok() }

// ---- CUDA runtime (cudart) on the telluda heap ----
#[no_mangle] pub unsafe extern "C" fn cudaGetDeviceCount(n: *mut i32) -> i32 { *n = if ensure_rt() { 1 } else { 0 }; 0 }
#[no_mangle] pub unsafe extern "C" fn cudaMalloc(p: *mut P, bytes: usize) -> i32 {
    if !ensure_rt() { return 100; }
    match with_rt(|rt| rt.alloc(bytes as u64)).flatten() { Some(a) => { *p = a as usize as P; 0 } None => 2 }
}
#[no_mangle] pub extern "C" fn cudaFree(p: P) -> i32 { with_rt(|rt| { let _ = rt.sync(); rt.dealloc(p as u64); }); 0 }
#[no_mangle] pub unsafe extern "C" fn cudaMemcpy(dst: P, src: *const c_void, n: usize, kind: i32) -> i32 {
    let r = with_rt(|rt| match kind {
        1 => rt.write(dst as u64, std::slice::from_raw_parts(src as *const u8, n)),
        2 => rt.read(src as u64, std::slice::from_raw_parts_mut(dst as *mut u8, n)),
        3 => rt.copy(dst as u64, src as u64, n as u64),
        _ => Err("unsupported cudaMemcpy kind".into()),
    });
    match r { Some(Ok(())) => 0, _ => 1 }
}
#[no_mangle] pub extern "C" fn cudaDeviceSynchronize() -> i32 { match with_rt(|rt| rt.sync()) { Some(Ok(())) => 0, _ => 719 } }
#[no_mangle] pub extern "C" fn cudaGetErrorString(st: i32) -> *const c_char {
    (match st { 0 => "no error\0", 1 => "invalid value\0", 2 => "out of memory\0", 100 => "no CUDA-capable device (telluda: no Metal device)\0", 719 => "launch failed\0", _ => "telluda: CUDA error\0" }).as_ptr() as *const c_char
}

// ---- cuDSS ----
#[no_mangle] pub unsafe extern "C" fn cudssGetProperty(prop: i32, v: *mut i32) -> i32 { *v = match prop { 0 => 0, 1 => 8, _ => 0 }; OK }
#[no_mangle] pub unsafe extern "C" fn cudssCreate(h: *mut P) -> i32 { if !ensure_rt() { return 1; } *h = 1usize as P; OK }
#[no_mangle] pub extern "C" fn cudssDestroy(_h: P) -> i32 { OK }
#[no_mangle] pub unsafe extern "C" fn cudssConfigCreate(c: *mut P) -> i32 { *c = Box::into_raw(Box::new(Config { ir_steps: 0 })) as P; OK }
#[no_mangle] pub unsafe extern "C" fn cudssConfigDestroy(c: P) -> i32 { if !c.is_null() { drop(Box::from_raw(c as *mut Config)); } OK }
#[no_mangle] pub unsafe extern "C" fn cudssConfigSet(c: P, param: i32, v: *const c_void, size: usize) -> i32 {
    // only the refinement steps change what this solver does; the other settings are accepted and ignored
    if param == 5 && size >= 4 { (*(c as *mut Config)).ir_steps = *(v as *const i32); }
    OK
}
#[no_mangle] pub unsafe extern "C" fn cudssDataCreate(_h: P, d: *mut P) -> i32 { *d = Box::into_raw(Box::new(Data::default())) as P; OK }
#[no_mangle] pub unsafe extern "C" fn cudssDataDestroy(_h: P, d: P) -> i32 { if !d.is_null() { drop(Box::from_raw(d as *mut Data)); } OK }
#[no_mangle] pub unsafe extern "C" fn cudssDataGet(_h: P, d: P, param: i32, v: P, size: usize, written: *mut usize) -> i32 {
    let data = &*(d as *mut Data);
    std::ptr::write_bytes(v as *mut u8, 0, size);
    match (param, &data.num) {
        (0, _) if size >= 4 => *(v as *mut i32) = data.info,
        (1, Some(n)) if size >= 8 => *(v as *mut i64) = n.sym.lnz as i64,
        _ => {}
    }
    if !written.is_null() { *written = size; }
    OK
}
#[no_mangle] pub unsafe extern "C" fn cudssMatrixCreateCsr(m: *mut P, nrows: i64, _ncols: i64, nnz: i64, row_start: P, _row_end: P, col: P, vals: P,
    _it0: i32, _it1: i32, vtype: i32, mtype: i32, _mview: i32, base: i32) -> i32 {
    if base != 0 { return NOT_SUPPORTED; }
    *m = Box::into_raw(Box::new(Matrix::Csr(Csr { n: nrows as usize, nnz: nnz as usize, row_start: row_start as u64, col: col as u64, vals: vals as u64, vtype, mtype }))) as P;
    OK
}
#[no_mangle] pub unsafe extern "C" fn cudssMatrixCreateDn(m: *mut P, _nrows: i64, _ncols: i64, _ld: i64, vals: P, vtype: i32, _layout: i32) -> i32 {
    *m = Box::into_raw(Box::new(Matrix::Dn(Dn { vals: vals as u64, vtype }))) as P;
    OK
}
#[no_mangle] pub unsafe extern "C" fn cudssMatrixDestroy(m: P) -> i32 { if !m.is_null() { drop(Box::from_raw(m as *mut Matrix)); } OK }

fn read_vec<T: Copy + Default>(rt: &mut crate::rt::Runtime, addr: u64, n: usize) -> Result<Vec<T>, String> {
    let mut v = vec![T::default(); n];
    rt.read(addr, unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) })?;
    Ok(v)
}
fn read_real(rt: &mut crate::rt::Runtime, addr: u64, n: usize, vtype: i32) -> Result<Vec<f64>, String> {
    if vtype == R_32F { Ok(read_vec::<f32>(rt, addr, n)?.into_iter().map(|v| v as f64).collect()) } else { read_vec::<f64>(rt, addr, n) }
}

#[no_mangle] pub unsafe extern "C" fn cudssExecute(_h: P, phase: i32, config: P, data: P, a: P, x: P, b: P) -> i32 {
    let (Matrix::Csr(csr), d) = (&*(a as *mut Matrix), &mut *(data as *mut Data)) else { return INVALID };
    if csr.vtype != R_32F && csr.vtype != R_64F { return NOT_SUPPORTED; }
    let r = with_rt(|rt| -> Result<i32, String> {
        let t = std::time::Instant::now();
        if phase & 3 != 0 {
            // analysis
            if csr.mtype != MTYPE_SPD { return Ok(NOT_SUPPORTED); }
            d.rp = read_vec::<i32>(rt, csr.row_start, csr.n + 1)?;
            d.ci = read_vec::<i32>(rt, csr.col, csr.nnz)?;
            let sym = dss::analyse(csr.n, &d.rp, &d.ci)?;
            if debug() { eprintln!("telluda dss: analysis {:.3} s, n {}, {} supernodes, nnz(L) {}, widest {}, {:.3e} flops", t.elapsed().as_secs_f64(), csr.n, sym.nsup, sym.lnz, sym.max_nc, sym.flops); }
            d.num = Some(match Numeric::new(&rt.device, sym) { Ok(n) => n, Err(e) => { eprintln!("telluda dss: {}", e); return Ok(ALLOC_FAILED); } });
        }
        if phase & 4 != 0 {
            let Some(num) = d.num.as_mut() else { return Ok(INVALID) };
            d.ax = read_real(rt, csr.vals, csr.nnz, csr.vtype)?;
            let diag: Vec<f64> = (0..csr.n).map(|j| d.ax[d.rp[j + 1] as usize - 1]).collect();
            num.factor(&d.ax, &diag, &d.rp, &d.ci)?;
            d.info = num.info as i32;
            if debug() { eprintln!("telluda dss: factorisation {:.3} s, {} dispatches, {:.1} GFLOP/s, info {}", t.elapsed().as_secs_f64(), num.dispatches, num.sym.flops / t.elapsed().as_secs_f64() / 1e9, num.info); }
        }
        if phase & 0x3f0 != 0 {
            let (Matrix::Dn(mx), Matrix::Dn(mb)) = (&*(x as *mut Matrix), &*(b as *mut Matrix)) else { return Ok(INVALID) };
            let Some(num) = d.num.as_ref().filter(|n| n.factored) else { return Ok(INVALID) };
            let rhs = read_real(rt, mb.vals, csr.n, mb.vtype)?;
            let ir = if config.is_null() { 0 } else { (*(config as *mut Config)).ir_steps.max(0) as usize };
            let (sol, steps, res) = if mx.vtype == R_64F {
                // FP64 data: the single-precision factor is refined to double accuracy
                dss::solve_refined(num, csr.n, &d.rp, &d.ci, &d.ax, &rhs, 30)
            } else if ir > 0 {
                dss::solve_refined(num, csr.n, &d.rp, &d.ci, &d.ax, &rhs, ir)
            } else { (num.apply(&rhs), 0, f64::NAN) };
            if debug() { eprintln!("telluda dss: solve {:.3} s, {} refinement steps, relative residual {:.2e}", t.elapsed().as_secs_f64(), steps, res); }
            if mx.vtype == R_64F {
                if !(res < 1e-9) { eprintln!("telluda dss: refinement stopped at a relative residual of {:.2e}; the single-precision factor is not accurate enough for this matrix", res); return Ok(EXEC_FAILED); }
                rt.write(mx.vals, std::slice::from_raw_parts(sol.as_ptr() as *const u8, 8 * csr.n))?;
            } else {
                let s32: Vec<f32> = sol.iter().map(|&v| v as f32).collect();
                rt.write(mx.vals, std::slice::from_raw_parts(s32.as_ptr() as *const u8, 4 * csr.n))?;
            }
        }
        Ok(OK)
    });
    match r { Some(Ok(st)) => st, Some(Err(e)) => { eprintln!("telluda dss: {}", e); EXEC_FAILED } None => 1 }
}
