//! NVRTC-compatible runtime compiler: CUDA C -> PTX through clang's NVPTX back-end.
#![allow(non_snake_case, clippy::missing_safety_doc)]

use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::PathBuf;
use std::process::Command;

const HEADER: &str = include_str!("../include/telluda_cuda.h");

pub struct Program { src: String, ptx: Vec<u8>, log: Vec<u8> }

/// clang++ with the NVPTX target: `TELLUDA_CLANG`, or the toolchain folder next to the crate.
pub fn find_clang() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("TELLUDA_CLANG") { return Some(PathBuf::from(p)); }
    let tc = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/toolchain"));
    for e in std::fs::read_dir(tc).ok()?.flatten() {
        let c = e.path().join("bin/clang++");
        if c.exists() { return Some(c); }
    }
    None
}

/// Compile CUDA C source to PTX text.
pub fn compile(src: &str) -> Result<String, String> {
    let clang = find_clang().ok_or("no clang with the NVPTX target (set TELLUDA_CLANG)")?;
    let dir = std::env::temp_dir().join(format!("telluda-{}-{:x}", std::process::id(), src.len()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (cu, ptx, hdr) = (dir.join("k.cu"), dir.join("k.ptx"), dir.join("telluda_cuda.h"));
    std::fs::write(&hdr, HEADER).map_err(|e| e.to_string())?;
    std::fs::write(&cu, src).map_err(|e| e.to_string())?;
    // TELLUDA_CLANG_FLAGS: extra clang flags (space separated), placed after the defaults
    let extra: Vec<String> = std::env::var("TELLUDA_CLANG_FLAGS").map(|f| f.split_whitespace().map(|x| x.to_string()).collect()).unwrap_or_default();
    let out = Command::new(clang)
        .args(["-x", "cuda", "--cuda-device-only", "-nocudainc", "-nocudalib", "-fms-extensions", "-O2", "-w", "-mllvm", "-inline-threshold=100000", "-S"])
        .args(&extra).arg("-include").arg(&hdr).arg(&cu).arg("-o").arg(&ptx)
        .output().map_err(|e| format!("cannot run clang: {}", e))?;
    let res = if out.status.success() { std::fs::read_to_string(&ptx).map_err(|e| e.to_string()) } else { Err(String::from_utf8_lossy(&out.stderr).into_owned()) };
    let _ = std::fs::remove_dir_all(&dir);
    res
}

#[no_mangle] pub unsafe extern "C" fn nvrtcVersion(major: *mut c_int, minor: *mut c_int) -> c_int { *major = 12; *minor = 0; 0 }
#[no_mangle] pub unsafe extern "C" fn nvrtcCreateProgram(prog: *mut *mut c_void, src: *const c_char, _name: *const c_char, _nh: c_int, _h: *const *const c_char, _inc: *const *const c_char) -> c_int {
    let Ok(s) = CStr::from_ptr(src).to_str() else { return 4 };
    *prog = Box::into_raw(Box::new(Program { src: s.to_string(), ptx: vec![0], log: vec![0] })) as *mut c_void;
    0
}
#[no_mangle] pub unsafe extern "C" fn nvrtcDestroyProgram(prog: *mut *mut c_void) -> c_int {
    if !prog.is_null() && !(*prog).is_null() { drop(Box::from_raw(*prog as *mut Program)); *prog = std::ptr::null_mut(); }
    0
}
#[no_mangle] pub unsafe extern "C" fn nvrtcCompileProgram(prog: *mut c_void, _n: c_int, _opts: *const *const c_char) -> c_int {
    let p = &mut *(prog as *mut Program);
    match compile(&p.src) {
        Ok(t) => { p.ptx = t.into_bytes(); p.ptx.push(0); 0 }
        Err(e) => { p.log = e.into_bytes(); p.log.push(0); 6 } // NVRTC_ERROR_COMPILATION
    }
}
#[no_mangle] pub unsafe extern "C" fn nvrtcGetPTXSize(prog: *mut c_void, n: *mut usize) -> c_int { *n = (*(prog as *mut Program)).ptx.len(); 0 }
#[no_mangle] pub unsafe extern "C" fn nvrtcGetPTX(prog: *mut c_void, out: *mut c_char) -> c_int {
    let p = &*(prog as *mut Program);
    std::ptr::copy_nonoverlapping(p.ptx.as_ptr(), out as *mut u8, p.ptx.len());
    0
}
#[no_mangle] pub unsafe extern "C" fn nvrtcGetProgramLogSize(prog: *mut c_void, n: *mut usize) -> c_int { *n = (*(prog as *mut Program)).log.len(); 0 }
#[no_mangle] pub unsafe extern "C" fn nvrtcGetProgramLog(prog: *mut c_void, out: *mut c_char) -> c_int {
    let p = &*(prog as *mut Program);
    std::ptr::copy_nonoverlapping(p.log.as_ptr(), out as *mut u8, p.log.len());
    0
}
