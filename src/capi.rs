//! C ABI: a subset of the CUDA driver API (`cuda.h`).
#![allow(non_snake_case, clippy::missing_safety_doc)]

use crate::rt::{self, FuncData, ModuleData, Runtime};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::Mutex;

pub type CUresult = c_int;
pub type CUdeviceptr = u64;
pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
pub const CUDA_ERROR_NOT_INITIALIZED: CUresult = 3;
pub const CUDA_ERROR_NO_DEVICE: CUresult = 100;
pub const CUDA_ERROR_INVALID_SOURCE: CUresult = 300;
pub const CUDA_ERROR_FILE_NOT_FOUND: CUresult = 301;
pub const CUDA_ERROR_INVALID_HANDLE: CUresult = 400;
pub const CUDA_ERROR_NOT_FOUND: CUresult = 500;
pub const CUDA_ERROR_LAUNCH_FAILED: CUresult = 719;

static RT: Mutex<Option<Runtime>> = Mutex::new(None);
static LAST_ERR: Mutex<String> = Mutex::new(String::new());

fn fail(code: CUresult, msg: String) -> CUresult {
    if std::env::var("TELLUDA_QUIET").is_err() { eprintln!("telluda: {}", msg); }
    *LAST_ERR.lock().unwrap() = msg;
    code
}

fn with<F: FnOnce(&mut Runtime) -> CUresult>(f: F) -> CUresult {
    let mut g = RT.lock().unwrap();
    match g.as_mut() { Some(rt) => f(rt), None => CUDA_ERROR_NOT_INITIALIZED }
}

/// last error message of the calling process (telluda extension)
#[no_mangle]
pub unsafe extern "C" fn telludaLastError(buf: *mut c_char, len: c_int) {
    let s = LAST_ERR.lock().unwrap();
    let n = s.len().min((len.max(1) - 1) as usize);
    std::ptr::copy_nonoverlapping(s.as_ptr(), buf as *mut u8, n);
    *buf.add(n) = 0;
}

#[no_mangle] pub extern "C" fn cuInit(_flags: c_uint) -> CUresult { if rt::devices().is_empty() { CUDA_ERROR_NO_DEVICE } else { CUDA_SUCCESS } }
#[no_mangle] pub unsafe extern "C" fn cuDriverGetVersion(v: *mut c_int) -> CUresult { *v = 12000; CUDA_SUCCESS }
#[no_mangle] pub unsafe extern "C" fn cuDeviceGetCount(n: *mut c_int) -> CUresult { *n = rt::devices().len() as c_int; CUDA_SUCCESS }
#[no_mangle] pub unsafe extern "C" fn cuDeviceGet(dev: *mut c_int, ordinal: c_int) -> CUresult {
    if ordinal < 0 || ordinal as usize >= rt::devices().len() { return CUDA_ERROR_INVALID_VALUE; }
    *dev = ordinal; CUDA_SUCCESS
}
#[no_mangle] pub unsafe extern "C" fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: c_int) -> CUresult {
    let d = rt::devices();
    let Some(d) = d.get(dev as usize) else { return CUDA_ERROR_INVALID_VALUE };
    let s = format!("{} (Metal)", d.name());
    let n = s.len().min((len.max(1) - 1) as usize);
    std::ptr::copy_nonoverlapping(s.as_ptr(), name as *mut u8, n);
    *name.add(n) = 0;
    CUDA_SUCCESS
}
#[no_mangle] pub unsafe extern "C" fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: c_int) -> CUresult {
    let d = rt::devices();
    let Some(d) = d.get(dev as usize) else { return CUDA_ERROR_INVALID_VALUE };
    *bytes = d.recommended_max_working_set_size() as usize; CUDA_SUCCESS
}
#[no_mangle] pub unsafe extern "C" fn cuDeviceTotalMem(bytes: *mut usize, dev: c_int) -> CUresult { cuDeviceTotalMem_v2(bytes, dev) }

#[no_mangle] pub unsafe extern "C" fn cuCtxCreate_v2(ctx: *mut *mut c_void, _flags: c_uint, dev: c_int) -> CUresult {
    let mut g = RT.lock().unwrap();
    if g.is_none() {
        match Runtime::new(dev.max(0) as usize) { Ok(r) => *g = Some(r), Err(e) => return fail(CUDA_ERROR_NO_DEVICE, e) }
    }
    if !ctx.is_null() { *ctx = 1usize as *mut c_void; }
    CUDA_SUCCESS
}
#[no_mangle] pub unsafe extern "C" fn cuCtxCreate(ctx: *mut *mut c_void, flags: c_uint, dev: c_int) -> CUresult { cuCtxCreate_v2(ctx, flags, dev) }
#[no_mangle] pub unsafe extern "C" fn cuDevicePrimaryCtxRetain(ctx: *mut *mut c_void, dev: c_int) -> CUresult { cuCtxCreate_v2(ctx, 0, dev) }
#[no_mangle] pub extern "C" fn cuDevicePrimaryCtxRelease(_dev: c_int) -> CUresult { CUDA_SUCCESS }
#[no_mangle] pub extern "C" fn cuCtxDestroy_v2(_ctx: *mut c_void) -> CUresult {
    let mut g = RT.lock().unwrap();
    if let Some(rt) = g.as_mut() {
        let _ = rt.sync();
        if std::env::var("TELLUDA_STATS").is_ok() { eprint!("{}", rt.stats_text()); }
    }
    *g = None;
    CUDA_SUCCESS
}
#[no_mangle] pub extern "C" fn cuCtxDestroy(ctx: *mut c_void) -> CUresult { cuCtxDestroy_v2(ctx) }
#[no_mangle] pub extern "C" fn cuCtxSetCurrent(_ctx: *mut c_void) -> CUresult { CUDA_SUCCESS }
#[no_mangle] pub extern "C" fn cuCtxPushCurrent_v2(_ctx: *mut c_void) -> CUresult { CUDA_SUCCESS }
#[no_mangle] pub unsafe extern "C" fn cuCtxPopCurrent_v2(ctx: *mut *mut c_void) -> CUresult { if !ctx.is_null() { *ctx = 1usize as *mut c_void; } CUDA_SUCCESS }
#[no_mangle] pub unsafe extern "C" fn cuCtxGetCurrent(ctx: *mut *mut c_void) -> CUresult {
    *ctx = if RT.lock().unwrap().is_some() { 1usize as *mut c_void } else { std::ptr::null_mut() }; CUDA_SUCCESS
}
#[no_mangle] pub extern "C" fn cuCtxSynchronize() -> CUresult {
    with(|rt| match rt.sync() { Ok(()) => CUDA_SUCCESS, Err(e) => fail(CUDA_ERROR_LAUNCH_FAILED, e) })
}

#[no_mangle] pub unsafe extern "C" fn cuMemAlloc_v2(ptr: *mut CUdeviceptr, size: usize) -> CUresult {
    with(|rt| match rt.alloc(size as u64) { Some(p) => { *ptr = p; CUDA_SUCCESS } None => fail(CUDA_ERROR_OUT_OF_MEMORY, format!("out of device memory ({} bytes requested, heap {} MB; set TELLUDA_HEAP_MB)", size, rt.heap_size >> 20)) })
}
#[no_mangle] pub unsafe extern "C" fn cuMemAlloc(ptr: *mut CUdeviceptr, size: usize) -> CUresult { cuMemAlloc_v2(ptr, size) }
#[no_mangle] pub extern "C" fn cuMemFree_v2(ptr: CUdeviceptr) -> CUresult {
    with(|rt| { let _ = rt.sync(); if rt.dealloc(ptr) { CUDA_SUCCESS } else { CUDA_ERROR_INVALID_VALUE } })
}
#[no_mangle] pub extern "C" fn cuMemFree(ptr: CUdeviceptr) -> CUresult { cuMemFree_v2(ptr) }
#[no_mangle] pub unsafe extern "C" fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult {
    with(|rt| { *free = rt.free_bytes() as usize; *total = rt.heap_size as usize; CUDA_SUCCESS })
}
#[no_mangle] pub unsafe extern "C" fn cuMemGetInfo(free: *mut usize, total: *mut usize) -> CUresult { cuMemGetInfo_v2(free, total) }
#[no_mangle] pub unsafe extern "C" fn cuMemcpyHtoD_v2(dst: CUdeviceptr, src: *const c_void, n: usize) -> CUresult {
    with(|rt| match rt.write(dst, std::slice::from_raw_parts(src as *const u8, n)) { Ok(()) => CUDA_SUCCESS, Err(e) => fail(CUDA_ERROR_INVALID_VALUE, e) })
}
#[no_mangle] pub unsafe extern "C" fn cuMemcpyHtoD(dst: CUdeviceptr, src: *const c_void, n: usize) -> CUresult { cuMemcpyHtoD_v2(dst, src, n) }
#[no_mangle] pub unsafe extern "C" fn cuMemcpyHtoDAsync_v2(dst: CUdeviceptr, src: *const c_void, n: usize, _s: *mut c_void) -> CUresult { cuMemcpyHtoD_v2(dst, src, n) }
#[no_mangle] pub unsafe extern "C" fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, n: usize) -> CUresult {
    with(|rt| match rt.read(src, std::slice::from_raw_parts_mut(dst as *mut u8, n)) { Ok(()) => CUDA_SUCCESS, Err(e) => fail(CUDA_ERROR_LAUNCH_FAILED, e) })
}
#[no_mangle] pub unsafe extern "C" fn cuMemcpyDtoH(dst: *mut c_void, src: CUdeviceptr, n: usize) -> CUresult { cuMemcpyDtoH_v2(dst, src, n) }
#[no_mangle] pub unsafe extern "C" fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: CUdeviceptr, n: usize, _s: *mut c_void) -> CUresult { cuMemcpyDtoH_v2(dst, src, n) }
#[no_mangle] pub extern "C" fn cuMemcpyDtoD_v2(dst: CUdeviceptr, src: CUdeviceptr, n: usize) -> CUresult {
    with(|rt| match rt.copy(dst, src, n as u64) { Ok(()) => CUDA_SUCCESS, Err(e) => fail(CUDA_ERROR_INVALID_VALUE, e) })
}
#[no_mangle] pub extern "C" fn cuMemcpyDtoD(dst: CUdeviceptr, src: CUdeviceptr, n: usize) -> CUresult { cuMemcpyDtoD_v2(dst, src, n) }
#[no_mangle] pub extern "C" fn cuMemsetD8_v2(dst: CUdeviceptr, v: u8, n: usize) -> CUresult {
    with(|rt| match rt.write(dst, &vec![v; n]) { Ok(()) => CUDA_SUCCESS, Err(e) => fail(CUDA_ERROR_INVALID_VALUE, e) })
}
#[no_mangle] pub extern "C" fn cuMemsetD8(dst: CUdeviceptr, v: u8, n: usize) -> CUresult { cuMemsetD8_v2(dst, v, n) }
#[no_mangle] pub extern "C" fn cuMemsetD32_v2(dst: CUdeviceptr, v: u32, n: usize) -> CUresult {
    let bytes: Vec<u8> = std::iter::repeat(v.to_le_bytes()).take(n).flatten().collect();
    with(|rt| match rt.write(dst, &bytes) { Ok(()) => CUDA_SUCCESS, Err(e) => fail(CUDA_ERROR_INVALID_VALUE, e) })
}
#[no_mangle] pub extern "C" fn cuMemsetD32(dst: CUdeviceptr, v: u32, n: usize) -> CUresult { cuMemsetD32_v2(dst, v, n) }

#[no_mangle] pub unsafe extern "C" fn cuModuleLoadData(module: *mut *mut c_void, image: *const c_void) -> CUresult {
    let Ok(src) = CStr::from_ptr(image as *const c_char).to_str() else { return CUDA_ERROR_INVALID_SOURCE };
    with(|rt| match rt.load_module(src) {
        Ok(m) => { *module = Box::into_raw(m) as *mut c_void; CUDA_SUCCESS }
        Err(e) => fail(CUDA_ERROR_INVALID_SOURCE, e),
    })
}
#[no_mangle] pub unsafe extern "C" fn cuModuleLoadDataEx(module: *mut *mut c_void, image: *const c_void, _n: c_uint, _o: *mut c_void, _v: *mut *mut c_void) -> CUresult { cuModuleLoadData(module, image) }
#[no_mangle] pub unsafe extern "C" fn cuModuleLoad(module: *mut *mut c_void, fname: *const c_char) -> CUresult {
    let Ok(path) = CStr::from_ptr(fname).to_str() else { return CUDA_ERROR_FILE_NOT_FOUND };
    let Ok(src) = std::fs::read_to_string(path) else { return fail(CUDA_ERROR_FILE_NOT_FOUND, format!("cannot read {}", path)) };
    let Ok(c) = std::ffi::CString::new(src) else { return CUDA_ERROR_INVALID_SOURCE };
    cuModuleLoadData(module, c.as_ptr() as *const c_void)
}
#[no_mangle] pub unsafe extern "C" fn cuModuleUnload(module: *mut c_void) -> CUresult {
    if module.is_null() { return CUDA_ERROR_INVALID_HANDLE; }
    with(|rt| {
        let _ = rt.sync();
        let m = Box::from_raw(module as *mut ModuleData);
        for (a, _) in m.globals.values() { rt.dealloc(*a); }
        CUDA_SUCCESS
    })
}
#[no_mangle] pub unsafe extern "C" fn cuModuleGetFunction(func: *mut *mut c_void, module: *mut c_void, name: *const c_char) -> CUresult {
    if module.is_null() { return CUDA_ERROR_INVALID_HANDLE; }
    let Ok(name) = CStr::from_ptr(name).to_str() else { return CUDA_ERROR_INVALID_VALUE };
    with(|rt| {
        let m = &mut *(module as *mut ModuleData);
        match rt.get_function(m, name) {
            Ok(f) => { *func = f as *const FuncData as *mut c_void; CUDA_SUCCESS }
            Err(e) => fail(CUDA_ERROR_NOT_FOUND, e),
        }
    })
}
#[no_mangle] pub unsafe extern "C" fn cuModuleGetGlobal_v2(ptr: *mut CUdeviceptr, bytes: *mut usize, module: *mut c_void, name: *const c_char) -> CUresult {
    if module.is_null() { return CUDA_ERROR_INVALID_HANDLE; }
    let Ok(name) = CStr::from_ptr(name).to_str() else { return CUDA_ERROR_INVALID_VALUE };
    let m = &*(module as *mut ModuleData);
    match m.globals.get(name) {
        Some(&(a, s)) => { if !ptr.is_null() { *ptr = a; } if !bytes.is_null() { *bytes = s; } CUDA_SUCCESS }
        None => CUDA_ERROR_NOT_FOUND,
    }
}
#[no_mangle] pub unsafe extern "C" fn cuModuleGetGlobal(ptr: *mut CUdeviceptr, bytes: *mut usize, module: *mut c_void, name: *const c_char) -> CUresult { cuModuleGetGlobal_v2(ptr, bytes, module, name) }

#[no_mangle] pub unsafe extern "C" fn cuLaunchKernel(f: *mut c_void, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint,
    _shared: c_uint, _stream: *mut c_void, params: *mut *mut c_void, _extra: *mut *mut c_void) -> CUresult {
    if f.is_null() { return CUDA_ERROR_INVALID_HANDLE; }
    let fd = &*(f as *const FuncData);
    let args: Vec<&[u8]> = fd.info.params.iter().enumerate().map(|(i, &(_, size))| std::slice::from_raw_parts(*params.add(i) as *const u8, size)).collect();
    with(|rt| match rt.launch(fd, [gx, gy, gz], [bx, by, bz], &args) { Ok(()) => CUDA_SUCCESS, Err(e) => fail(CUDA_ERROR_INVALID_VALUE, e) })
}

#[no_mangle] pub unsafe extern "C" fn cuStreamCreate(s: *mut *mut c_void, _flags: c_uint) -> CUresult { *s = 1usize as *mut c_void; CUDA_SUCCESS }
#[no_mangle] pub extern "C" fn cuStreamDestroy_v2(_s: *mut c_void) -> CUresult { CUDA_SUCCESS }
#[no_mangle] pub extern "C" fn cuStreamSynchronize(_s: *mut c_void) -> CUresult { cuCtxSynchronize() }

// ---- further entry points that host programs resolve at load time ----
pub const CUDA_ERROR_NOT_SUPPORTED: CUresult = 801;
#[no_mangle] pub unsafe extern "C" fn cuDeviceGetAttribute(v: *mut c_int, attr: c_int, dev: c_int) -> CUresult {
    let d = rt::devices();
    let Some(d) = d.get(dev as usize) else { return CUDA_ERROR_INVALID_VALUE };
    *v = match attr {
        1 => 1024,                 // MAX_THREADS_PER_BLOCK
        2 | 3 => 1024, 4 => 64,    // MAX_BLOCK_DIM_X/Y/Z
        5 | 6 | 7 => 65535,        // MAX_GRID_DIM
        8 => 32768,                // MAX_SHARED_MEMORY_PER_BLOCK
        75 => 5, 76 => 0,          // compute capability reported to callers: 5.0
        _ => { let _ = d; 0 }
    };
    CUDA_SUCCESS
}
#[no_mangle] pub extern "C" fn cuDevicePrimaryCtxSetFlags_v2(_dev: c_int, _flags: c_uint) -> CUresult { CUDA_SUCCESS }
#[no_mangle] pub unsafe extern "C" fn cuMemHostAlloc(p: *mut *mut c_void, bytes: usize, _flags: c_uint) -> CUresult {
    let layout = std::alloc::Layout::from_size_align(bytes.max(1) + 4096, 4096).unwrap();
    let base = std::alloc::alloc_zeroed(layout);
    if base.is_null() { return CUDA_ERROR_OUT_OF_MEMORY; }
    *(base as *mut usize) = bytes.max(1) + 4096; // size kept in the page before the user block
    *p = base.add(4096) as *mut c_void;
    CUDA_SUCCESS
}
#[no_mangle] pub unsafe extern "C" fn cuMemFreeHost(p: *mut c_void) -> CUresult {
    if p.is_null() { return CUDA_ERROR_INVALID_VALUE; }
    let base = (p as *mut u8).sub(4096);
    let size = *(base as *mut usize);
    std::alloc::dealloc(base, std::alloc::Layout::from_size_align(size, 4096).unwrap());
    CUDA_SUCCESS
}
#[no_mangle] pub extern "C" fn cuStreamBeginCapture_v2(_s: *mut c_void, _mode: c_int) -> CUresult { CUDA_ERROR_NOT_SUPPORTED }
#[no_mangle] pub extern "C" fn cuStreamEndCapture(_s: *mut c_void, _g: *mut *mut c_void) -> CUresult { CUDA_ERROR_NOT_SUPPORTED }
#[no_mangle] pub extern "C" fn cuGraphInstantiateWithFlags(_e: *mut *mut c_void, _g: *mut c_void, _f: u64) -> CUresult { CUDA_ERROR_NOT_SUPPORTED }
#[no_mangle] pub extern "C" fn cuGraphLaunch(_e: *mut c_void, _s: *mut c_void) -> CUresult { CUDA_ERROR_NOT_SUPPORTED }
#[no_mangle] pub extern "C" fn cuGraphExecDestroy(_e: *mut c_void) -> CUresult { CUDA_SUCCESS }
#[no_mangle] pub extern "C" fn cuGraphDestroy(_g: *mut c_void) -> CUresult { CUDA_SUCCESS }

/// Router report (where the launches went) as text; telluda extension.
#[no_mangle]
pub unsafe extern "C" fn telludaRouterStats(buf: *mut c_char, len: c_int) -> CUresult {
    with(|rt| {
        let s = rt.stats_text();
        let n = s.len().min((len.max(1) - 1) as usize);
        std::ptr::copy_nonoverlapping(s.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
        CUDA_SUCCESS
    })
}

/// Create the runtime on the default device if there is none yet; false when no Metal device exists.
pub fn ensure_rt() -> bool {
    let mut g = RT.lock().unwrap();
    if g.is_none() { match Runtime::new(0) { Ok(r) => *g = Some(r), Err(_) => return false } }
    true
}
/// Run `f` on the runtime, if there is one.
pub fn with_rt<R>(f: impl FnOnce(&mut Runtime) -> R) -> Option<R> { RT.lock().unwrap().as_mut().map(f) }
