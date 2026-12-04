//! CPU backend: the translated kernels compiled as C++ for the host and run on worker threads.
use crate::msl::{KernelInfo, HELPERS, SOFTFLOAT};
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

const PRELUDE: &str = include_str!("../shaders/cpu_prelude.h");
/// kernel wrapper: (heap base, launch block, first block, one past the last block)
pub type CpuFn = unsafe extern "C" fn(*mut u8, *const u8, u64, u64);

extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

pub struct CpuLib { handle: *mut c_void }
unsafe impl Send for CpuLib {}

fn cache_dir() -> PathBuf {
    let base = std::env::var("TELLUDA_CACHE").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())).join("Library/Caches/telluda")
    });
    let _ = std::fs::create_dir_all(&base);
    base
}

/// C++ source of a module: prelude, kernels and one wrapper per kernel that loops over blocks.
pub fn source(body: &str, infos: &[KernelInfo]) -> String {
    let mut s = PRELUDE.replace("// SOFTFLOAT_HERE", SOFTFLOAT);
    s.push_str(HELPERS);
    s.push_str(body);
    for k in infos {
        s.push_str(&format!(
            "extern \"C\" void cm_cpu_{0}(uchar* H, const uchar* P, ulong b0, ulong b1) {{\n  const uint* h = (const uint*)P; uint nx = h[0], ny = h[1], nz = h[2], gx = h[3], gy = h[4];\n  for (ulong b = b0; b < b1; ++b) {{ uint3 c((uint)(b % gx), (uint)((b / gx) % gy), (uint)(b / ((ulong)gx * gy)));\n    for (uint z = 0; z < nz; ++z) for (uint y = 0; y < ny; ++y) for (uint x = 0; x < nx; ++x) {0}(H, P, uint3(x, y, z), c); }}\n}}\n",
            k.msl_name
        ));
    }
    s
}

impl CpuLib {
    /// Compile (or reuse the cached build of) the module for the host.
    pub fn build(body: &str, infos: &[KernelInfo]) -> Result<CpuLib, String> {
        let src = source(body, infos);
        let mut h: u64 = 0xcbf29ce484222325;
        for b in src.bytes() { h = (h ^ b as u64).wrapping_mul(0x100000001b3); }
        let dir = cache_dir();
        let lib = dir.join(format!("{:016x}.dylib", h));
        if !lib.exists() {
            let cpp = dir.join(format!("{:016x}.cpp", h));
            std::fs::write(&cpp, &src).map_err(|e| e.to_string())?;
            let tmp = dir.join(format!("{:016x}.{}.tmp", h, std::process::id()));
            let cxx = std::env::var("TELLUDA_HOST_CXX").unwrap_or_else(|_| "/usr/bin/clang++".into());
            let out = Command::new(&cxx)
                .args(["-x", "c++", "-std=c++17", "-O2", "-march=native", "-ffp-contract=off", "-fno-strict-aliasing", "-w", "-shared", "-fPIC"])
                .arg(&cpp).arg("-o").arg(&tmp)
                .output().map_err(|e| format!("cannot run {}: {}", cxx, e))?;
            if !out.status.success() {
                return Err(format!("host compile failed: {}", String::from_utf8_lossy(&out.stderr).lines().take(12).collect::<Vec<_>>().join("\n")));
            }
            std::fs::rename(&tmp, &lib).map_err(|e| e.to_string())?;
        }
        let c = CString::new(lib.to_string_lossy().as_bytes()).unwrap();
        let handle = unsafe { dlopen(c.as_ptr(), 2) };
        if handle.is_null() { return Err(format!("cannot load {}", lib.display())); }
        Ok(CpuLib { handle })
    }

    pub fn func(&self, msl_name: &str) -> Option<CpuFn> {
        let c = CString::new(format!("cm_cpu_{}", msl_name)).unwrap();
        let p = unsafe { dlsym(self.handle, c.as_ptr()) };
        if p.is_null() { None } else { Some(unsafe { std::mem::transmute::<*mut c_void, CpuFn>(p) }) }
    }
}

struct Ptr(*mut u8, *const u8);
unsafe impl Sync for Ptr {}

/// Run blocks [b0, b1) of a kernel on `threads` host threads (the caller is one of them).
pub fn run(f: CpuFn, heap: *mut u8, blob: &[u8], b0: u64, b1: u64, threads: usize) {
    if b1 <= b0 { return; }
    let threads = threads.max(1).min((b1 - b0) as usize);
    let p = Ptr(heap, blob.as_ptr());
    if threads == 1 { unsafe { f(p.0, p.1, b0, b1) }; return; }
    let chunk = ((b1 - b0) / (threads as u64 * 8)).max(1);
    let next = AtomicU64::new(b0);
    let work = |p: &Ptr| loop {
        let s = next.fetch_add(chunk, Ordering::Relaxed);
        if s >= b1 { break; }
        unsafe { f(p.0, p.1, s, (s + chunk).min(b1)) };
    };
    std::thread::scope(|sc| {
        for _ in 1..threads { sc.spawn(|| work(&p)); }
        work(&p);
    });
}
