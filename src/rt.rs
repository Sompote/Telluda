//! Metal runtime: linear device memory, module loading, and the job router that places each
//! kernel launch on the GPU, on idle host cores, or on both.
//!
//! Memory. By default the device address space exists twice at the same offsets: a private
//! Metal buffer in GPU memory and a shared Metal buffer that the host can address (the mirror).
//! Each allocation records which copy is current, and data moves only when a launch runs on the
//! device whose copy is stale. With `TELLUDA_HEAP=shared` there is one shared buffer instead:
//! nothing ever moves and a launch can be split across GPU and CPU, but the GPU then works on
//! host memory, which is several times slower on a discrete card.

use crate::cap::Capacity;
use crate::cpu::{self, CpuFn, CpuLib};
use crate::msl::{self, KernelInfo, ARG_BASE};
use crate::ptx::{self, Space};
use metal::*;
use objc::{sel, sel_impl};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::time::Instant;

pub const HEAP_START: u64 = 65536;
const ALIGN: u64 = 256;
/// launches below this many threads are neither timed nor split
const MIN_WORK: u64 = 1 << 16;
/// bytes per second assumed when the router prices moving an allocation between the copies
const COPY_RATE: f64 = 4.0e9;
/// launches over which the cost of moving data to the other device is spread
const HORIZON: f64 = 16.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Loc { Both, Gpu, Host }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Route { Gpu, Cpu, Auto }

struct Alloc { size: u64, loc: Loc }

/// Per-kernel router state: measured speeds and where its launches went.
#[derive(Default, Clone, Debug)]
pub struct KStat {
    /// threads per second on the GPU, and per host core
    pub gpu_rate: f64,
    pub cpu_rate: f64,
    pub measured: u64,
    pub gpu_samples: u64,
    pub cpu_samples: u64,
    pub gpu_launches: u64,
    pub cpu_launches: u64,
    pub split_launches: u64,
    pub gpu_work: u64,
    pub cpu_work: u64,
}

enum Plan { Gpu { measure: bool }, Cpu { threads: usize }, Split { gpu_units: u32, threads: usize } }

pub struct FuncData {
    pub info: KernelInfo,
    pub pso: ComputePipelineState,
    pub cpu: Option<CpuFn>,
}

pub struct ModuleData {
    pub msl: String,
    pub body: String,
    pub infos: Vec<KernelInfo>,
    pub library: Library,
    pub funcs: HashMap<String, Box<FuncData>>,
    pub globals: HashMap<String, (u64, usize)>,
    cpu_lib: Option<CpuLib>,
    cpu_tried: bool,
}

pub struct Runtime {
    pub device: Device,
    queue: CommandQueue,
    /// GPU copy of the device address space
    heap: Buffer,
    /// host-addressable copy (the same buffer as `heap` when `dual` is false)
    host: Buffer,
    host_ptr: *mut u8,
    pub dual: bool,
    pub heap_size: u64,
    free: BTreeMap<u64, u64>,
    allocs: BTreeMap<u64, Alloc>,
    /// module globals: every kernel may touch them
    global_allocs: Vec<u64>,
    last: Option<CommandBuffer>,
    /// open command buffer that launches and copies are appended to, and its open compute pass
    cur: Option<CommandBuffer>,
    enc: Option<ComputeCommandEncoder>,
    pending: usize,
    flush_every: usize,
    /// mirror ranges that a queued upload still has to read
    uploads_pending: Vec<(u64, u64)>,
    pub debug: bool,
    profile: bool,
    track: bool,
    pub route: Route,
    pub cap: Capacity,
    pub stats: HashMap<String, KStat>,
    pub moved_to_gpu: u64,
    pub moved_to_host: u64,
}

unsafe impl Send for Runtime {}
unsafe impl Send for ModuleData {}

pub fn devices() -> Vec<Device> {
    let mut d = Device::all();
    // discrete GPUs first, integrated last
    d.sort_by_key(|x| (x.is_low_power(), x.is_removable()));
    // TELLUDA_DEVICE=<substring of the device name> moves that device to ordinal 0
    if let Ok(p) = std::env::var("TELLUDA_DEVICE") {
        let p = p.to_lowercase();
        d.sort_by_key(|x| !x.name().to_lowercase().contains(&p));
    }
    d
}

/// Speed estimate from timed launches: the best of the first three samples (the first ones
/// include warm-up such as first-touch page faults), then an exponential moving average.
fn learn(old: f64, new: f64, samples: u64) -> f64 { if samples < 3 { old.max(new) } else { 0.7 * old + 0.3 * new } }
/// samples of a device needed before the router compares it
const WARM: u64 = 3;

impl Runtime {
    pub fn new(index: usize) -> Result<Runtime, String> {
        let devs = devices();
        let device = devs.get(index).cloned().ok_or("no Metal device")?;
        let mb: u64 = std::env::var("TELLUDA_HEAP_MB").ok().and_then(|s| s.parse().ok()).unwrap_or(1024);
        let heap_size = (mb << 20).min(device.max_buffer_length());
        let dual = std::env::var("TELLUDA_HEAP").map_or(true, |v| v != "shared");
        let host = device.new_buffer(heap_size, MTLResourceOptions::StorageModeShared);
        let heap = if dual { device.new_buffer(heap_size, MTLResourceOptions::StorageModePrivate) } else { host.clone() };
        let host_ptr = host.contents() as *mut u8;
        let queue = device.new_command_queue();
        let mut free = BTreeMap::new();
        free.insert(HEAP_START, heap_size - HEAP_START);
        // TELLUDA_ROUTE: gpu (every launch on the GPU), cpu (on host cores where possible), auto (router)
        let route = match std::env::var("TELLUDA_ROUTE").unwrap_or_default().as_str() { "cpu" => Route::Cpu, "auto" => Route::Auto, _ => Route::Gpu };
        let mut rt = Runtime {
            device, queue, heap, host, host_ptr, dual, heap_size, free, allocs: BTreeMap::new(), global_allocs: Vec::new(),
            last: None, cur: None, enc: None, pending: 0, uploads_pending: Vec::new(),
            debug: std::env::var("TELLUDA_DEBUG").is_ok(), profile: std::env::var("TELLUDA_PROFILE").is_ok(),
            track: std::env::var("TELLUDA_TRACK").map_or(true, |v| v != "off"),
            flush_every: std::env::var("TELLUDA_FLUSH").ok().and_then(|s| s.parse().ok()).unwrap_or(512), route, cap: Capacity::new(), stats: HashMap::new(), moved_to_gpu: 0, moved_to_host: 0,
        };
        // null page and the spin-lock table must start as zero in both copies
        unsafe { std::ptr::write_bytes(rt.host_ptr, 0, HEAP_START as usize) };
        rt.up(0, HEAP_START);
        Ok(rt)
    }

    /// the open command buffer, with any open compute pass closed when `blit` is set
    fn cmd(&mut self, blit: bool) -> CommandBuffer {
        if blit { if let Some(e) = self.enc.take() { e.end_encoding(); } }
        if self.cur.is_none() { self.cur = Some(self.queue.new_command_buffer().to_owned()); }
        self.pending += 1;
        self.cur.clone().unwrap()
    }

    /// commit the open command buffer (without waiting for it)
    fn flush(&mut self) {
        if let Some(e) = self.enc.take() { e.end_encoding(); }
        if let Some(cb) = self.cur.take() { cb.commit(); self.last = Some(cb); }
        self.pending = 0;
    }

    /// queue a copy of `len` bytes at `off` from the mirror to the GPU copy
    fn up(&mut self, off: u64, len: u64) {
        if !self.dual || len == 0 { return; }
        objc::rc::autoreleasepool(|| {
            let cb = self.cmd(true);
            let b = cb.new_blit_command_encoder();
            b.copy_from_buffer(&self.host, off, &self.heap, off, len);
            b.end_encoding();
        });
        self.uploads_pending.push((off, len));
        self.moved_to_gpu += len;
        if self.pending >= 512 { self.flush(); }
    }

    /// queue a copy of `len` bytes at `off` from the GPU copy to the mirror
    fn down(&mut self, off: u64, len: u64) {
        if !self.dual || len == 0 { return; }
        objc::rc::autoreleasepool(|| {
            let cb = self.cmd(true);
            let b = cb.new_blit_command_encoder();
            b.copy_from_buffer(&self.heap, off, &self.host, off, len);
            b.end_encoding();
        });
        self.moved_to_host += len;
    }

    pub fn free_bytes(&self) -> u64 { self.free.values().sum() }

    pub fn alloc(&mut self, size: u64) -> Option<u64> {
        let size = ((size.max(1) + ALIGN - 1) / ALIGN) * ALIGN;
        let (&off, &len) = self.free.iter().find(|(_, &l)| l >= size)?;
        self.free.remove(&off);
        if len > size { self.free.insert(off + size, len - size); }
        self.allocs.insert(off, Alloc { size, loc: Loc::Both });
        Some(off)
    }

    pub fn dealloc(&mut self, ptr: u64) -> bool {
        let Some(a) = self.allocs.remove(&ptr) else { return false };
        self.global_allocs.retain(|&g| g != ptr);
        let (mut off, mut len) = (ptr, a.size);
        if let Some((&n, &nl)) = self.free.range(off..).next() { if off + len == n { self.free.remove(&n); len += nl; } }
        if let Some((&p, &pl)) = self.free.range(..off).next_back() { if p + pl == off { self.free.remove(&p); off = p; len += pl; } }
        self.free.insert(off, len);
        true
    }

    /// start of the allocation that contains `addr`
    fn find(&self, addr: u64) -> Option<u64> {
        let (&k, a) = self.allocs.range(..=addr).next_back()?;
        if addr < k + a.size { Some(k) } else { None }
    }

    fn check(&self, ptr: u64, len: u64) -> Result<(), String> {
        if ptr.checked_add(len).map(|e| e <= self.heap_size).unwrap_or(false) { Ok(()) } else { Err(format!("device range {:#x}+{} is outside the heap", ptr, len)) }
    }

    pub fn write(&mut self, dst: u64, data: &[u8]) -> Result<(), String> {
        if data.is_empty() { return Ok(()); }
        let len = data.len() as u64;
        self.check(dst, len)?;
        // the mirror must not change under a queued upload or under GPU work on a single buffer
        if !self.dual || self.uploads_pending.iter().any(|&(o, l)| dst < o + l && o < dst + len) { self.sync()?; }
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.host_ptr.add(dst as usize), data.len()) };
        if !self.dual { return Ok(()); }
        match self.find(dst) {
            Some(k) => {
                let a = self.allocs.get_mut(&k).unwrap();
                let whole = dst == k && len >= a.size;
                if a.loc == Loc::Gpu && !whole { self.up(dst, len); } else { a.loc = Loc::Host; }
            }
            None => self.up(dst, len),
        }
        Ok(())
    }

    pub fn read(&mut self, src: u64, out: &mut [u8]) -> Result<(), String> {
        if out.is_empty() { return Ok(()); }
        self.check(src, out.len() as u64)?;
        let on_gpu = self.dual && self.find(src).map_or(true, |k| self.allocs[&k].loc == Loc::Gpu);
        if on_gpu { self.down(src, out.len() as u64); }
        if on_gpu || !self.dual { self.sync()?; }
        unsafe { std::ptr::copy_nonoverlapping(self.host_ptr.add(src as usize), out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    pub fn copy(&mut self, dst: u64, src: u64, len: u64) -> Result<(), String> {
        if len == 0 { return Ok(()); }
        let mut tmp = vec![0u8; len as usize];
        self.read(src, &mut tmp)?;
        self.write(dst, &tmp)
    }

    pub fn sync(&mut self) -> Result<(), String> {
        self.flush();
        self.uploads_pending.clear();
        if let Some(cb) = self.last.take() {
            cb.wait_until_completed();
            if cb.status() == MTLCommandBufferStatus::Error {
                let e: *mut objc::runtime::Object = unsafe { objc::msg_send![&*cb, error] };
                let d: *mut objc::runtime::Object = if e.is_null() { e } else { unsafe { objc::msg_send![e, localizedDescription] } };
                let c: *const std::os::raw::c_char = if d.is_null() { std::ptr::null() } else { unsafe { objc::msg_send![d, UTF8String] } };
                let msg = if c.is_null() { String::new() } else { unsafe { std::ffi::CStr::from_ptr(c) }.to_string_lossy().into_owned() };
                return Err(format!("GPU execution failed: {}", msg));
            }
        }
        Ok(())
    }

    pub fn load_module(&mut self, src: &str) -> Result<Box<ModuleData>, String> {
        let m = ptx::parse(src)?;
        let mut globals = HashMap::new();
        let mut addrs = HashMap::new();
        let fvars = m.funcs.iter().flat_map(|f| f.vars.iter());
        for v in m.vars.iter().chain(fvars).filter(|v| matches!(v.space, Space::Global | Space::Const)) {
            if v.external { return Err(format!("extern global {} is not supported", v.name)); }
            let a = self.alloc(v.size.max(1) as u64).ok_or("out of device memory for module globals")?;
            let mut bytes = v.init.clone().unwrap_or_default();
            bytes.resize(v.size.max(1), 0);
            self.write(a, &bytes)?;
            self.global_allocs.push(a);
            globals.insert(v.name.clone(), (a, v.size));
            addrs.insert(v.name.clone(), a);
        }
        let (body, infos) = msl::translate(&m, &addrs)?;
        let mut msl = format!("{}{}", msl::metal_prelude(), body);
        // TELLUDA_MSL_OVERRIDE=file: compile this Metal source instead (for debugging the translator)
        if let Ok(f) = std::env::var("TELLUDA_MSL_OVERRIDE") { msl = std::fs::read_to_string(&f).map_err(|e| e.to_string())?; }
        if let Ok(dir) = std::env::var("TELLUDA_DUMP") {
            let _ = std::fs::create_dir_all(&dir);
            let name = infos.first().map(|i| i.name.clone()).unwrap_or_else(|| "module".into());
            let _ = std::fs::write(format!("{}/{}.metal", dir, name), &msl);
            let _ = std::fs::write(format!("{}/{}.cpp", dir, name), cpu::source(&body, &infos));
        }
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        // the default language version follows the SDK the host program was built with; pin it
        opts.set_language_version(MTLLanguageVersion::V3_0);
        let library = self.device.new_library_with_source(&msl, &opts).map_err(|e| format!("Metal compile failed: {}", e))?;
        Ok(Box::new(ModuleData { msl, body, infos, library, funcs: HashMap::new(), globals, cpu_lib: None, cpu_tried: false }))
    }

    pub fn get_function<'a>(&mut self, m: &'a mut ModuleData, name: &str) -> Result<&'a FuncData, String> {
        if !m.funcs.contains_key(name) {
            let info = m.infos.iter().find(|i| i.name == name).ok_or(format!("kernel {} not found", name))?.clone();
            let f = m.library.get_function(&info.msl_name, None)?;
            let pso = self.device.new_compute_pipeline_state_with_function(&f)?;
            // host build of the module, once, when the router may use the CPU
            if self.route != Route::Gpu && !m.cpu_tried {
                m.cpu_tried = true;
                match CpuLib::build(&m.body, &m.infos) {
                    Ok(l) => m.cpu_lib = Some(l),
                    Err(e) => eprintln!("telluda: CPU backend unavailable for this module, using the GPU only: {}", e),
                }
            }
            // a kernel with barriers needs its threads to run together, which the CPU backend does not do
            let cpu = if info.has_barrier { None } else { m.cpu_lib.as_ref().and_then(|l| l.func(&info.msl_name)) };
            m.funcs.insert(name.to_string(), Box::new(FuncData { info, pso, cpu }));
        }
        Ok(&**m.funcs.get(name).unwrap())
    }

    /// allocations a launch may touch: every pointer-sized word of its arguments that lands in
    /// an allocation, plus module globals; all allocations for a kernel that fetches pointers
    /// from memory
    fn refs(&self, f: &FuncData, args: &[&[u8]]) -> Vec<u64> {
        if !self.dual { return Vec::new(); }
        if f.info.opaque || !self.track { return self.allocs.keys().copied().collect(); }
        let mut r = self.global_allocs.clone();
        for a in args {
            for w in a.chunks_exact(8) {
                if let Some(k) = self.find(u64::from_le_bytes(w.try_into().unwrap())) { if !r.contains(&k) { r.push(k); } }
            }
        }
        r
    }

    fn stale(&self, refs: &[u64], on: Loc) -> u64 {
        refs.iter().filter_map(|k| self.allocs.get(k)).filter(|a| a.loc == on).map(|a| a.size).sum()
    }

    fn plan(&mut self, f: &FuncData, work: u64, grid: [u32; 3], refs: &[u64]) -> Plan {
        let cpu_ok = f.cpu.is_some();
        match self.route {
            Route::Gpu => return Plan::Gpu { measure: false },
            Route::Cpu => return if cpu_ok { Plan::Cpu { threads: self.cap.available().max(1) } } else { Plan::Gpu { measure: false } },
            Route::Auto => {}
        }
        if !cpu_ok { return Plan::Gpu { measure: false }; }
        // bytes that would have to move first: host-only data for a GPU run, GPU-only for a CPU run
        let (to_gpu, to_host) = (self.stale(refs, Loc::Host), self.stale(refs, Loc::Gpu));
        if work < MIN_WORK {
            // a small launch stays where its data is
            return if to_gpu > 0 && to_host == 0 { Plan::Cpu { threads: 1 } } else { Plan::Gpu { measure: false } };
        }
        let cores = self.cap.available();
        if cores == 0 { return Plan::Gpu { measure: true }; }
        let st = self.stats.entry(f.info.name.clone()).or_default().clone();
        if st.gpu_samples < WARM { return Plan::Gpu { measure: true }; }
        if st.cpu_samples < WARM { return Plan::Cpu { threads: cores }; }
        let cpu_total = st.cpu_rate * cores as f64;
        if !self.dual && !f.info.has_atomics {
            // one shared buffer: give each device the share of blocks that matches its speed
            let d = (0..3).rev().find(|&d| grid[d] > 1).unwrap_or(0);
            let gpu_units = (grid[d] as f64 * st.gpu_rate / (st.gpu_rate + cpu_total)).round() as u32;
            if grid[d] >= 16 && gpu_units * 50 >= grid[d] && (grid[d] - gpu_units) * 50 >= grid[d] {
                return Plan::Split { gpu_units, threads: cores };
            }
        }
        // A move is paid once but the kernel is expected to run again, so its cost is spread over
        // HORIZON launches. Charging it in full to one launch would pin the kernel to whichever
        // device ran it last.
        let tg = to_gpu as f64 / COPY_RATE / HORIZON + work as f64 / st.gpu_rate;
        let tc = to_host as f64 / COPY_RATE / HORIZON + work as f64 / cpu_total;
        let mut cpu = tc < 0.9 * tg;
        // now and then try the other device, so that a change in free capacity is noticed
        if st.measured % 64 == 63 && tc < 8.0 * tg && tg < 8.0 * tc { cpu = !cpu; }
        if cpu { Plan::Cpu { threads: cores } } else { Plan::Gpu { measure: true } }
    }

    fn encode(&mut self, f: &FuncData, blob: &[u8], grid: [u32; 3], block: [u32; 3]) {
        objc::rc::autoreleasepool(|| {
            let cb = self.cmd(false);
            if self.enc.is_none() { self.enc = Some(cb.new_compute_command_encoder().to_owned()); }
            let enc = self.enc.clone().unwrap();
            enc.set_compute_pipeline_state(&f.pso);
            enc.set_buffer(0, Some(&self.heap), 0);
            enc.set_bytes(1, blob.len() as u64, blob.as_ptr() as *const c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: grid[0] as u64, height: grid[1] as u64, depth: grid[2] as u64 },
                MTLSize { width: block[0] as u64, height: block[1] as u64, depth: block[2] as u64 },
            );
            if self.pending >= self.flush_every { self.flush(); }
        });
    }

    /// `args`: one byte slice per kernel parameter.
    pub fn launch(&mut self, f: &FuncData, grid: [u32; 3], block: [u32; 3], args: &[&[u8]]) -> Result<(), String> {
        if args.len() != f.info.params.len() { return Err(format!("{} expects {} arguments, got {}", f.info.name, f.info.params.len(), args.len())); }
        let nthreads = block[0] as u64 * block[1] as u64 * block[2] as u64;
        if nthreads == 0 || grid.iter().any(|&g| g == 0) { return Err("zero-sized grid or block".into()); }
        if nthreads > f.pso.max_total_threads_per_threadgroup() {
            return Err(format!("block of {} threads exceeds the Metal limit of {} for this kernel", nthreads, f.pso.max_total_threads_per_threadgroup()));
        }
        // launch block: 8-byte aligned so that the host build can read it with word loads
        let n = ARG_BASE + f.info.args_size.max(8);
        let mut store = vec![0u64; (n + 7) / 8];
        let blob = unsafe { std::slice::from_raw_parts_mut(store.as_mut_ptr() as *mut u8, n) };
        for k in 0..3 {
            blob[k * 4..k * 4 + 4].copy_from_slice(&block[k].to_le_bytes());
            blob[12 + k * 4..16 + k * 4].copy_from_slice(&grid[k].to_le_bytes());
        }
        for (a, &(off, size)) in args.iter().zip(&f.info.params) {
            if a.len() < size { return Err(format!("argument of {} bytes is smaller than the parameter ({} bytes)", a.len(), size)); }
            blob[ARG_BASE + off..ARG_BASE + off + size].copy_from_slice(&a[..size]);
        }
        let blocks = grid[0] as u64 * grid[1] as u64 * grid[2] as u64;
        let work = blocks * nthreads;
        let refs = self.refs(f, args);
        let plan = self.plan(f, work, grid, &refs);
        let name = f.info.name.clone();
        match plan {
            Plan::Gpu { measure } => {
                for k in &refs {
                    let (stale, size) = self.allocs.get(k).map_or((false, 0), |a| (a.loc == Loc::Host, a.size));
                    if stale { self.up(*k, size); }
                }
                let measure = measure || self.profile;
                if measure { self.sync()?; }
                let t = Instant::now();
                self.encode(f, blob, grid, block);
                for k in &refs { if let Some(a) = self.allocs.get_mut(k) { a.loc = Loc::Gpu; } }
                let st = self.stats.entry(name).or_default();
                st.gpu_launches += 1;
                st.gpu_work += work;
                if measure {
                    self.sync()?;
                    let dt = t.elapsed().as_secs_f64().max(1e-9);
                    let st = self.stats.get_mut(&f.info.name).unwrap();
                    if work >= MIN_WORK { st.gpu_rate = learn(st.gpu_rate, work as f64 / dt, st.gpu_samples); st.gpu_samples += 1; st.measured += 1; }
                    if self.profile { eprintln!("telluda profile: {} on GPU {:.3} ms", f.info.name, dt * 1e3); }
                }
            }
            Plan::Cpu { threads } => {
                for k in &refs {
                    let (stale, size) = self.allocs.get(k).map_or((false, 0), |a| (a.loc == Loc::Gpu, a.size));
                    if stale { self.down(*k, size); }
                }
                // downloads, and any GPU work on a single shared buffer, must finish first
                self.sync()?;
                let t = Instant::now();
                cpu::run(f.cpu.unwrap(), self.host_ptr, blob, 0, blocks, threads);
                let dt = t.elapsed().as_secs_f64().max(1e-9);
                for k in &refs { if let Some(a) = self.allocs.get_mut(k) { a.loc = Loc::Host; } }
                let st = self.stats.entry(name).or_default();
                st.cpu_launches += 1;
                st.cpu_work += work;
                if work >= MIN_WORK { st.cpu_rate = learn(st.cpu_rate, work as f64 / dt / threads as f64, st.cpu_samples); st.cpu_samples += 1; st.measured += 1; }
                if self.profile { eprintln!("telluda profile: {} on {} CPU threads {:.3} ms", f.info.name, threads, dt * 1e3); }
            }
            Plan::Split { gpu_units, threads } => {
                // one shared buffer: the GPU takes the first slab of the grid, the host cores the rest
                self.sync()?;
                let d = (0..3).rev().find(|&d| grid[d] > 1).unwrap_or(0);
                let stride: u64 = grid[..d].iter().map(|&g| g as u64).product();
                let mut ggrid = grid;
                ggrid[d] = gpu_units;
                let gpu_blocks = gpu_units as u64 * stride;
                let t = Instant::now();
                self.encode(f, blob, ggrid, block);
                self.flush();
                let cb = self.last.clone();
                cpu::run(f.cpu.unwrap(), self.host_ptr, blob, gpu_blocks, blocks, threads);
                let tc = t.elapsed().as_secs_f64().max(1e-9);
                self.sync()?;
                let wall = t.elapsed().as_secs_f64().max(1e-9);
                // GPU execution time as Metal reports it; the wall time if that is not available
                let tg = cb.map(|c| { let (a, b): (f64, f64) = unsafe { (objc::msg_send![&*c, GPUStartTime], objc::msg_send![&*c, GPUEndTime]) }; b - a }).filter(|x| *x > 0.0).unwrap_or(wall);
                let st = self.stats.entry(name).or_default();
                st.split_launches += 1;
                st.gpu_work += gpu_blocks * nthreads;
                st.cpu_work += (blocks - gpu_blocks) * nthreads;
                st.gpu_rate = learn(st.gpu_rate, (gpu_blocks * nthreads) as f64 / tg, st.gpu_samples);
                st.cpu_rate = learn(st.cpu_rate, ((blocks - gpu_blocks) * nthreads) as f64 / tc / threads as f64, st.cpu_samples);
                st.gpu_samples += 1;
                st.cpu_samples += 1;
                st.measured += 1;
                if self.profile { eprintln!("telluda profile: {} split, GPU {} of {} units {:.3} ms, {} CPU threads {:.3} ms", f.info.name, gpu_units, grid[d], tg * 1e3, threads, tc * 1e3); }
            }
        }
        Ok(())
    }

    /// Where the launches went, as text.
    pub fn stats_text(&mut self) -> String {
        let mut s = format!(
            "telluda router: route {:?}, heap {}, {} of {} host cores idle now, moved {:.1} MB to the GPU copy and {:.1} MB to the host copy\n",
            self.route, if self.dual { "private + host mirror" } else { "one shared buffer" }, self.cap.available(), self.cap.cores(),
            self.moved_to_gpu as f64 / 1048576.0, self.moved_to_host as f64 / 1048576.0
        );
        let mut names: Vec<&String> = self.stats.keys().collect();
        names.sort();
        for n in names {
            let k = &self.stats[n];
            let tot = (k.gpu_work + k.cpu_work).max(1) as f64;
            s.push_str(&format!(
                "  {:12} launches: GPU {}, CPU {}, split {}; work on GPU {:.1} %, on CPU {:.1} %; measured GPU {:.1} M threads/s, CPU {:.2} M threads/s per core\n",
                n, k.gpu_launches, k.cpu_launches, k.split_launches, 100.0 * k.gpu_work as f64 / tot, 100.0 * k.cpu_work as f64 / tot, k.gpu_rate / 1e6, k.cpu_rate / 1e6
            ));
        }
        s
    }
}
