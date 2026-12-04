//! Capacity monitor: how many host cores are idle right now.
//!
//! The count is `cores x idle fraction + cores this process is itself using`, measured from the
//! kernel's CPU tick counters between two samples, minus a reserve. The process's own use is
//! added back so that the router's CPU jobs do not make the machine look busy to itself.
use std::time::Instant;

extern "C" {
    fn mach_host_self() -> u32;
    fn host_statistics(host: u32, flavor: i32, info: *mut u32, count: *mut u32) -> i32;
    fn getrusage(who: i32, ru: *mut u64) -> i32;
    fn getloadavg(avg: *mut f64, n: i32) -> i32;
}

pub struct Capacity {
    ncpu: usize,
    reserve: f64,
    limit: usize,
    last: Option<(Instant, [u32; 4], f64)>,
    cached: usize,
    pub idle_fraction: f64,
}

fn ticks() -> Option<[u32; 4]> {
    let mut t = [0u32; 4];
    let mut n = 4u32;
    if unsafe { host_statistics(mach_host_self(), 3, t.as_mut_ptr(), &mut n) } == 0 { Some(t) } else { None }
}

fn own_cpu_seconds() -> f64 {
    let mut ru = [0u64; 18];
    unsafe { getrusage(0, ru.as_mut_ptr()) };
    ru[0] as f64 + (ru[1] & 0xffff_ffff) as f64 * 1e-6 + ru[2] as f64 + (ru[3] & 0xffff_ffff) as f64 * 1e-6
}

impl Capacity {
    pub fn new() -> Capacity {
        let ncpu = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok());
        let mut c = Capacity {
            ncpu,
            reserve: env("TELLUDA_CPU_RESERVE").unwrap_or(1.0),
            limit: env("TELLUDA_CPU_THREADS").map(|v| v as usize).unwrap_or(ncpu),
            last: None,
            cached: 0,
            idle_fraction: 1.0,
        };
        // first estimate from the one-minute load average
        let mut l = [0f64; 3];
        let load = if unsafe { getloadavg(l.as_mut_ptr(), 3) } > 0 { l[0] } else { 0.0 };
        c.idle_fraction = (1.0 - load / ncpu as f64).clamp(0.0, 1.0);
        c.cached = c.count(ncpu as f64 - load);
        if let Some(t) = ticks() { c.last = Some((Instant::now(), t, own_cpu_seconds())); }
        c
    }

    fn count(&self, avail: f64) -> usize { ((avail - self.reserve).floor().max(0.0) as usize).min(self.limit).min(self.ncpu) }

    pub fn cores(&self) -> usize { self.ncpu }

    /// idle host cores available to this process now (resampled at most every 200 ms)
    pub fn available(&mut self) -> usize {
        let now = Instant::now();
        if let (Some((t0, k0, own0)), Some(k1)) = (self.last, ticks()) {
            let dt = now.duration_since(t0).as_secs_f64();
            if dt < 0.2 { return self.cached; }
            let d: Vec<f64> = (0..4).map(|i| k1[i].wrapping_sub(k0[i]) as f64).collect();
            let total: f64 = d.iter().sum();
            let own1 = own_cpu_seconds();
            if total > 0.0 {
                self.idle_fraction = d[2] / total;
                let own = ((own1 - own0) / dt).clamp(0.0, self.ncpu as f64);
                self.cached = self.count((self.ncpu as f64 * self.idle_fraction + own).min(self.ncpu as f64));
            }
            self.last = Some((now, k1, own1));
        }
        self.cached
    }
}
