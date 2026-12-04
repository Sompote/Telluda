//! End-to-end GPU tests through the CUDA driver C API.
use telluda::capi::*;
use std::ffi::{c_void, CString};

unsafe fn upload<T: Copy>(v: &[T]) -> u64 {
    let mut p = 0u64;
    let n = std::mem::size_of_val(v);
    assert_eq!(cuMemAlloc_v2(&mut p, n.max(8)), 0);
    assert_eq!(cuMemcpyHtoD_v2(p, v.as_ptr() as *const c_void, n), 0);
    p
}
unsafe fn download<T: Copy + Default>(p: u64, n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    assert_eq!(cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, p, n * std::mem::size_of::<T>()), 0);
    v
}
unsafe fn func(m: *mut c_void, name: &str) -> *mut c_void {
    let mut f = std::ptr::null_mut();
    let c = CString::new(name).unwrap();
    assert_eq!(cuModuleGetFunction(&mut f, m, c.as_ptr()), 0, "get {}", name);
    f
}
macro_rules! launch {
    ($f:expr, $grid:expr, $block:expr, $($a:expr),*) => {{
        let mut ps: Vec<*mut c_void> = vec![$(&$a as *const _ as *mut c_void),*];
        assert_eq!(cuLaunchKernel($f, $grid, 1, 1, $block, 1, 1, 0, std::ptr::null_mut(), ps.as_mut_ptr(), std::ptr::null_mut()), 0);
    }};
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn f(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
}

#[test]
fn driver_api_end_to_end() {
    unsafe {
        assert_eq!(cuInit(0), 0);
        let mut dev = 0;
        assert_eq!(cuDeviceGet(&mut dev, 0), 0);
        let mut name = [0i8; 128];
        cuDeviceGetName(name.as_mut_ptr(), 128, dev);
        println!("device: {}", std::ffi::CStr::from_ptr(name.as_ptr()).to_str().unwrap());
        let mut ctx = std::ptr::null_mut();
        assert_eq!(cuCtxCreate_v2(&mut ctx, 0, dev), 0);
        let file = std::env::var("TELLUDA_PTX").unwrap_or_else(|_| "hand.ptx".into());
        let full = file == "hand.ptx";
        println!("PTX: {}", file);
        let src = CString::new(std::fs::read_to_string(format!("{}/kernels/{}", env!("CARGO_MANIFEST_DIR"), file)).unwrap()).unwrap();
        let mut m = std::ptr::null_mut();
        assert_eq!(cuModuleLoadData(&mut m, src.as_ptr() as *const c_void), 0, "module load");
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let n: i32 = 100_000;
        let nu = n as usize;
        let block = 256u32;
        let grid = (n as u32 + block - 1) / block;

        // saxpy (f32, fused multiply-add)
        let x: Vec<f32> = (0..nu).map(|_| (rng.f() * 200.0 - 100.0) as f32).collect();
        let y: Vec<f32> = (0..nu).map(|_| (rng.f() * 200.0 - 100.0) as f32).collect();
        let (dx, dy) = (upload(&x), upload(&y));
        let a = 2.5f32;
        launch!(func(m, "saxpy"), grid, block, n, a, dx, dy);
        let got: Vec<f32> = download(dy, nu);
        let bad = (0..nu).filter(|&i| got[i].to_bits() != a.mul_add(x[i], y[i]).to_bits()).count();
        println!("saxpy      bit-exact mismatches {} / {}", bad, nu);
        assert_eq!(bad, 0);

        // daxpy (f64 through softfloat, fused multiply-add)
        let xd: Vec<f64> = (0..nu).map(|_| (rng.f() - 0.5) * 1e6).collect();
        let yd: Vec<f64> = (0..nu).map(|_| (rng.f() - 0.5) * 1e-3).collect();
        let (dxd, dyd) = (upload(&xd), upload(&yd));
        let ad = std::f64::consts::PI;
        launch!(func(m, "daxpy"), grid, block, n, ad, dxd, dyd);
        let got: Vec<f64> = download(dyd, nu);
        let bad = (0..nu).filter(|&i| got[i].to_bits() != ad.mul_add(xd[i], yd[i]).to_bits()).count();
        println!("daxpy      bit-exact mismatches {} / {}", bad, nu);
        assert_eq!(bad, 0);

        // dnorm (f64 mul, fma, sqrt, sub, abs, add, div)
        let out = upload(&vec![0f64; nu]);
        launch!(func(m, "dnorm"), grid, block, n, dxd, dyd, out);
        let got: Vec<f64> = download(out, nu);
        let got_x: Vec<f64> = download(dxd, nu);
        let bad = (0..nu).filter(|&i| {
            let (p, q) = (got_x[i], got_y_ref(&got_y(&got, i), i, &xd, &yd, ad));
            let want = p.mul_add(p, q * q).sqrt() / (1.0 + (p - q).abs());
            got[i].to_bits() != want.to_bits()
        }).count();
        println!("dnorm      bit-exact mismatches {} / {}", bad, nu);
        assert_eq!(bad, 0);

        // block_sum (shared memory, barriers, loop)
        let sums = upload(&vec![0f32; grid as usize]);
        launch!(func(m, "block_sum"), grid, block, n, dx, sums);
        let got: Vec<f32> = download(sums, grid as usize);
        let mut bad = 0;
        for b in 0..grid as usize {
            let mut s: Vec<f32> = (0..block as usize).map(|t| x.get(b * block as usize + t).copied().unwrap_or(0.0)).collect();
            let mut w = block as usize / 2;
            while w > 0 { for t in 0..w { s[t] = s[t + w] + s[t]; } w /= 2; }
            if s[0].to_bits() != got[b].to_bits() { bad += 1; }
        }
        println!("block_sum  bit-exact mismatches {} / {}", bad, grid);
        assert_eq!(bad, 0);

        // histogram (32-bit atomics)
        let v: Vec<u32> = (0..nu).map(|_| rng.next() as u32).collect();
        let nb = 37u32;
        let (dv, bins) = (upload(&v), upload(&vec![0u32; nb as usize]));
        launch!(func(m, "histogram"), grid, block, n, dv, bins, nb);
        let got: Vec<u32> = download(bins, nb as usize);
        let mut want = vec![0u32; nb as usize];
        for &e in &v { want[(e % nb) as usize] += 1; }
        println!("histogram  equal {}", got == want);
        assert_eq!(got, want);

        if full {
        // accum (64-bit atomics through the lock table, f32 atomics through CAS)
        let small: Vec<u32> = (0..nu).map(|_| (rng.next() % 100) as u32).collect();
        let (ds, acc, facc) = (upload(&small), upload(&[0u64; 2]), upload(&[0f32; 2]));
        launch!(func(m, "accum"), grid, block, n, ds, acc, facc);
        let got: Vec<u64> = download(acc, 2);
        let gotf: Vec<f32> = download(facc, 1);
        let total: u64 = small.iter().map(|&e| e as u64).sum();
        println!("accum      f64 {} u64 {} f32 {} want {}", f64::from_bits(got[0]), got[1], gotf[0], total);
        assert_eq!(f64::from_bits(got[0]), total as f64);
        assert_eq!(got[1], total);
        assert_eq!(gotf[0], total as f32);

        }
        // collatz (data-dependent loop, 64-bit integers)
        let cv: Vec<u64> = (0..nu).map(|i| i as u64 + 1).collect();
        let (dc, steps) = (upload(&cv), upload(&vec![0u32; nu]));
        launch!(func(m, "collatz"), grid, block, n, dc, steps);
        let got: Vec<u32> = download(steps, nu);
        let bad = (0..nu).filter(|&i| { let (mut x, mut c) = (cv[i], 0u32); while x != 1 { x = if x & 1 == 1 { 3 * x + 1 } else { x >> 1 }; c += 1; } c != got[i] }).count();
        println!("collatz    mismatches {} / {}", bad, nu);
        assert_eq!(bad, 0);

        if full {
        // mix (f32<->f64<->int conversions)
        let (o64, o32, of) = (upload(&vec![0f64; nu]), upload(&vec![0i32; nu]), upload(&vec![0f32; nu]));
        launch!(func(m, "mix"), grid, block, n, dx, o64, o32, of);
        let (g64, g32, gf): (Vec<f64>, Vec<i32>, Vec<f32>) = (download(o64, nu), download(o32, nu), download(of, nu));
        let bad = (0..nu).filter(|&i| { let d = x[i] as f64 * 0.1 + i as f64; g64[i].to_bits() != d.to_bits() || g32[i] != d as i32 || gf[i].to_bits() != (d as f32).to_bits() }).count();
        println!("mix        bit-exact mismatches {} / {}", bad, nu);
        assert_eq!(bad, 0);

        // localtest (stack array, generic addressing, module global)
        let lo = upload(&vec![0u64; nu]);
        launch!(func(m, "localtest"), grid, block, n, lo);
        let got: Vec<u64> = download(lo, nu);
        let lut = [7u64, 11, 13, 17];
        let bad = (0..nu).filter(|&i| { let mut acc = 0u64; for k in 0..4usize { acc += (i as u64 + ((i + k) & 3) as u64) * lut[k]; } acc != got[i] }).count();
        println!("localtest  mismatches {} / {}", bad, nu);
        assert_eq!(bad, 0);

        }
        assert_eq!(cuCtxSynchronize(), 0);
        assert_eq!(cuModuleUnload(m), 0);
        assert_eq!(cuCtxDestroy_v2(ctx), 0);
    }
}
// dnorm reads x (unchanged) and y after daxpy has overwritten it: y' = fma(a, x, y)
fn got_y(_g: &[f64], _i: usize) -> () {}
fn got_y_ref(_u: &(), i: usize, xd: &[f64], yd: &[f64], ad: f64) -> f64 { ad.mul_add(xd[i], yd[i]) }
