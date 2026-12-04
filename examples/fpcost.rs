//! Kernel time of single precision (native) against double precision (softfloat) on the same kernels.
use std::time::Instant;
fn main() {
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/kernels/basic.ptx")).unwrap();
    let mut rt = telluda::rt::Runtime::new(0).unwrap();
    let mut m = rt.load_module(&src).unwrap();
    let n: i32 = 4_000_000;
    let nu = n as usize;
    let xf: Vec<u8> = (0..nu).flat_map(|i| ((i as f32 * 1e-3).sin()).to_le_bytes()).collect();
    let xd: Vec<u8> = (0..nu).flat_map(|i| ((i as f64 * 1e-3).sin()).to_le_bytes()).collect();
    let (fx, fy, dx, dy, dr) = (rt.alloc(4 * nu as u64).unwrap(), rt.alloc(4 * nu as u64).unwrap(), rt.alloc(8 * nu as u64).unwrap(), rt.alloc(8 * nu as u64).unwrap(), rt.alloc(8 * nu as u64).unwrap());
    rt.write(fx, &xf).unwrap(); rt.write(fy, &xf).unwrap(); rt.write(dx, &xd).unwrap(); rt.write(dy, &xd).unwrap(); rt.write(dr, &xd).unwrap();
    rt.sync().unwrap();
    let grid = [(n as u32 + 255) / 256, 1, 1];
    let (af, ad) = (1.0001f32, 1.0001f64);
    let cases: Vec<(&str, Vec<Vec<u8>>)> = vec![
        ("saxpy", vec![n.to_le_bytes().to_vec(), af.to_le_bytes().to_vec(), fx.to_le_bytes().to_vec(), fy.to_le_bytes().to_vec()]),
        ("daxpy", vec![n.to_le_bytes().to_vec(), ad.to_le_bytes().to_vec(), dx.to_le_bytes().to_vec(), dy.to_le_bytes().to_vec()]),
        ("dnorm", vec![n.to_le_bytes().to_vec(), dx.to_le_bytes().to_vec(), dy.to_le_bytes().to_vec(), dr.to_le_bytes().to_vec()]),
    ];
    for (name, a) in &cases {
        let f = rt.get_function(&mut m, name).unwrap() as *const telluda::rt::FuncData;
        let f = unsafe { &*f };
        let args: Vec<&[u8]> = a.iter().map(|v| &v[..]).collect();
        rt.launch(f, grid, [256, 1, 1], &args).unwrap(); rt.sync().unwrap();
        let mut ts = Vec::new();
        for _ in 0..10 { let t = Instant::now(); rt.launch(f, grid, [256, 1, 1], &args).unwrap(); rt.sync().unwrap(); ts.push(t.elapsed().as_secs_f64() * 1e3); }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("{name}: median {:.2} ms, min {:.2}, max {:.2} over 10 launches, n = {n} ({:.1} ns per element)", ts[5], ts[0], ts[9], ts[5] * 1e6 / n as f64);
    }
}
