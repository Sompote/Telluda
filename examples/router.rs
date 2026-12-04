//! Router workload: repeated large launches of three kernels; prints time per launch and the router report.
//! TELLUDA_ROUTE=gpu|cpu|auto, TELLUDA_HEAP=shared for one shared buffer.
use std::time::Instant;
fn main() {
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/kernels/basic.ptx")).unwrap();
    let reps: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(40);
    let mut rt = telluda::rt::Runtime::new(0).unwrap();
    let mut m = rt.load_module(&src).unwrap();
    let n: i32 = 4_000_000;
    let nu = n as usize;
    let xf: Vec<u8> = (0..nu).flat_map(|i| ((i as f32 * 1e-3).sin()).to_le_bytes()).collect();
    let xd: Vec<u8> = (0..nu).flat_map(|i| ((i as f64 * 1e-3).sin()).to_le_bytes()).collect();
    let al = |rt: &mut telluda::rt::Runtime, b: &[u8]| { let p = rt.alloc(b.len() as u64).unwrap(); rt.write(p, b).unwrap(); p };
    let (fx, fy, dx, dy, dr) = (al(&mut rt, &xf), al(&mut rt, &xf), al(&mut rt, &xd), al(&mut rt, &xd), al(&mut rt, &xd));
    rt.sync().unwrap();
    let grid = [(n as u32 + 255) / 256, 1, 1];
    let (af, ad) = (1.0f32, 1.0f64);
    let cases: Vec<(&str, Vec<Vec<u8>>)> = vec![
        ("saxpy", vec![n.to_le_bytes().to_vec(), af.to_le_bytes().to_vec(), fx.to_le_bytes().to_vec(), fy.to_le_bytes().to_vec()]),
        ("daxpy", vec![n.to_le_bytes().to_vec(), ad.to_le_bytes().to_vec(), dx.to_le_bytes().to_vec(), dy.to_le_bytes().to_vec()]),
        ("dnorm", vec![n.to_le_bytes().to_vec(), dx.to_le_bytes().to_vec(), dy.to_le_bytes().to_vec(), dr.to_le_bytes().to_vec()]),
    ];
    let mut check = 0u64;
    for (name, a) in &cases {
        let f = rt.get_function(&mut m, name).unwrap() as *const telluda::rt::FuncData;
        let f = unsafe { &*f };
        let args: Vec<&[u8]> = a.iter().map(|v| &v[..]).collect();
        for _ in 0..4 { rt.launch(f, grid, [256, 1, 1], &args).unwrap(); }
        rt.sync().unwrap();
        let t = Instant::now();
        for _ in 0..reps { rt.launch(f, grid, [256, 1, 1], &args).unwrap(); }
        rt.sync().unwrap();
        println!("{name}: {:.2} ms per launch ({reps} launches of {n} elements)", t.elapsed().as_secs_f64() * 1e3 / reps as f64);
    }
    // a checksum of the results, to compare routes
    for (p, len) in [(fy, 4 * nu), (dy, 8 * nu), (dr, 8 * nu)] {
        let mut b = vec![0u8; len];
        rt.read(p, &mut b).unwrap();
        for c in b.chunks(8) { let mut w = [0u8; 8]; w[..c.len()].copy_from_slice(c); check = check.rotate_left(5) ^ u64::from_le_bytes(w); }
    }
    println!("result checksum {:016x}", check);
    print!("{}", rt.stats_text());
}
