//! Times Granum's k_force on zeroed inputs (n = 0: every thread returns at once), to separate
//! fixed launch cost from the cost of the work.
use std::time::Instant;
fn main() {
    let src = std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();
    let name = std::env::args().nth(2).unwrap_or("k_force".into());
    let mut rt = telluda::rt::Runtime::new(0).unwrap();
    let mut m = rt.load_module(&src).unwrap();
    let f = rt.get_function(&mut m, &name).unwrap() as *const telluda::rt::FuncData;
    let f = unsafe { &*f };
    let np = f.info.params.len();
    let ptrs: Vec<u64> = (0..np).map(|_| { let p = rt.alloc(1 << 20).unwrap(); rt.write(p, &vec![0u8; 1 << 20]).unwrap(); p }).collect();
    let bytes: Vec<[u8; 8]> = ptrs.iter().map(|p| p.to_le_bytes()).collect();
    let args: Vec<&[u8]> = bytes.iter().map(|b| &b[..]).collect();
    rt.sync().unwrap();
    for round in 0..3 {
        let t = Instant::now();
        for _ in 0..20 { rt.launch(f, [1, 1, 1], [128, 1, 1], &args).unwrap(); rt.sync().unwrap(); }
        println!("{} round {}: {:.3} ms per launch (n = 0)", name, round, t.elapsed().as_secs_f64() * 1e3 / 20.0);
    }
}
