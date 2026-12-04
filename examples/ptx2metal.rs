//! Translate a PTX file to Metal source and compile every kernel: `cargo run --release --example ptx2metal file.ptx [out.metal]`
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let src = std::fs::read_to_string(&a[1]).expect("read ptx");
    let mut rt = telluda::rt::Runtime::new(0).expect("runtime");
    println!("device: {}", rt.device.name());
    let t = std::time::Instant::now();
    match rt.load_module(&src) {
        Ok(mut m) => {
            println!("translated and compiled {} kernels in {:.2} s ({} lines of Metal)", m.infos.len(), t.elapsed().as_secs_f64(), m.msl.lines().count());
            if let Some(o) = a.get(2) { std::fs::write(o, &m.msl).unwrap(); }
            for i in m.infos.clone() {
                let t = std::time::Instant::now();
                match rt.get_function(&mut m, &i.name) {
                    Ok(f) => println!("  {:10} pipeline ok in {:.2} s, {} params, {} bytes shared, max block {}", i.name, t.elapsed().as_secs_f64(), i.params.len(), i.shared_bytes, f.pso.max_total_threads_per_threadgroup()),
                    Err(e) => println!("  {:10} PIPELINE FAILED: {}", i.name, e),
                }
            }
        }
        Err(e) => { let e: String = e.lines().filter(|l| !l.contains("warning")).take(25).collect::<Vec<_>>().join("\n"); println!("FAILED: {}", e); }
    }
}
