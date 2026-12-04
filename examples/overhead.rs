//! Measures the runtime's fixed costs: launch, small write, small read, and a Granum-like step.
use std::time::Instant;
fn main() {
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/kernels/basic.ptx")).unwrap();
    let mut rt = telluda::rt::Runtime::new(0).unwrap();
    let mut m = rt.load_module(&src).unwrap();
    let n = 256i32;
    let x = rt.alloc(4096).unwrap();
    let y = rt.alloc(4096).unwrap();
    rt.write(x, &vec![0u8; 4096]).unwrap();
    rt.write(y, &vec![0u8; 4096]).unwrap();
    let f = rt.get_function(&mut m, "saxpy").unwrap() as *const telluda::rt::FuncData;
    let f = unsafe { &*f };
    let a = 1.0f32;
    let args: [&[u8]; 4] = [&n.to_le_bytes(), &a.to_le_bytes(), &x.to_le_bytes(), &y.to_le_bytes()];
    let mut buf = [0u8; 64];
    rt.sync().unwrap();
    let it = 300;
    let t = Instant::now();
    for _ in 0..it { rt.launch(f, [2, 1, 1], [128, 1, 1], &args).unwrap(); rt.sync().unwrap(); }
    println!("launch + sync            {:8.3} ms", t.elapsed().as_secs_f64() * 1e3 / it as f64);
    let t = Instant::now();
    for _ in 0..it { rt.write(x, &buf).unwrap(); rt.sync().unwrap(); }
    println!("write 64 B + sync        {:8.3} ms", t.elapsed().as_secs_f64() * 1e3 / it as f64);
    let t = Instant::now();
    for _ in 0..it { rt.read(y, &mut buf).unwrap(); }
    println!("read 64 B                {:8.3} ms", t.elapsed().as_secs_f64() * 1e3 / it as f64);
    let t = Instant::now();
    for _ in 0..it { rt.write(x, &buf).unwrap(); for _ in 0..6 { rt.launch(f, [2, 1, 1], [128, 1, 1], &args).unwrap(); } rt.read(y, &mut buf).unwrap(); }
    println!("write + 6 launches + read {:7.3} ms", t.elapsed().as_secs_f64() * 1e3 / it as f64);
    let t = Instant::now();
    for _ in 0..it { for _ in 0..60 { rt.launch(f, [2, 1, 1], [128, 1, 1], &args).unwrap(); } rt.sync().unwrap(); }
    println!("60 launches + sync       {:8.3} ms", t.elapsed().as_secs_f64() * 1e3 / it as f64);
}
