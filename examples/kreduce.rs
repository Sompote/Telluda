//! Granum's k_reduce in isolation: one sphere (n = 1, nb = 0), stats[k] = k + 1, everything else zero.
//! Expected outv: [1, 2, ..., 32, 0 (x9), 1e30].
fn main() {
    let src = std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();
    let mut rt = telluda::rt::Runtime::new(0).unwrap();
    let mut m = rt.load_module(&src).unwrap();
    let f = rt.get_function(&mut m, "k_reduce").unwrap() as *const telluda::rt::FuncData;
    let f = unsafe { &*f };
    let np = f.info.params.len();
    let ptrs: Vec<u64> = (0..np).map(|_| { let p = rt.alloc(1 << 16).unwrap(); rt.write(p, &vec![0u8; 1 << 16]).unwrap(); p }).collect();
    rt.write(ptrs[0], &1u32.to_le_bytes()).unwrap(); // P->n = 1
    let stats: Vec<u8> = (0..32).flat_map(|k| ((k + 1) as f32).to_le_bytes()).collect();
    rt.write(ptrs[3], &stats).unwrap();
    let bytes: Vec<[u8; 8]> = ptrs.iter().map(|p| p.to_le_bytes()).collect();
    let args: Vec<&[u8]> = bytes.iter().map(|b| &b[..]).collect();
    let mut want: Vec<f32> = (1..=32).map(|k| k as f32).collect();
    want.extend([0.0; 9]);
    want.push(1e30);
    let mut bad = 0;
    for it in 0..200 {
        rt.launch(f, [1, 1, 1], [256, 1, 1], &args).unwrap();
        let mut ob = vec![0u8; 42 * 4];
        rt.read(ptrs[4], &mut ob).unwrap();
        let got: Vec<f32> = ob.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        if got != want { bad += 1; if bad == 1 { println!("launch {it}:\n  want {:?}\n  got  {:?}", want, got); } }
    }
    println!("wrong launches {} / 200", bad);
}
