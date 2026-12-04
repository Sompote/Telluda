//! Stress test of shared memory + barriers in the shape of Granum's k_reduce.
fn main() {
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/kernels/basic.ptx")).unwrap();
    let mut rt = telluda::rt::Runtime::new(0).unwrap();
    let mut m = rt.load_module(&src).unwrap();
    let f = rt.get_function(&mut m, "reduce42").unwrap() as *const telluda::rt::FuncData;
    let f = unsafe { &*f };
    let nv = 42usize;
    let mut total_bad = 0usize;
    let mut launches = 0usize;
    for &n in &[1u32, 2, 7, 300, 5000] {
        let x: Vec<f32> = (0..n).map(|i| ((i * 7 + 3) % 11) as f32 + 1.0).collect();
        let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dx = rt.alloc(xb.len() as u64).unwrap();
        rt.write(dx, &xb).unwrap();
        let grid = 8u32;
        let out = rt.alloc((grid as usize * nv * 4) as u64).unwrap();
        // reference
        let mut want = vec![0f32; nv];
        let mut per = vec![vec![0f32; nv]; 256];
        for (lid, a) in per.iter_mut().enumerate() {
            a[41] = 1e30;
            let mut i = lid;
            while i < n as usize { for k in 0..41 { let v = x[i] * (k + 1) as f32; if k == 12 { a[k] = a[k].max(v) } else { a[k] += v } } a[41] = a[41].min(x[i]); i += 256; }
        }
        let mut s = 128;
        while s > 0 { for lid in 0..s { for k in 0..nv { let (a2, b2) = (per[lid][k], per[lid + s][k]); per[lid][k] = if k == 12 { a2.max(b2) } else if k == 41 { a2.min(b2) } else { a2 + b2 }; } } s /= 2; }
        want.copy_from_slice(&per[0]);
        let mut bad = 0;
        for _ in 0..400 {
            rt.launch(f, [grid, 1, 1], [256, 1, 1], &[&n.to_le_bytes(), &dx.to_le_bytes(), &out.to_le_bytes()]).unwrap();
            let mut ob = vec![0u8; grid as usize * nv * 4];
            rt.read(out, &mut ob).unwrap();
            launches += 1;
            let got: Vec<f32> = ob.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            if launches == 1 || (n == 300 && launches == 1201) { println!("  want {:?}\n  got0 {:?}\n  got1 {:?}", &want[..], &got[..nv], &got[nv..2 * nv]); }
            if (0..grid as usize).any(|b| (0..nv).any(|k| got[b * nv + k].to_bits() != want[k].to_bits())) { bad += 1; }
        }
        println!("n = {:5}: wrong launches {} / 400", n, bad);
        total_bad += bad;
    }
    println!("total wrong {} / {}", total_bad, launches);
}
