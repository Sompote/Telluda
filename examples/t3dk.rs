//! Tellus3D matrix files (T3DK): `t3dk info K.bin` analyses a dumped matrix with the Metal solver's
//! symbolic phase; `t3dk grid G out.bin` writes a G^3 grid Laplacian in the same format.
use telluda::dss;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "grid" {
        let g: usize = a[2].parse().unwrap();
        let n = g * g * g;
        let id = |x: usize, y: usize, z: usize| (z * g + y) * g + x;
        let (mut ap, mut ai, mut ax) = (vec![0u64], Vec::<u64>::new(), Vec::<f64>::new());
        for z in 0..g { for y in 0..g { for x in 0..g {
            if z > 0 { ai.push(id(x, y, z - 1) as u64); ax.push(-1.0); }
            if y > 0 { ai.push(id(x, y - 1, z) as u64); ax.push(-1.0); }
            if x > 0 { ai.push(id(x - 1, y, z) as u64); ax.push(-1.0); }
            ai.push(id(x, y, z) as u64); ax.push(6.01);
            ap.push(ai.len() as u64);
        } } }
        let mut b: Vec<u8> = b"T3DK".to_vec();
        for v in [n as u64, ax.len() as u64, 0u64] { b.extend_from_slice(&v.to_le_bytes()); }
        for v in ap.iter().chain(ai.iter()) { b.extend_from_slice(&v.to_le_bytes()); }
        for v in &ax { b.extend_from_slice(&v.to_le_bytes()); }
        std::fs::write(&a[3], b).unwrap();
        println!("wrote {} (n {n}, nnz {})", a[3], ax.len());
        return;
    }
    let b = std::fs::read(&a[2]).unwrap();
    let u = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let (n, nnz, ind) = (u(4) as usize, u(12) as usize, u(20) != 0);
    let rp: Vec<i32> = (0..=n).map(|i| u(28 + 8 * i) as i32).collect();
    let o = 28 + 8 * (n + 1);
    let ci: Vec<i32> = (0..nnz).map(|i| u(o + 8 * i) as i32).collect();
    let t = std::time::Instant::now();
    let s = dss::analyse(n, &rp, &ci).expect("analysis");
    println!("n {n}, nnz {nnz}, indefinite {ind}: analysis {:.2} s, {} supernodes, nnz(L) {} ({:.1}x fill), panel storage {:.2} GB in FP32, widest supernode {}, {:.3e} flops",
        t.elapsed().as_secs_f64(), s.nsup, s.lnz, s.lnz as f64 / nnz as f64, s.lsize as f64 * 4.0 / 1e9, s.max_nc, s.flops);
}
