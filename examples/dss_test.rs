//! Stand-alone test of the Metal sparse Cholesky on a 3D grid Laplacian (plus a diagonal shift).
//! dss_test G [SHIFT]: grid G x G x G; also writes nothing. Prints sizes, times and residuals.
use telluda::dss;
use std::time::Instant;
fn main() {
    let g: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(12);
    let shift: f64 = std::env::args().nth(2).and_then(|a| a.parse().ok()).unwrap_or(0.01);
    let n = g * g * g;
    let id = |x: usize, y: usize, z: usize| (z * g + y) * g + x;
    let (mut rp, mut ci, mut ax) = (vec![0i32], Vec::new(), Vec::new());
    for z in 0..g { for y in 0..g { for x in 0..g {
        // lower triangle by rows: neighbours with a smaller index, then the diagonal
        if z > 0 { ci.push(id(x, y, z - 1) as i32); ax.push(-1.0); }
        if y > 0 { ci.push(id(x, y - 1, z) as i32); ax.push(-1.0); }
        if x > 0 { ci.push(id(x - 1, y, z) as i32); ax.push(-1.0); }
        ci.push(id(x, y, z) as i32); ax.push(6.0 + shift);
        rp.push(ci.len() as i32);
    } } }
    let t = Instant::now();
    let sym = dss::analyse(n, &rp, &ci).expect("analysis");
    let ta = t.elapsed().as_secs_f64();
    println!("n {n}, nnz(lower) {}, supernodes {}, levels?, nnz(L) {}, panel elements {}, max width {}, flops {:.3e}, analysis {:.3} s", ci.len(), sym.nsup, sym.lnz, sym.lsize, sym.max_nc, sym.flops, ta);
    let dev = telluda::rt::devices().remove(0);
    let mut num = dss::Numeric::new(&dev, sym).expect("numeric");
    let diag: Vec<f64> = (0..n).map(|j| ax[rp[j + 1] as usize - 1]).collect();
    for round in 0..2 {
        let t = Instant::now();
        num.factor(&ax, &diag, &rp, &ci).expect("factor");
        let tf = t.elapsed().as_secs_f64();
        println!("factor #{round}: {:.3} s, {} dispatches, info {}, {:.2} GFLOP/s", tf, num.dispatches, num.info, num.sym.flops / tf / 1e9);
    }
    let xs: Vec<f64> = (0..n).map(|i| 1.0 + 0.5 * ((i as f64) * 0.001).sin()).collect();
    let b = dss::matvec(n, &rp, &ci, &ax, &xs);
    let nb = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    let t = Instant::now();
    let x1 = num.apply(&b);
    let ts = t.elapsed().as_secs_f64();
    let r1 = dss::matvec(n, &rp, &ci, &ax, &x1).iter().zip(&b).map(|(y, b)| (b - y) * (b - y)).sum::<f64>().sqrt() / nb;
    let (x, steps, res) = dss::solve_refined(&num, n, &rp, &ci, &ax, &b, 30);
    let fwd = x.iter().zip(&xs).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt() / xs.iter().map(|v| v * v).sum::<f64>().sqrt();
    println!("one solve {:.4} s, relative residual {:.3e}; refined in {} steps to {:.3e}, forward error {:.3e}", ts, r1, steps, res, fwd);
}
