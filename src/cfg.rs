//! Control-flow structuring: rebuilds loops and nested blocks from PTX branches.
//!
//! PTX has arbitrary branches and Metal has only structured control flow. For a reducible
//! control-flow graph (what compilers emit) the blocks are laid out so that every loop is
//! contiguous with its header first; a loop becomes `while (true) { ... break; }`, and every
//! forward branch that is not a fall-through targets the end of a `do { ... } while (false);`
//! scope. A branch that leaves several scopes at once sets `cm_br` and unwinds one scope at a time.

use crate::ptx::{Func, Inst, Operand, Stmt};
use std::collections::{HashMap, HashSet};

pub enum Term { Ret, Jump(usize), Cond { pred: String, neg: bool, t: usize, f: usize } }
pub struct BB<'a> { pub insts: Vec<&'a Inst>, pub term: Term }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scope { Loop(usize), Block(usize) }

pub enum Ev {
    Open(Scope, u32),
    /// scope, id, whether a multi-level branch unwinds through it, enclosing scope
    Close(Scope, u32, bool, Option<(Scope, u32)>),
    Code(usize),
}

#[derive(Clone, Copy, Debug)]
pub enum J { Fall, Break, Continue, Multi(u32) }

pub struct Plan<'a> {
    pub blocks: Vec<BB<'a>>,
    pub events: Vec<Ev>,
    /// how block `a` reaches successor `b`
    pub jumps: HashMap<(usize, usize), J>,
}

enum Raw { Open, Ret, Jump(String), Cond(String, bool, String, usize), Fall(usize) }

fn succs(t: &Term) -> Vec<usize> {
    match t { Term::Ret => vec![], Term::Jump(a) => vec![*a], Term::Cond { t, f, .. } => vec![*t, *f] }
}

struct G { n: usize, succ: Vec<Vec<usize>>, body: HashMap<usize, Vec<bool>>, size: HashMap<usize, usize> }

impl G {
    /// lay out `region` (entered at `entry`; `own` is the header of the loop being laid out)
    fn layout(&self, region: &[bool], entry: usize, own: Option<usize>, out: &mut Vec<usize>) {
        // each node's representative: the header of its outermost child loop, or itself
        let mut rep: Vec<usize> = (0..self.n).collect();
        for x in 0..self.n {
            if !region[x] { continue; }
            let mut best: Option<usize> = None;
            for (&h, b) in &self.body {
                if Some(h) == own || !region[h] || !b[x] { continue; }
                if best.map_or(true, |o| self.size[&h] > self.size[&o]) { best = Some(h); }
            }
            if let Some(h) = best { rep[x] = h; }
        }
        let mut seen = vec![false; self.n];
        let mut post = Vec::new();
        // iterative depth-first search over representatives
        let members = |r: usize| -> Vec<usize> {
            if rep[r] == r && self.body.contains_key(&r) && Some(r) != own { (0..self.n).filter(|&x| region[x] && rep[x] == r).collect() } else { vec![r] }
        };
        let next = |r: usize| -> Vec<usize> {
            let mut v = Vec::new();
            for m in members(r) {
                for &s in &self.succ[m] {
                    if !region[s] || Some(s) == own { continue; }
                    let rs = rep[s];
                    if rs != r && !v.contains(&rs) { v.push(rs); }
                }
            }
            v
        };
        let start = rep[entry];
        let mut stack: Vec<(usize, Vec<usize>, usize)> = vec![(start, next(start), 0)];
        seen[start] = true;
        while let Some(top) = stack.last_mut() {
            if top.2 < top.1.len() {
                let s = top.1[top.2];
                top.2 += 1;
                if !seen[s] { seen[s] = true; let nx = next(s); stack.push((s, nx, 0)); }
            } else {
                post.push(top.0);
                stack.pop();
            }
        }
        for &r in post.iter().rev() {
            if self.body.contains_key(&r) && Some(r) != own { self.layout(&self.body[&r], r, Some(r), out); } else { out.push(r); }
        }
    }
}

pub fn plan(f: &Func) -> Result<Plan<'_>, String> {
    // ---- basic blocks ----
    let mut insts: Vec<Vec<&Inst>> = vec![Vec::new()];
    let mut raw: Vec<Raw> = vec![Raw::Open];
    let mut labels: HashMap<&str, usize> = HashMap::new();
    let mut cur = 0usize;
    for s in &f.body {
        match s {
            Stmt::Label(l) => {
                if !(insts[cur].is_empty() && matches!(raw[cur], Raw::Open)) {
                    let nb = insts.len();
                    if matches!(raw[cur], Raw::Open) { raw[cur] = Raw::Fall(nb); }
                    insts.push(Vec::new());
                    raw.push(Raw::Open);
                    cur = nb;
                }
                labels.insert(l.as_str(), cur);
            }
            Stmt::Inst(i) => match i.op[0].as_str() {
                "bra" => {
                    let l = match i.args.first() { Some(Operand::Sym(l, _)) => l.clone(), _ => return Err("bad branch target".into()) };
                    let nb = insts.len();
                    raw[cur] = match &i.pred { Some((p, neg)) => Raw::Cond(p.clone(), *neg, l, nb), None => Raw::Jump(l) };
                    insts.push(Vec::new());
                    raw.push(Raw::Open);
                    cur = nb;
                }
                "ret" | "exit" | "trap" => {
                    if i.pred.is_some() { return Err("predicated return".into()); }
                    raw[cur] = Raw::Ret;
                    insts.push(Vec::new());
                    raw.push(Raw::Open);
                    cur = insts.len() - 1;
                }
                _ => insts[cur].push(i),
            },
        }
    }
    let n = insts.len();
    let lab = |l: &str| labels.get(l).copied().ok_or(format!("unknown label {}", l));
    let mut blocks = Vec::with_capacity(n);
    for (k, r) in raw.into_iter().enumerate() {
        let term = match r {
            Raw::Open | Raw::Ret => Term::Ret,
            Raw::Jump(l) => Term::Jump(lab(&l)?),
            Raw::Fall(x) => Term::Jump(x),
            Raw::Cond(p, neg, l, fall) => { let t = lab(&l)?; if t == fall { Term::Jump(t) } else { Term::Cond { pred: p, neg, t, f: fall } } }
        };
        blocks.push(BB { insts: std::mem::take(&mut insts[k]), term });
    }
    let succ: Vec<Vec<usize>> = blocks.iter().map(|b| succs(&b.term)).collect();

    // ---- reachability, reverse post-order, dominators ----
    let mut seen = vec![false; n];
    let mut post = Vec::new();
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        if top.1 < succ[top.0].len() {
            let s = succ[top.0][top.1];
            top.1 += 1;
            if !seen[s] { seen[s] = true; stack.push((s, 0)); }
        } else { post.push(top.0); stack.pop(); }
    }
    let rpo: Vec<usize> = post.iter().rev().copied().collect();
    let mut order = vec![usize::MAX; n];
    for (k, &b) in rpo.iter().enumerate() { order[b] = k; }
    let mut preds = vec![Vec::new(); n];
    for &a in &rpo { for &s in &succ[a] { preds[s].push(a); } }
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new = usize::MAX;
            for &p in &preds[b] {
                if idom[p] == usize::MAX { continue; }
                if new == usize::MAX { new = p; continue; }
                let (mut x, mut y) = (p, new);
                while x != y {
                    while order[x] > order[y] { x = idom[x]; }
                    while order[y] > order[x] { y = idom[y]; }
                }
                new = x;
            }
            if idom[b] != new { idom[b] = new; changed = true; }
        }
    }
    let dominates = |h: usize, mut a: usize| -> bool { loop { if a == h { return true; } if a == 0 { return false; } a = idom[a]; } };

    // ---- natural loops ----
    let mut body: HashMap<usize, Vec<bool>> = HashMap::new();
    for &a in &rpo {
        for &h in &succ[a] {
            if !dominates(h, a) { continue; }
            let b = body.entry(h).or_insert_with(|| { let mut v = vec![false; n]; v[h] = true; v });
            let mut st = vec![a];
            while let Some(x) = st.pop() {
                if b[x] { continue; }
                b[x] = true;
                st.extend(preds[x].iter().copied());
            }
        }
    }
    let size: HashMap<usize, usize> = body.iter().map(|(&h, b)| (h, b.iter().filter(|&&x| x).count())).collect();
    let g = G { n, succ: succ.clone(), body, size };

    // ---- layout ----
    let mut lay = Vec::new();
    g.layout(&seen, 0, None, &mut lay);
    if lay.len() != rpo.len() { return Err("layout lost blocks".into()); }
    let mut pos = vec![usize::MAX; n];
    for (k, &b) in lay.iter().enumerate() { pos[b] = k; }
    for (&h, b) in &g.body {
        for x in 0..n { if b[x] && !(pos[x] >= pos[h] && pos[x] < pos[h] + g.size[&h]) { return Err("loop is not contiguous".into()); } }
    }
    for &a in &lay {
        for &b in &succ[a] {
            let back = g.body.get(&b).map_or(false, |l| l[a]);
            if !(pos[b] > pos[a] || back) { return Err("irreducible control flow".into()); }
        }
    }

    // ---- scopes ----
    // forward targets that need a block scope, and where each scope opens
    let mut targets: Vec<usize> = Vec::new();
    for &a in &lay { for &b in &succ[a] { if pos[b] > pos[a] + 1 && !targets.contains(&b) { targets.push(b); } } }
    let open_at = |b: usize| -> Option<usize> {
        g.body.iter().filter(|(&h, l)| h != b && l[b]).min_by_key(|(&h, _)| g.size[&h]).map(|(&h, _)| h)
    };
    let mut opens: HashMap<Option<usize>, Vec<usize>> = HashMap::new();
    for &b in &targets { opens.entry(open_at(b)).or_default().push(b); }
    for v in opens.values_mut() { v.sort_by_key(|&b| std::cmp::Reverse(pos[b])); }

    let mut events = Vec::new();
    let mut jumps = HashMap::new();
    let mut st: Vec<(Scope, u32)> = Vec::new();
    let mut unwinds: HashSet<u32> = HashSet::new();
    let mut next_id = 1u32;
    let close = |st: &mut Vec<(Scope, u32)>, events: &mut Vec<Ev>, unwinds: &HashSet<u32>| {
        let (s, id) = st.pop().unwrap();
        events.push(Ev::Close(s, id, unwinds.contains(&id), st.last().copied()));
    };
    for (k, &b) in lay.iter().enumerate() {
        // close the loops that ended with the previous block and the scopes that end here
        loop {
            match st.last() {
                Some(&(Scope::Loop(h), _)) if pos[h] + g.size[&h] == k => close(&mut st, &mut events, &unwinds),
                Some(&(Scope::Block(t), _)) if t == b => close(&mut st, &mut events, &unwinds),
                _ => break,
            }
        }
        if k == 0 {
            for &t in opens.get(&None).map(|v| v.as_slice()).unwrap_or(&[]) { st.push((Scope::Block(t), next_id)); events.push(Ev::Open(Scope::Block(t), next_id)); next_id += 1; }
        }
        if g.body.contains_key(&b) {
            st.push((Scope::Loop(b), next_id)); events.push(Ev::Open(Scope::Loop(b), next_id)); next_id += 1;
            for &t in opens.get(&Some(b)).map(|v| v.as_slice()).unwrap_or(&[]) { st.push((Scope::Block(t), next_id)); events.push(Ev::Open(Scope::Block(t), next_id)); next_id += 1; }
        }
        events.push(Ev::Code(b));
        for &t in &succ[b] {
            let j = if pos[t] == k + 1 { J::Fall } else {
                let want = if pos[t] <= k { Scope::Loop(t) } else { Scope::Block(t) };
                let at = st.iter().rposition(|s| s.0 == want).ok_or("branch target has no enclosing scope")?;
                if at == st.len() - 1 { if matches!(want, Scope::Loop(_)) { J::Continue } else { J::Break } }
                else { for s in &st[at + 1..] { unwinds.insert(s.1); } J::Multi(st[at].1) }
            };
            jumps.insert((b, t), j);
        }
    }
    while !st.is_empty() {
        if matches!(st.last(), Some((Scope::Block(_), _))) { return Err("unclosed block scope".into()); }
        close(&mut st, &mut events, &unwinds);
    }
    Ok(Plan { blocks, events, jumps })
}
