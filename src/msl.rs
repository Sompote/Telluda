//! PTX -> Metal Shading Language translator.
//!
//! Memory model: the whole CUDA device address space is one Metal buffer `H`
//! ("linear device memory"); a CUDA device pointer is a byte offset into it.
//! Shared and local memory are per-kernel arrays, addressed through tagged
//! 64-bit addresses so that generic PTX loads and stores still work.
//! Double precision is carried as IEEE bit patterns in `ulong` and computed
//! with the softfloat64 routines, because Metal has no `double`.

use crate::ptx::{param_layout, Func, Inst, Module, Operand, Space, Stmt, Ty};
use std::collections::HashMap;
use std::fmt::Write;

pub const SOFTFLOAT: &str = include_str!("../shaders/softfloat64.h");
pub const SH_TAG: u64 = 1 << 63;
pub const LO_TAG: u64 = 1 << 62;
/// bytes of launch header (ntid xyz, nctaid xyz, padding) before the kernel arguments
pub const ARG_BASE: usize = 32;
/// heap offset and entry count of the spin-lock table used for 64-bit atomics
pub const LOCK_BASE: u64 = 4096;
pub const LOCK_COUNT: u64 = 4096;

pub const HELPERS: &str = r#"
static inline float cm_rnd(float f, int m) { return m == 0 ? rint(f) : (m == 1 ? trunc(f) : (m == 2 ? floor(f) : ceil(f))); }
static inline int cm_f2s32(float f) { return isnan(f) ? 0 : (f >= 2147483648.0f ? 2147483647 : (f <= -2147483648.0f ? (int)0x80000000 : (int)f)); }
static inline uint cm_f2u32(float f) { return (isnan(f) || f <= 0.0f) ? 0u : (f >= 4294967296.0f ? 0xFFFFFFFFu : (uint)f); }
static inline long cm_f2s64(float f) { return f64_to_i64(f64_from_f32bits(as_type<uint>(f)), 1); }
static inline ulong cm_f2u64(float f) { return f64_to_u64(f64_from_f32bits(as_type<uint>(f)), 1); }
static inline float cm_s64f(long v) { return as_type<float>(f64_to_f32bits(f64_from_i64(v))); }
static inline float cm_u64f(ulong v) { return as_type<float>(f64_to_f32bits(f64_from_u64(v))); }
"#;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RC { Bool, U32, U64, F32, F64 }

fn rc_of(t: Ty) -> RC {
    match t {
        Ty::Pred => RC::Bool,
        Ty::F32 => RC::F32,
        Ty::F64 => RC::F64,
        Ty::B64 | Ty::U64 | Ty::S64 => RC::U64,
        _ => RC::U32,
    }
}

fn mslty(t: Ty) -> &'static str {
    match t {
        Ty::Pred => "bool",
        Ty::B8 | Ty::U8 => "uchar",
        Ty::S8 => "char",
        Ty::B16 | Ty::U16 | Ty::F16 => "ushort",
        Ty::S16 => "short",
        Ty::B32 | Ty::U32 => "uint",
        Ty::S32 => "int",
        Ty::B64 | Ty::U64 | Ty::F64 => "ulong",
        Ty::S64 => "long",
        Ty::F32 => "float",
    }
}
fn unsigned_ty(t: Ty) -> &'static str {
    match t.size() { 1 => "uchar", 2 => "ushort", 4 => "uint", _ => "ulong" }
}
fn bits(t: Ty) -> u32 { (t.size() * 8) as u32 }

#[derive(Clone, Debug)]
pub struct KernelInfo {
    pub name: String,
    pub msl_name: String,
    /// (offset, size) of each parameter in the argument block
    pub params: Vec<(usize, usize)>,
    pub args_size: usize,
    pub shared_bytes: usize,
    /// uses __syncthreads (GPU only)
    pub has_barrier: bool,
    /// uses atomic instructions (never split across devices)
    pub has_atomics: bool,
    /// some address is built only from values loaded from memory: the kernel may reach
    /// allocations that are not among its arguments
    pub opaque: bool,
}

#[derive(Clone, Copy, Debug)]
enum SymAddr { Heap(u64), Shared(u64), Local(u64) }

struct Ctx<'a> {
    f: &'a Func,
    regs: HashMap<String, RC>,
    param_off: HashMap<String, usize>,
    syms: HashMap<String, SymAddr>,
    has_sh: bool,
    has_lo: bool,
}

type R<T> = Result<T, String>;

fn rname(r: &str) -> String { format!("v_{}", r.trim_start_matches('%').replace(['.', '$'], "_")) }

fn ilit(v: i128, t: Ty) -> String {
    if t.size() == 8 { format!("0x{:x}ul", v as u64) } else { format!("0x{:x}u", v as u32) }
}

impl<'a> Ctx<'a> {
    fn err<T>(&self, i: &Inst, msg: &str) -> R<T> {
        Err(format!("{}: line {}: `{}`: {}", self.f.name, i.line, i.op.join("."), msg))
    }

    fn rc(&self, r: &str) -> R<RC> { self.regs.get(r).copied().ok_or(format!("{}: undeclared register {}", self.f.name, r)) }

    fn sym_addr(&self, name: &str, off: i64) -> R<String> {
        match self.syms.get(name) {
            Some(SymAddr::Heap(a)) => Ok(format!("0x{:x}ul", a.wrapping_add(off as u64))),
            Some(SymAddr::Shared(o)) => Ok(format!("0x{:x}ul", SH_TAG | o.wrapping_add(off as u64))),
            Some(SymAddr::Local(o)) => Ok(format!("0x{:x}ul", LO_TAG | o.wrapping_add(off as u64))),
            None => Err(format!("{}: unknown symbol {}", self.f.name, name)),
        }
    }

    /// expression of MSL type `mslty(t)` holding the operand read as PTX type `t`
    fn val(&self, o: &Operand, t: Ty) -> R<String> {
        let mt = mslty(t);
        Ok(match o {
            Operand::Reg(r) => {
                let n = rname(r);
                match (self.rc(r)?, rc_of(t)) {
                    (RC::F32, RC::F32) => n,
                    (RC::F32, RC::Bool) => format!("({} != 0.0f)", n),
                    (RC::F32, _) => format!("({})as_type<uint>({})", mt, n),
                    (RC::U32, RC::F32) => format!("as_type<float>({})", n),
                    (RC::U64, RC::F32) | (RC::F64, RC::F32) => format!("as_type<float>((uint){})", n),
                    (RC::Bool, RC::Bool) => n,
                    (RC::Bool, RC::F32) => format!("({} ? 1.0f : 0.0f)", n),
                    (_, RC::Bool) => format!("({} != 0)", n),
                    (RC::U64, RC::U64) | (RC::F64, RC::F64) | (RC::U64, RC::F64) | (RC::F64, RC::U64) if mt == "ulong" => n,
                    (RC::U32, RC::U32) if mt == "uint" => n,
                    _ => format!("({}){}", mt, n),
                }
            }
            Operand::Imm(v) => match t {
                Ty::Pred => (if *v != 0 { "true" } else { "false" }).to_string(),
                Ty::F32 => format!("as_type<float>(0x{:x}u)", (*v as f32).to_bits()),
                Ty::F64 => format!("0x{:x}ul", (*v as f64).to_bits()),
                _ => format!("({}){}", mt, ilit(*v, t)),
            },
            Operand::F32(b) => match t {
                Ty::F32 => format!("as_type<float>(0x{:x}u)", b),
                Ty::F64 => format!("0x{:x}ul", (f32::from_bits(*b) as f64).to_bits()),
                _ => format!("({})0x{:x}u", mt, b),
            },
            Operand::F64(b) => match t {
                Ty::F32 => format!("as_type<float>(0x{:x}u)", (f64::from_bits(*b) as f32).to_bits()),
                _ => format!("({})0x{:x}ul", mt, b),
            },
            Operand::Special(s, c) => {
                let comp = ["x", "y", "z"][*c as usize];
                let e = match s.as_str() {
                    "tid" => format!("cm_tid.{}", comp),
                    "ntid" => format!("cm_ntid.{}", comp),
                    "ctaid" => format!("cm_ctaid.{}", comp),
                    "nctaid" => format!("cm_nctaid.{}", comp),
                    "gridid" => "0u".to_string(),
                    _ => return Err(format!("{}: unsupported special register %{}", self.f.name, s)),
                };
                format!("({}){}", mt, e)
            }
            Operand::Sym(n, off) => format!("({}){}", mt, self.sym_addr(n, *off)?),
            Operand::Mem(..) | Operand::List(..) => return Err(format!("{}: memory operand used as a value", self.f.name)),
        })
    }

    /// statement assigning `e` (of MSL type `mslty(t)`) to register `dst`
    fn set(&self, dst: &Operand, t: Ty, e: &str) -> R<String> {
        let r = match dst { Operand::Reg(r) => r, o => return Err(format!("{}: bad destination {:?}", self.f.name, o)) };
        let n = rname(r);
        Ok(match (self.rc(r)?, rc_of(t)) {
            (RC::F32, RC::F32) => format!("{} = {};", n, e),
            (RC::F32, _) => format!("{} = as_type<float>((uint)({}));", n, e),
            (RC::U32, RC::F32) => format!("{} = as_type<uint>({});", n, e),
            (RC::U32, _) => format!("{} = (uint)({});", n, e),
            (RC::U64, RC::F32) | (RC::F64, RC::F32) => format!("{} = (ulong)as_type<uint>({});", n, e),
            (RC::U64, _) | (RC::F64, _) => format!("{} = (ulong)({});", n, e),
            (RC::Bool, RC::Bool) => format!("{} = {};", n, e),
            (RC::Bool, _) => format!("{} = (({}) != 0);", n, e),
        })
    }

    fn addr(&self, o: &Operand) -> R<String> {
        match o {
            Operand::Mem(base, off) => {
                let b = match &**base {
                    Operand::Reg(_) => self.val(base, Ty::U64)?,
                    Operand::Sym(n, o2) => self.sym_addr(n, *o2)?,
                    Operand::Imm(v) => format!("0x{:x}ul", *v as u64),
                    o => return Err(format!("{}: bad address base {:?}", self.f.name, o)),
                };
                Ok(if *off == 0 { b } else { format!("({} + 0x{:x}ul)", b, *off as u64) })
            }
            o => Err(format!("{}: expected memory operand, got {:?}", self.f.name, o)),
        }
    }

    /// lvalue/rvalue expression for a typed access at `cm_a` in `sp`
    /// address space and byte pointer of the access at `cm_a`
    fn place(sp: Space) -> (&'static str, &'static str) {
        match sp {
            Space::Shared => ("threadgroup", "SHP + (cm_a & 0xFFFFFFFFul)"),
            Space::Local => ("thread", "LOP + (cm_a & 0xFFFFFFFFul)"),
            _ => ("device", "H + cm_a"),
        }
    }

    // Every memory access goes through `uint` words (or `uchar` for narrow types) and is
    // bit-cast to the PTX type. Accessing the same bytes through differently typed pointers
    // would let the Metal compiler assume the accesses cannot overlap and reorder them.
    /// statement `cm_v = <value of type t at cm_a>;`
    fn rd(sp: Space, t: Ty) -> String {
        let (a, b) = Self::place(sp);
        let mt = mslty(t);
        match (t, t.size()) {
            (Ty::F32, _) => format!("cm_v = as_type<float>(*({a} uint*)({b}));"),
            (_, 4) => format!("cm_v = ({mt})(*({a} uint*)({b}));"),
            (_, 8) => format!("cm_v = ({mt})((ulong)(*({a} uint*)({b})) | ((ulong)(*({a} uint*)({b} + 4)) << 32));"),
            (_, 2) => format!("cm_v = ({mt})((uint)(*({a} uchar*)({b})) | ((uint)(*({a} uchar*)({b} + 1)) << 8));"),
            _ => format!("cm_v = ({mt})(*({a} uchar*)({b}));"),
        }
    }
    /// statement storing `cm_v` (of type t) at cm_a
    fn wr(sp: Space, t: Ty) -> String {
        let (a, b) = Self::place(sp);
        match (t, t.size()) {
            (Ty::F32, _) => format!("*({a} uint*)({b}) = as_type<uint>(cm_v);"),
            (_, 4) => format!("*({a} uint*)({b}) = (uint)cm_v;"),
            (_, 8) => format!("{{ *({a} uint*)({b}) = (uint)(ulong)cm_v; *({a} uint*)({b} + 4) = (uint)((ulong)cm_v >> 32); }}"),
            (_, 2) => format!("{{ *({a} uchar*)({b}) = (uchar)cm_v; *({a} uchar*)({b} + 1) = (uchar)((uint)cm_v >> 8); }}"),
            _ => format!("*({a} uchar*)({b}) = (uchar)cm_v;"),
        }
    }
    /// `access` for the space the address belongs to, decided at run time for generic addresses
    fn by_space(&self, sp: Space, t: Ty, access: fn(Space, Ty) -> String) -> String {
        if sp != Space::Generic { return access(sp, t); }
        let h = access(Space::Global, t);
        match (self.has_sh, self.has_lo) {
            (false, false) => h,
            (true, false) => format!("if ((cm_a >> 63) != 0) {{ {} }} else {{ {} }}", access(Space::Shared, t), h),
            (false, true) => format!("if ((cm_a >> 62) != 0) {{ {} }} else {{ {} }}", access(Space::Local, t), h),
            (true, true) => format!("if ((cm_a >> 63) != 0) {{ {} }} else if ((cm_a >> 62) != 0) {{ {} }} else {{ {} }}", access(Space::Shared, t), access(Space::Local, t), h),
        }
    }

    fn load(&self, sp: Space, t: Ty, a: &str, dst: &Operand) -> R<String> {
        Ok(format!("{{ ulong cm_a = {}; {} cm_v; {} {} }}", a, mslty(t), self.by_space(sp, t, Self::rd), self.set(dst, t, "cm_v")?))
    }

    fn store(&self, sp: Space, t: Ty, a: &str, v: &str) -> String {
        format!("{{ ulong cm_a = {}; {} cm_v = {}; {} }}", a, mslty(t), v, self.by_space(sp, t, Self::wr))
    }

    fn inst(&self, i: &Inst) -> R<String> {
        let op = i.op[0].as_str();
        let mods: Vec<&str> = i.op[1..].iter().map(|s| s.as_str()).collect();
        let has = |m: &str| mods.contains(&m);
        let tys: Vec<Ty> = mods.iter().filter_map(|m| Ty::parse(m)).collect();
        let space = if has("param") { Space::Param } else if has("global") { Space::Global } else if has("const") { Space::Const }
            else if has("shared") { Space::Shared } else if has("local") { Space::Local } else { Space::Generic };
        let a = &i.args;
        let need = |n: usize| -> R<()> { if a.len() < n { self.err(i, "too few operands") } else { Ok(()) } };
        let t0 = tys.first().copied();
        let ty = || -> R<Ty> { t0.ok_or(format!("{}: line {}: missing type on {}", self.f.name, i.line, i.op.join("."))) };
        let rmode = if has("rni") || has("rn") { 0 } else if has("rzi") || has("rz") { 1 } else if has("rmi") || has("rm") { 2 } else if has("rpi") || has("rp") { 3 } else { -1 };

        match op {
            "nop" | "membar" | "prefetch" | "prefetchu" | "brkpt" | "pmevent" => Ok(String::new()),
            // structured kernels only: the barrier sits where the source had __syncthreads()
            "bar" | "barrier" => Ok("threadgroup_barrier(mem_flags::mem_threadgroup);".to_string()),
            "mov" => { need(2)?; let t = ty()?; self.set(&a[0], t, &self.val(&a[1], t)?) }
            "cvta" => { need(2)?; let t = ty()?; self.set(&a[0], t, &self.val(&a[1], t)?) }
            "add" | "sub" | "div" | "rem" | "min" | "max" | "and" | "or" | "xor" | "mul" | "mul24" => {
                need(3)?;
                let t = ty()?;
                let (x, y) = (self.val(&a[1], t)?, self.val(&a[2], t)?);
                let mt = mslty(t);
                let ut = unsigned_ty(t);
                let e = match t {
                    Ty::F32 => match op {
                        "add" => format!("({} + {})", x, y), "sub" => format!("({} - {})", x, y),
                        "mul" => format!("({} * {})", x, y), "div" => format!("({} / {})", x, y),
                        "min" => format!("fmin({}, {})", x, y), "max" => format!("fmax({}, {})", x, y),
                        _ => return self.err(i, "unsupported f32 operation"),
                    },
                    Ty::F64 => match op {
                        "add" | "sub" | "mul" | "div" | "min" | "max" => format!("f64_{}({}, {})", op, x, y),
                        "and" => format!("({} & {})", x, y), "or" => format!("({} | {})", x, y), "xor" => format!("({} ^ {})", x, y),
                        _ => return self.err(i, "unsupported f64 operation"),
                    },
                    Ty::Pred => match op {
                        "and" => format!("({} && {})", x, y), "or" => format!("({} || {})", x, y), "xor" => format!("({} != {})", x, y),
                        _ => return self.err(i, "unsupported predicate operation"),
                    },
                    _ => match op {
                        "add" => format!("({})(({}){} + ({}){})", mt, ut, x, ut, y),
                        "sub" => format!("({})(({}){} - ({}){})", mt, ut, x, ut, y),
                        "mul" | "mul24" if has("wide") => {
                            let wt = match (t.size(), t.is_signed()) { (4, true) => Ty::S64, (4, false) => Ty::U64, (2, true) => Ty::S32, (2, false) => Ty::U32, _ => return self.err(i, "bad mul.wide type") };
                            let w = mslty(wt);
                            return self.set(&a[0], wt, &format!("(({}){} * ({}){})", w, x, w, y));
                        }
                        "mul" | "mul24" if has("hi") => format!("mulhi({}, {})", x, y),
                        "mul" | "mul24" => format!("({})(({}){} * ({}){})", mt, ut, x, ut, y),
                        "div" => format!("({} / {})", x, y),
                        "rem" => format!("({} % {})", x, y),
                        "min" => format!("min({}, {})", x, y),
                        "max" => format!("max({}, {})", x, y),
                        "and" => format!("({} & {})", x, y),
                        "or" => format!("({} | {})", x, y),
                        _ => format!("({} ^ {})", x, y),
                    },
                };
                self.set(&a[0], t, &e)
            }
            "mad" | "fma" => {
                need(4)?;
                let t = ty()?;
                let (x, y) = (self.val(&a[1], t)?, self.val(&a[2], t)?);
                match t {
                    Ty::F32 if op == "fma" => self.set(&a[0], t, &format!("fma({}, {}, {})", x, y, self.val(&a[3], t)?)),
                    Ty::F32 => self.set(&a[0], t, &format!("({} * {} + {})", x, y, self.val(&a[3], t)?)),
                    Ty::F64 if op == "fma" => self.set(&a[0], t, &format!("f64_fma({}, {}, {})", x, y, self.val(&a[3], t)?)),
                    Ty::F64 => self.set(&a[0], t, &format!("f64_add(f64_mul({}, {}), {})", x, y, self.val(&a[3], t)?)),
                    _ if has("wide") => {
                        let wt = if t.is_signed() { Ty::S64 } else { Ty::U64 };
                        let w = mslty(wt);
                        self.set(&a[0], wt, &format!("(({})(({}){} * ({}){}) + (ulong){})", w, w, x, w, y, self.val(&a[3], wt)?))
                    }
                    _ if has("hi") => self.set(&a[0], t, &format!("({})(({})mulhi({}, {}) + ({}){})", mslty(t), unsigned_ty(t), x, y, unsigned_ty(t), self.val(&a[3], t)?)),
                    _ => {
                        let ut = unsigned_ty(t);
                        self.set(&a[0], t, &format!("({})(({}){} * ({}){} + ({}){})", mslty(t), ut, x, ut, y, ut, self.val(&a[3], t)?))
                    }
                }
            }
            "neg" | "abs" | "not" | "cnot" | "sqrt" | "rsqrt" | "rcp" | "sin" | "cos" | "lg2" | "ex2" | "popc" | "clz" | "brev" | "tanh" => {
                need(2)?;
                let t = ty()?;
                let x = self.val(&a[1], t)?;
                let ut = unsigned_ty(t);
                let mt = mslty(t);
                let e = match (op, t) {
                    ("neg", Ty::F32) => format!("(-{})", x),
                    ("neg", Ty::F64) => format!("f64_neg({})", x),
                    ("neg", _) => format!("({})(({})0 - ({}){})", mt, ut, ut, x),
                    ("abs", Ty::F32) => format!("fabs({})", x),
                    ("abs", Ty::F64) => format!("f64_abs({})", x),
                    ("abs", _) => format!("({})abs({})", mt, x),
                    ("not", Ty::Pred) => format!("(!{})", x),
                    ("not", _) => format!("({})(~{})", mt, x),
                    ("cnot", _) => format!("({})(({} == 0) ? 1 : 0)", mt, x),
                    ("sqrt", Ty::F32) => format!("sqrt({})", x),
                    ("sqrt", Ty::F64) => format!("f64_sqrt({})", x),
                    ("rsqrt", Ty::F32) => format!("rsqrt({})", x),
                    ("rsqrt", Ty::F64) => format!("f64_div(0x3ff0000000000000ul, f64_sqrt({}))", x),
                    ("rcp", Ty::F32) => format!("(1.0f / {})", x),
                    ("rcp", Ty::F64) => format!("f64_div(0x3ff0000000000000ul, {})", x),
                    ("sin", Ty::F32) => format!("sin({})", x),
                    ("cos", Ty::F32) => format!("cos({})", x),
                    ("lg2", Ty::F32) => format!("log2({})", x),
                    ("ex2", Ty::F32) => format!("exp2({})", x),
                    ("tanh", Ty::F32) => format!("tanh({})", x),
                    ("popc", _) => return self.set(&a[0], Ty::U32, &format!("(uint)popcount(({}){})", ut, x)),
                    ("clz", _) => return self.set(&a[0], Ty::U32, &format!("(uint)clz(({}){})", ut, x)),
                    ("brev", _) => format!("({})reverse_bits(({}){})", mt, ut, x),
                    _ => return self.err(i, "unsupported unary operation for this type"),
                };
                self.set(&a[0], t, &e)
            }
            "shl" | "shr" => {
                need(3)?;
                let t = ty()?;
                let x = self.val(&a[1], t)?;
                let w = bits(t);
                let mt = mslty(t);
                let e = if let Operand::Imm(n) = &a[2] {
                    let n = *n as u32;
                    if op == "shl" { if n >= w { format!("({})0", mt) } else { format!("({})({} << {}u)", mt, x, n) } }
                    else if t.is_signed() { format!("({})({} >> {}u)", mt, x, n.min(w - 1)) }
                    else if n >= w { format!("({})0", mt) } else { format!("({})({} >> {}u)", mt, x, n) }
                } else {
                    let s = self.val(&a[2], Ty::U32)?;
                    if op == "shl" { format!("(({s} >= {w}u) ? ({mt})0 : ({mt})({x} << {s}))") }
                    else if t.is_signed() { format!("({mt})({x} >> min({s}, {}u))", w - 1) }
                    else { format!("(({s} >= {w}u) ? ({mt})0 : ({mt})({x} >> {s}))") }
                };
                self.set(&a[0], t, &e)
            }
            "copysign" => {
                need(3)?;
                let t = ty()?;
                let (x, y) = (self.val(&a[1], t)?, self.val(&a[2], t)?);
                match t {
                    Ty::F32 => self.set(&a[0], t, &format!("copysign({}, {})", y, x)),
                    Ty::F64 => self.set(&a[0], t, &format!("(({} & 0x7ffffffffffffffful) | ({} & 0x8000000000000000ul))", y, x)),
                    _ => self.err(i, "bad copysign type"),
                }
            }
            "setp" => {
                need(3)?;
                let t = ty()?;
                let cmp = mods.first().copied().unwrap_or("");
                let (x, y) = (self.val(&a[1], t)?, self.val(&a[2], t)?);
                let e = match t {
                    Ty::F32 => match cmp {
                        "eq" => format!("({x} == {y})"), "ne" => format!("({x} < {y} || {x} > {y})"),
                        "lt" => format!("({x} < {y})"), "le" => format!("({x} <= {y})"),
                        "gt" => format!("({x} > {y})"), "ge" => format!("({x} >= {y})"),
                        "equ" => format!("(!({x} < {y} || {x} > {y}))"), "neu" => format!("(!({x} == {y}))"),
                        "ltu" => format!("(!({x} >= {y}))"), "leu" => format!("(!({x} > {y}))"),
                        "gtu" => format!("(!({x} <= {y}))"), "geu" => format!("(!({x} < {y}))"),
                        "num" => format!("(!isnan({x}) && !isnan({y}))"), "nan" => format!("(isnan({x}) || isnan({y}))"),
                        _ => return self.err(i, "unsupported comparison"),
                    },
                    Ty::F64 => match cmp {
                        "eq" => format!("f64_eq({x}, {y})"), "ne" => format!("(f64_lt({x}, {y}) || f64_lt({y}, {x}))"),
                        "lt" => format!("f64_lt({x}, {y})"), "le" => format!("f64_le({x}, {y})"),
                        "gt" => format!("f64_lt({y}, {x})"), "ge" => format!("f64_le({y}, {x})"),
                        "equ" => format!("(f64_unord({x}, {y}) || f64_eq({x}, {y}))"), "neu" => format!("(!f64_eq({x}, {y}))"),
                        "ltu" => format!("(!f64_le({y}, {x}))"), "leu" => format!("(!f64_lt({y}, {x}))"),
                        "gtu" => format!("(!f64_le({x}, {y}))"), "geu" => format!("(!f64_lt({x}, {y}))"),
                        "num" => format!("(!f64_unord({x}, {y}))"), "nan" => format!("f64_unord({x}, {y})"),
                        _ => return self.err(i, "unsupported comparison"),
                    },
                    _ => {
                        let c = match cmp {
                            "eq" => "==", "ne" => "!=", "lt" | "lo" => "<", "le" | "ls" => "<=", "gt" | "hi" => ">", "ge" | "hs" => ">=",
                            _ => return self.err(i, "unsupported comparison"),
                        };
                        if matches!(cmp, "lo" | "ls" | "hi" | "hs") {
                            let ut = unsigned_ty(t);
                            format!("(({ut}){x} {c} ({ut}){y})")
                        } else { format!("({x} {c} {y})") }
                    }
                };
                self.set(&a[0], Ty::Pred, &e)
            }
            "selp" => {
                need(4)?;
                let t = ty()?;
                let e = format!("({} ? {} : {})", self.val(&a[3], Ty::Pred)?, self.val(&a[1], t)?, self.val(&a[2], t)?);
                self.set(&a[0], t, &e)
            }
            "testp" => {
                need(2)?;
                let t = ty()?;
                let x = self.val(&a[1], t)?;
                let k = mods.first().copied().unwrap_or("");
                let e = match (t, k) {
                    (Ty::F32, "notanumber") => format!("isnan({x})"), (Ty::F32, "number") => format!("(!isnan({x}))"),
                    (Ty::F32, "finite") => format!("isfinite({x})"), (Ty::F32, "infinite") => format!("isinf({x})"),
                    (Ty::F64, "notanumber") => format!("f64_isnan({x})"), (Ty::F64, "number") => format!("(!f64_isnan({x}))"),
                    (Ty::F64, "finite") => format!("((({x} >> 52) & 0x7fful) != 0x7fful)"),
                    (Ty::F64, "infinite") => format!("(({x} & 0x7ffffffffffffffful) == 0x7ff0000000000000ul)"),
                    _ => return self.err(i, "unsupported testp"),
                };
                self.set(&a[0], Ty::Pred, &e)
            }
            "cvt" => {
                need(2)?;
                if tys.len() < 2 { return self.err(i, "cvt needs two types"); }
                let (dt, st) = (tys[0], tys[1]);
                let x = self.val(&a[1], st)?;
                let dm = mslty(dt);
                let m = if rmode < 0 { 1 } else { rmode };
                let e = match (st, dt) {
                    (Ty::F16, _) | (_, Ty::F16) => return self.err(i, "half precision is not supported"),
                    (Ty::F32, Ty::F32) => if has("rni") || has("rzi") || has("rmi") || has("rpi") { format!("cm_rnd({}, {})", x, m) } else { x },
                    (Ty::F64, Ty::F64) => if has("rni") || has("rzi") || has("rmi") || has("rpi") { format!("f64_round_int({}, {})", x, m) } else { x },
                    (Ty::F32, Ty::F64) => format!("f64_from_f32bits(as_type<uint>({}))", x),
                    (Ty::F64, Ty::F32) => format!("as_type<float>(f64_to_f32bits({}))", x),
                    (Ty::F32, d) => {
                        let r = format!("cm_rnd({}, {})", x, m);
                        match (d.size(), d.is_signed()) {
                            (8, true) => format!("cm_f2s64({})", r), (8, false) => format!("cm_f2u64({})", r),
                            (_, true) => format!("({})cm_f2s32({})", dm, r), (_, false) => format!("({})cm_f2u32({})", dm, r),
                        }
                    }
                    (Ty::F64, d) => match (d.size(), d.is_signed()) {
                        (8, true) => format!("f64_to_i64({}, {})", x, m), (8, false) => format!("f64_to_u64({}, {})", x, m),
                        (_, true) => format!("({})f64_to_i32({}, {})", dm, x, m), (_, false) => format!("({})f64_to_u32({}, {})", dm, x, m),
                    },
                    (s, Ty::F32) => match (s.size(), s.is_signed()) {
                        (8, true) => format!("cm_s64f({})", x), (8, false) => format!("cm_u64f({})", x),
                        _ => format!("(float)({})", x),
                    },
                    (s, Ty::F64) => if s.is_signed() { format!("f64_from_i64((long)({}))", x) } else { format!("f64_from_u64((ulong)({}))", x) },
                    _ => format!("({})({})", dm, x),
                };
                self.set(&a[0], dt, &e)
            }
            "ld" => {
                need(2)?;
                let t = ty()?;
                let vecn = if has("v2") { 2 } else if has("v4") { 4 } else { 1 };
                let dsts: Vec<&Operand> = match &a[0] { Operand::List(v) => v.iter().collect(), o => vec![o] };
                if dsts.len() != vecn { return self.err(i, "vector width does not match destination list"); }
                let mut out = String::new();
                for (k, d) in dsts.iter().enumerate() {
                    let extra = (k * t.size()) as i64;
                    if space == Space::Param {
                        let (name, off) = match &a[1] { Operand::Mem(b, off) => match &**b { Operand::Sym(n, _) => (n.clone(), *off), _ => return self.err(i, "bad ld.param") }, _ => return self.err(i, "bad ld.param") };
                        if !self.param_off.contains_key(&name) && self.f.vars.iter().any(|v| v.space == Space::Param && v.name == name) {
                            if off != 0 || vecn != 1 || t.size() > 8 { return self.err(i, "unsupported call-slot access"); }
                            let e = match t { Ty::F32 => format!("as_type<float>((uint)cs_{})", name), _ => format!("({})cs_{}", mslty(t), name) };
                            out.push_str(&self.set(d, t, &e)?);
                            continue;
                        }
                        let po = *self.param_off.get(&name).ok_or(format!("{}: unknown parameter {}", self.f.name, name))?;
                        let e = format!("(*(constant {}*)(P + {}))", mslty(t), ARG_BASE as i64 + po as i64 + off + extra);
                        out.push_str(&self.set(d, t, &e)?);
                    } else {
                        let ad = self.addr(&a[1])?;
                        let ad = if extra == 0 { ad } else { format!("({} + {}ul)", ad, extra) };
                        out.push_str(&self.load(space, t, &ad, d)?);
                    }
                    out.push(' ');
                }
                Ok(out)
            }
            "st" => {
                need(2)?;
                let t = ty()?;
                if space == Space::Param {
                    let (name, off) = match &a[0] { Operand::Mem(b, off) => match &**b { Operand::Sym(n, _) => (n.clone(), *off), _ => return self.err(i, "bad st.param") }, _ => return self.err(i, "bad st.param") };
                    if off != 0 || t.size() > 8 || !self.f.vars.iter().any(|v| v.space == Space::Param && v.name == name) { return self.err(i, "unsupported call-slot store"); }
                    let v = self.val(&a[1], t)?;
                    return Ok(match t { Ty::F32 => format!("cs_{} = (ulong)as_type<uint>({});", name, v), _ => format!("cs_{} = (ulong)({});", name, v) });
                }
                let srcs: Vec<&Operand> = match &a[1] { Operand::List(v) => v.iter().collect(), o => vec![o] };
                let mut out = String::new();
                for (k, sv) in srcs.iter().enumerate() {
                    let ad = self.addr(&a[0])?;
                    let ad = if k == 0 { ad } else { format!("({} + {}ul)", ad, k * t.size()) };
                    out.push_str(&self.store(space, t, &ad, &self.val(sv, t)?));
                    out.push(' ');
                }
                Ok(out)
            }
            "atom" => self.atom(i, &mods, space),
            "call" => {
                // only the single-precision math externs of telluda_cuda.h; everything else must be inlined
                let (ret, name, params) = match a.as_slice() {
                    [Operand::List(r), Operand::Sym(n, _), Operand::List(p)] => (r.first(), n, p),
                    [Operand::Sym(n, _), Operand::List(p)] => (None, n, p),
                    _ => return self.err(i, "unsupported call form"),
                };
                let Some(base) = name.strip_prefix("__cm_").and_then(|n| n.strip_suffix('f')) else {
                    return self.err(i, &format!("call to {} is not supported (compile kernels with full inlining)", name));
                };
                let mut xs = Vec::new();
                for p in params { match p { Operand::Sym(n, _) => xs.push(format!("as_type<float>((uint)cs_{})", n)), _ => return self.err(i, "bad call argument") } }
                let e = match (base, xs.len()) {
                    ("sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "exp" | "exp2" | "log" | "log2" | "log10" | "tanh" | "sinh" | "cosh", 1) => format!("{}({})", base, xs[0]),
                    ("atan2" | "pow" | "fmod", 2) => format!("{}({}, {})", base, xs[0], xs[1]),
                    ("cbrt", 1) => format!("(sign({0}) * pow(fabs({0}), 0.33333334f))", xs[0]),
                    _ => return self.err(i, &format!("unknown math function {}", name)),
                };
                match ret { Some(Operand::Sym(r, _)) => Ok(format!("cs_{} = (ulong)as_type<uint>({});", r, e)), _ => Ok(String::new()) }
            }
            "bfe" => {
                need(4)?;
                let t = ty()?;
                if t != Ty::U32 { return self.err(i, "only bfe.u32 is supported"); }
                let (x, p, l) = (self.val(&a[1], t)?, self.val(&a[2], Ty::U32)?, self.val(&a[3], Ty::U32)?);
                self.set(&a[0], t, &format!("((({p} & 0xffu) >= 32u || ({l} & 0xffu) == 0u) ? 0u : (({x} >> ({p} & 0xffu)) & ((({l} & 0xffu) >= 32u) ? 0xffffffffu : ((1u << ({l} & 0xffu)) - 1u))))"))
            }
            _ => self.err(i, "unsupported instruction"),
        }
    }

    fn atom(&self, i: &Inst, mods: &[&str], space: Space) -> R<String> {
        let a = &i.args;
        let t = mods.iter().filter_map(|m| Ty::parse(m)).next().ok_or("atom without type")?;
        let aop = *mods.iter().find(|m| matches!(**m, "add" | "exch" | "cas" | "min" | "max" | "and" | "or" | "xor" | "inc" | "dec")).ok_or("unknown atom op")?;
        let nargs = match aop { "cas" => 4, "inc" | "dec" => 2, _ => 3 };
        if a.len() < nargs { return self.err(i, "too few operands"); }
        let ad = self.addr(&a[1])?;
        let v = if nargs >= 3 { self.val(&a[2], t)? } else { String::new() };
        let c = if aop == "cas" { self.val(&a[3], t)? } else { String::new() };
        let shared = space == Space::Shared;
        let (asp, base) = if shared { ("threadgroup", "SHP + (cm_a & 0xFFFFFFFFul)".to_string()) } else { ("device", "H + cm_a".to_string()) };
        let mt = mslty(t);
        // value computed from old value `cm_o` and operand `cm_x` (cas: compare `cm_x`, new `cm_n`)
        let newv = |o: &str, x: &str| -> String {
            match (aop, t) {
                ("add", Ty::F32) => format!("({o} + {x})"), ("add", Ty::F64) => format!("f64_add({o}, {x})"), ("add", _) => format!("({o} + {x})"),
                ("min", Ty::F32) => format!("fmin({o}, {x})"), ("max", Ty::F32) => format!("fmax({o}, {x})"),
                ("min", Ty::F64) => format!("f64_min({o}, {x})"), ("max", Ty::F64) => format!("f64_max({o}, {x})"),
                ("min", _) => format!("min({o}, {x})"), ("max", _) => format!("max({o}, {x})"),
                ("and", _) => format!("({o} & {x})"), ("or", _) => format!("({o} | {x})"), ("xor", _) => format!("({o} ^ {x})"),
                ("inc", _) => format!("({o} + 1)"), ("dec", _) => format!("({o} - 1)"),
                ("cas", _) => format!("(({o} == {x}) ? cm_n : {o})"),
                _ => x.to_string(), // exch
            }
        };
        let rel = "memory_order_relaxed";
        let mut s = format!("{{ ulong cm_a = {}; ", ad);
        if t.size() == 4 && t != Ty::F32 {
            let at = if t.is_signed() { "atomic_int" } else { "atomic_uint" };
            let it = if t.is_signed() { "int" } else { "uint" };
            write!(s, "{asp} {at}* cm_p = ({asp} {at}*)({base}); {it} cm_o; ").unwrap();
            match aop {
                "add" => write!(s, "cm_o = atomic_fetch_add_explicit(cm_p, ({it}){v}, {rel});").unwrap(),
                "and" => write!(s, "cm_o = atomic_fetch_and_explicit(cm_p, ({it}){v}, {rel});").unwrap(),
                "or" => write!(s, "cm_o = atomic_fetch_or_explicit(cm_p, ({it}){v}, {rel});").unwrap(),
                "xor" => write!(s, "cm_o = atomic_fetch_xor_explicit(cm_p, ({it}){v}, {rel});").unwrap(),
                "min" => write!(s, "cm_o = atomic_fetch_min_explicit(cm_p, ({it}){v}, {rel});").unwrap(),
                "max" => write!(s, "cm_o = atomic_fetch_max_explicit(cm_p, ({it}){v}, {rel});").unwrap(),
                "inc" => write!(s, "cm_o = atomic_fetch_add_explicit(cm_p, ({it})1, {rel});").unwrap(),
                "dec" => write!(s, "cm_o = atomic_fetch_sub_explicit(cm_p, ({it})1, {rel});").unwrap(),
                "exch" => write!(s, "cm_o = atomic_exchange_explicit(cm_p, ({it}){v}, {rel});").unwrap(),
                _ => write!(s, "{it} cm_x = ({it}){v}; {it} cm_n = ({it}){c}; bool cm_ok = false; do {{ cm_o = cm_x; cm_ok = atomic_compare_exchange_weak_explicit(cm_p, &cm_o, cm_n, {rel}, {rel}); }} while (!cm_ok && cm_o == cm_x);").unwrap(),
            }
            write!(s, " {} }}", self.set(&a[0], t, "cm_o")?).unwrap();
        } else if t == Ty::F32 {
            write!(s, "{asp} atomic_uint* cm_p = ({asp} atomic_uint*)({base}); float cm_x = {v}; {} uint cm_ob = atomic_load_explicit(cm_p, {rel}); bool cm_ok = false; float cm_o; do {{ cm_o = as_type<float>(cm_ob); float cm_nv = {}; cm_ok = atomic_compare_exchange_weak_explicit(cm_p, &cm_ob, as_type<uint>(cm_nv), {rel}, {rel}); }} while (!cm_ok); {} }}",
                if aop == "cas" { format!("float cm_n = {};", c) } else { String::new() },
                newv("cm_o", "cm_x"), self.set(&a[0], t, "cm_o")?).unwrap();
        } else if t.size() == 8 {
            if shared { return self.err(i, "64-bit atomics on shared memory are not supported"); }
            // Metal has no 64-bit atomics: serialise through a spin lock hashed on the address.
            // The critical section sits inside the loop body so that SIMT lanes cannot deadlock.
            // GPU memory writes are asynchronous, so every step consumes the value returned by the
            // previous atomic (cm_t0 and cm_t1 are zero at run time): this forces them to complete in order.
            write!(s, "device atomic_uint* cm_lk = (device atomic_uint*)(H + {}ul + ((cm_a >> 3) & {}ul) * 4ul); {mt} cm_x = {v}; {} {mt} cm_o = 0; bool cm_dn = false; while (!cm_dn) {{ uint cm_z = 0u; if (atomic_compare_exchange_weak_explicit(cm_lk, &cm_z, 1u, {rel}, {rel})) {{ device atomic_uint* cm_w = (device atomic_uint*)(H + cm_a); cm_o = ({mt})((ulong)atomic_exchange_explicit(cm_w, 0u, {rel}) | ((ulong)atomic_exchange_explicit(cm_w + 1, 0u, {rel}) << 32)); ulong cm_nv = (ulong)({}); uint cm_t0 = atomic_exchange_explicit(cm_w, (uint)cm_nv, {rel}); uint cm_t1 = atomic_exchange_explicit(cm_w + 1, (uint)(cm_nv >> 32) ^ cm_t0, {rel}); atomic_exchange_explicit(cm_lk, cm_t0 | cm_t1, {rel}); cm_dn = true; }} }} {} }}",
                LOCK_BASE, LOCK_COUNT - 1,
                if aop == "cas" { format!("{mt} cm_n = {};", c) } else { String::new() },
                newv("cm_o", "cm_x"), self.set(&a[0], t, "cm_o")?).unwrap();
        } else {
            return self.err(i, "unsupported atomic width");
        }
        Ok(s)
    }
}

/// True when some load, store or atomic uses an address that derives from memory-loaded values
/// and from no parameter, symbol or stack base: a pointer fetched from memory.
fn indirect_addressing(f: &Func) -> bool {
    // per register: bit 0 = derives from a parameter / symbol, bit 1 = derives from a loaded value
    let mut t: HashMap<&str, u8> = HashMap::new();
    let taint = |o: &Operand, t: &HashMap<&str, u8>| -> u8 {
        match o { Operand::Reg(r) => *t.get(r.as_str()).unwrap_or(&0), Operand::Sym(..) => 1, _ => 0 }
    };
    loop {
        let mut changed = false;
        for s in &f.body {
            let Stmt::Inst(i) = s else { continue };
            let op = i.op[0].as_str();
            if matches!(op, "st" | "bra" | "ret" | "bar" | "call") { continue; }
            let v = if op == "ld" { if i.op.iter().any(|m| m == "param") { 1 } else { 2 } }
                else if op == "atom" { 2 }
                else { i.args.iter().skip(1).fold(0, |a, o| a | taint(o, &t)) };
            let dsts: Vec<&Operand> = match i.args.first() { Some(Operand::List(l)) => l.iter().collect(), Some(o) => vec![o], None => vec![] };
            for d in dsts {
                if let Operand::Reg(r) = d {
                    let e = t.entry(r.as_str()).or_insert(0);
                    if *e | v != *e { *e |= v; changed = true; }
                }
            }
        }
        if !changed { break; }
    }
    f.body.iter().any(|s| {
        let Stmt::Inst(i) = s else { return false };
        if !matches!(i.op[0].as_str(), "ld" | "st" | "atom") || i.op.iter().any(|m| m == "param") { return false; }
        let k = if i.op[0] == "st" { 0 } else { 1 };
        match i.args.get(k) { Some(Operand::Mem(b, _)) => taint(b, &t) == 2, _ => false }
    })
}

fn collect_syms(f: &Func) -> Vec<String> {
    fn walk(o: &Operand, out: &mut Vec<String>) {
        match o {
            Operand::Sym(n, _) => out.push(n.clone()),
            Operand::Mem(b, _) => walk(b, out),
            Operand::List(v) => v.iter().for_each(|x| walk(x, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for s in &f.body { if let Stmt::Inst(i) = s { i.args.iter().for_each(|a| walk(a, &mut out)); } }
    out
}

fn translate_func(m: &Module, f: &Func, idx: usize, heap_syms: &HashMap<String, u64>, out: &mut String) -> R<KernelInfo> {
    let (param_off, args_size) = param_layout(f);
    let used = collect_syms(f);
    let mut syms: HashMap<String, SymAddr> = HashMap::new();
    let (mut sh_size, mut lo_size) = (0u64, 0u64);
    let place = |size: &mut u64, v: &crate::ptx::Var| -> u64 {
        let al = v.align.max(1) as u64;
        let o = (*size + al - 1) / al * al;
        *size = o + v.size as u64;
        o
    };
    for v in m.vars.iter().chain(f.vars.iter()) {
        let local_to_f = f.vars.iter().any(|x| std::ptr::eq(x, v));
        if !local_to_f && !used.contains(&v.name) { continue; }
        match v.space {
            Space::Shared => { let o = place(&mut sh_size, v); syms.insert(v.name.clone(), SymAddr::Shared(o)); }
            Space::Local => { let o = place(&mut lo_size, v); syms.insert(v.name.clone(), SymAddr::Local(o)); }
            Space::Global | Space::Const => {
                let a = *heap_syms.get(&v.name).ok_or(format!("{}: global {} has no address", f.name, v.name))?;
                syms.insert(v.name.clone(), SymAddr::Heap(a));
            }
            _ => {}
        }
    }
    let labels: Vec<&String> = f.body.iter().filter_map(|s| if let Stmt::Label(l) = s { Some(l) } else { None }).collect();
    let mut regs = HashMap::new();
    for (n, t) in &f.regs { regs.insert(n.clone(), rc_of(*t)); }
    let ctx = Ctx { f, regs, param_off: param_off.clone(), syms, has_sh: sh_size > 0, has_lo: lo_size > 0 };

    let has_bar = f.body.iter().any(|s| matches!(s, Stmt::Inst(i) if i.op[0] == "bar" || i.op[0] == "barrier"));
    let msl_name = format!("cm_k{}", idx);
    writeln!(out, "// PTX entry: {}", f.name).unwrap();
    writeln!(out, "kernel void {}(device uchar* H [[buffer(0)]], constant uchar* P [[buffer(1)]], uint3 cm_tid [[thread_position_in_threadgroup]], uint3 cm_ctaid [[threadgroup_position_in_grid]]) {{", msl_name).unwrap();
    writeln!(out, "  uint3 cm_ntid = uint3(*(constant uint*)(P), *(constant uint*)(P + 4), *(constant uint*)(P + 8));").unwrap();
    writeln!(out, "  uint3 cm_nctaid = uint3(*(constant uint*)(P + 12), *(constant uint*)(P + 16), *(constant uint*)(P + 20));").unwrap();
    if sh_size > 0 {
        writeln!(out, "  CM_TG_DECL uint cm_sh[{}]; threadgroup uchar* SHP = (threadgroup uchar*)cm_sh;", (sh_size + 7) / 8 * 2).unwrap();
    }
    // The stack array is zero-initialised: with an uninitialised array the Metal compiler drops
    // stores inside the dispatch loop (it treats the first read as undefined on some path).
    if lo_size > 0 {
        writeln!(out, "  uint cm_lo[{}] = {{0u}}; thread uchar* LOP = (thread uchar*)cm_lo;", (lo_size + 7) / 8 * 2).unwrap();
    }
    let mut names: Vec<(&String, &Ty)> = f.regs.iter().map(|(n, t)| (n, t)).collect();
    names.sort_by(|a, b| a.0.cmp(b.0));
    names.dedup_by(|a, b| a.0 == b.0);
    for (n, t) in names {
        let (mt, z) = match rc_of(*t) { RC::Bool => ("bool", "false"), RC::U32 => ("uint", "0u"), RC::U64 | RC::F64 => ("ulong", "0ul"), RC::F32 => ("float", "0.0f") };
        writeln!(out, "  {} {} = {};", mt, rname(n), z).unwrap();
    }
    let mut slots: Vec<&String> = f.vars.iter().filter(|v| v.space == Space::Param).map(|v| &v.name).collect();
    slots.sort();
    slots.dedup();
    for sl in slots { writeln!(out, "  ulong cs_{} = 0ul;", sl).unwrap(); }
    writeln!(out, "  (void)cm_tid; (void)cm_ctaid; (void)cm_ntid; (void)cm_nctaid; (void)H;").unwrap();

    // Structured control flow where the graph allows it (every compiler-generated kernel so far).
    // The dispatch loop below is the fallback for irreducible graphs; with barriers it uses a
    // rendezvous so that every thread of a block meets at one barrier.
    let plan = if std::env::var("TELLUDA_DISPATCH").is_ok() { None } else { crate::cfg::plan(f).ok() };
    if let Some(plan) = plan {
        use crate::cfg::{Ev, Scope, Term, J};
        if plan.events.iter().any(|e| matches!(e, Ev::Close(_, _, true, _))) { writeln!(out, "  uint cm_br = 0u;").unwrap(); }
        let jump = |a: usize, b: usize| -> String {
            match plan.jumps[&(a, b)] { J::Fall => String::new(), J::Break => "break;".into(), J::Continue => "continue;".into(), J::Multi(id) => format!("{{ cm_br = {}u; break; }}", id) }
        };
        for e in &plan.events {
            match e {
                Ev::Open(Scope::Loop(_), id) => writeln!(out, "  while (true) {{ // L{}", id).unwrap(),
                Ev::Open(Scope::Block(_), id) => writeln!(out, "  do {{ // B{}", id).unwrap(),
                Ev::Close(s, id, unwind, parent) => {
                    match s { Scope::Loop(_) => writeln!(out, "  break; }} // L{}", id).unwrap(), Scope::Block(_) => writeln!(out, "  }} while (false); // B{}", id).unwrap() }
                    if *unwind {
                        match parent {
                            Some((ps, pid)) => writeln!(out, "  if (cm_br != 0u) {{ if (cm_br == {}u) {{ cm_br = 0u; {} }} break; }}", pid, if matches!(ps, Scope::Loop(_)) { "continue;" } else { "break;" }).unwrap(),
                            None => writeln!(out, "  if (cm_br != 0u) return;").unwrap(),
                        }
                    }
                }
                Ev::Code(b) => {
                    let bb = &plan.blocks[*b];
                    for i in &bb.insts {
                        let s = ctx.inst(i)?;
                        if s.is_empty() { continue; }
                        match &i.pred {
                            Some((p, neg)) => { ctx.rc(p)?; writeln!(out, "    if ({}{}) {{ {} }}", if *neg { "!" } else { "" }, rname(p), s).unwrap() }
                            None => writeln!(out, "    {}", s).unwrap(),
                        }
                    }
                    match &bb.term {
                        Term::Ret => writeln!(out, "    return;").unwrap(),
                        Term::Jump(t) => { let j = jump(*b, *t); if !j.is_empty() { writeln!(out, "    {}", j).unwrap(); } }
                        Term::Cond { pred, neg, t, f: fl } => {
                            ctx.rc(pred)?;
                            let (jt, jf) = (jump(*b, *t), jump(*b, *fl));
                            let n = if *neg { "!" } else { "" };
                            if !jt.is_empty() { writeln!(out, "    if ({}{}) {}", n, rname(pred), jt).unwrap(); if !jf.is_empty() { writeln!(out, "    {}", jf).unwrap(); } }
                            else if !jf.is_empty() { writeln!(out, "    if (!({}{})) {}", n, rname(pred), jf).unwrap(); }
                        }
                    }
                }
            }
        }
        writeln!(out, "}}\n").unwrap();
    } else {
    // case numbering: one case per label, plus one after every barrier
    let mut label_case: HashMap<&str, usize> = HashMap::new();
    let mut ncase = 1usize;
    for s in &f.body {
        match s {
            Stmt::Label(l) => { label_case.insert(l.as_str(), ncase); ncase += 1; }
            Stmt::Inst(i) if i.op[0] == "bar" || i.op[0] == "barrier" => ncase += 1,
            _ => {}
        }
    }
    let _ = labels;
    let ret_stmt = if has_bar { "{ cm_done = true; cm_yield = true; continue; }" } else { "return;" };
    if has_bar {
        writeln!(out, "  CM_TG_DECL atomic_uint cm_flag; atomic_store_explicit(&cm_flag, 0u, memory_order_relaxed);").unwrap();
        writeln!(out, "  threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        writeln!(out, "  uint cm_round = 1u; bool cm_done = false; bool cm_yield = false;").unwrap();
    }
    writeln!(out, "  uint pc = 0u;").unwrap();
    if has_bar { writeln!(out, "  while (true) {{ cm_yield = cm_done;\n  while (!cm_yield) {{ switch (pc) {{").unwrap(); }
    else if std::env::var("TELLUDA_COUNT").is_ok() { writeln!(out, "  while (true) {{ atomic_fetch_add_explicit((device atomic_uint*)(H + 8), 1u, memory_order_relaxed); switch (pc) {{").unwrap(); }
    else { writeln!(out, "  while (true) {{ switch (pc) {{").unwrap(); }
    writeln!(out, "  case 0u: {{").unwrap();
    let mut cur = 1usize;
    for s in &f.body {
        match s {
            Stmt::Label(l) => {
                // never fall through: the Metal compiler miscompiles a case that is entered both by
                // fall-through and by the dispatch loop (seen on AMD: the first pass loses its stores)
                writeln!(out, "    {{ pc = {}u; continue; }}", label_case[l.as_str()]).unwrap();
                writeln!(out, "  }} case {}u: {{ // {}", label_case[l.as_str()], l).unwrap();
                cur += 1;
            }
            Stmt::Inst(i) => {
                let guard = match &i.pred {
                    Some((p, neg)) => { ctx.rc(p)?; format!("if ({}{}) ", if *neg { "!" } else { "" }, rname(p)) }
                    None => String::new(),
                };
                let body = match i.op[0].as_str() {
                    "bra" => {
                        let l = match i.args.first() { Some(Operand::Sym(l, _)) => l, _ => return ctx.err(i, "bad branch target") };
                        let c = *label_case.get(l.as_str()).ok_or(format!("{}: unknown label {}", f.name, l))?;
                        format!("{{ pc = {}u; continue; }}", c)
                    }
                    "ret" | "exit" | "trap" => ret_stmt.to_string(),
                    "bar" | "barrier" => {
                        if i.pred.is_some() { return ctx.err(i, "predicated barrier is not supported"); }
                        let c = cur;
                        cur += 1;
                        writeln!(out, "    {{ pc = {}u; cm_yield = true; continue; }}\n  }} case {}u: {{", c, c).unwrap();
                        continue;
                    }
                    _ => {
                        let b = ctx.inst(i)?;
                        if b.is_empty() { continue; }
                        if guard.is_empty() { b } else { format!("{{ {} }}", b) }
                    }
                };
                writeln!(out, "    {}{}", guard, body).unwrap();
            }
        }
    }
    debug_assert!(cur <= ncase);
    writeln!(out, "    {}", ret_stmt).unwrap();
    writeln!(out, "  }} default: {}", ret_stmt).unwrap();
    if has_bar {
        writeln!(out, "  }} }}").unwrap();
        writeln!(out, "  if (!cm_done) atomic_store_explicit(&cm_flag, cm_round, memory_order_relaxed);").unwrap();
        writeln!(out, "  threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        writeln!(out, "  if (atomic_load_explicit(&cm_flag, memory_order_relaxed) < cm_round) return;").unwrap();
        writeln!(out, "  cm_round++; }}").unwrap();
    } else {
        writeln!(out, "  }} }}").unwrap();
    }
    writeln!(out, "}}\n").unwrap();
    }

    Ok(KernelInfo {
        name: f.name.clone(),
        msl_name,
        params: f.params.iter().map(|p| (param_off[&p.name], p.size)).collect(),
        args_size,
        shared_bytes: sh_size as usize,
        has_barrier: has_bar,
        has_atomics: f.body.iter().any(|s| matches!(s, Stmt::Inst(i) if i.op[0] == "atom")),
        opaque: indirect_addressing(f),
    })
}

/// Metal prelude that precedes the translated kernels.
pub fn metal_prelude() -> String {
    format!("#include <metal_stdlib>\nusing namespace metal;\n#pragma clang diagnostic ignored \"-Wunused-variable\"\n#define CM_TG_DECL threadgroup\n{}{}", SOFTFLOAT, HELPERS)
}

/// Translate every `.entry` of the module (kernel bodies only; see `metal_prelude`). `heap_syms` gives the device address
/// of each module-level `.global` / `.const` variable.
pub fn translate(m: &Module, heap_syms: &HashMap<String, u64>) -> R<(String, Vec<KernelInfo>)> {
    let mut out = String::new();
    let mut infos = Vec::new();
    for (idx, f) in m.funcs.iter().filter(|f| f.is_entry && f.defined).enumerate() {
        infos.push(translate_func(m, f, idx, heap_syms, &mut out)?);
    }
    Ok((out, infos))
}
