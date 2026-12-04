//! PTX (NVIDIA parallel thread execution assembly) parser.

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty { Pred, B8, U8, S8, B16, U16, S16, B32, U32, S32, B64, U64, S64, F16, F32, F64 }

impl Ty {
    pub fn parse(s: &str) -> Option<Ty> {
        Some(match s.trim_start_matches('.') {
            "pred" => Ty::Pred, "b8" => Ty::B8, "u8" => Ty::U8, "s8" => Ty::S8,
            "b16" => Ty::B16, "u16" => Ty::U16, "s16" => Ty::S16,
            "b32" => Ty::B32, "u32" => Ty::U32, "s32" => Ty::S32,
            "b64" => Ty::B64, "u64" => Ty::U64, "s64" => Ty::S64,
            "f16" => Ty::F16, "f32" => Ty::F32, "f64" => Ty::F64,
            _ => return None,
        })
    }
    pub fn size(self) -> usize {
        match self {
            Ty::Pred | Ty::B8 | Ty::U8 | Ty::S8 => 1,
            Ty::B16 | Ty::U16 | Ty::S16 | Ty::F16 => 2,
            Ty::B32 | Ty::U32 | Ty::S32 | Ty::F32 => 4,
            _ => 8,
        }
    }
    pub fn is_float(self) -> bool { matches!(self, Ty::F16 | Ty::F32 | Ty::F64) }
    pub fn is_signed(self) -> bool { matches!(self, Ty::S8 | Ty::S16 | Ty::S32 | Ty::S64) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space { Global, Const, Shared, Local, Param, Generic }

#[derive(Clone, Debug, PartialEq)]
pub enum Operand {
    Reg(String),
    Imm(i128),
    F32(u32),
    F64(u64),
    /// special register, e.g. ("tid", 0)
    Special(String, u8),
    Sym(String, i64),
    Mem(Box<Operand>, i64),
    List(Vec<Operand>),
}

#[derive(Clone, Debug)]
pub struct Inst {
    pub op: Vec<String>,
    pub args: Vec<Operand>,
    /// guard predicate register and whether it is negated
    pub pred: Option<(String, bool)>,
    pub line: usize,
}

#[derive(Clone, Debug)]
pub enum Stmt { Label(String), Inst(Inst) }

#[derive(Clone, Debug)]
pub struct Param { pub name: String, pub ty: Ty, pub size: usize, pub align: usize }

#[derive(Clone, Debug)]
pub struct Var {
    pub name: String,
    pub space: Space,
    pub align: usize,
    pub size: usize,
    pub init: Option<Vec<u8>>,
    pub external: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Func {
    pub name: String,
    pub is_entry: bool,
    pub params: Vec<Param>,
    pub ret: Option<Param>,
    pub regs: Vec<(String, Ty)>,
    pub vars: Vec<Var>,
    pub body: Vec<Stmt>,
    pub defined: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Module { pub vars: Vec<Var>, pub funcs: Vec<Func> }

impl Module {
    pub fn func(&self, name: &str) -> Option<&Func> { self.funcs.iter().find(|f| f.name == name && f.defined) }
}

#[derive(Clone, Debug, PartialEq)]
enum Tok { Word(String), Str(String), Punct(char), Newline }

struct Lexer { toks: Vec<(Tok, usize)>, pos: usize }

fn lex(src: &str) -> Vec<(Tok, usize)> {
    let b: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let (mut i, mut line) = (0usize, 1usize);
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '$' || c == '%';
    while i < b.len() {
        let c = b[i];
        if c == '\n' { out.push((Tok::Newline, line)); line += 1; i += 1; continue; }
        if c.is_whitespace() { i += 1; continue; }
        if c == '/' && i + 1 < b.len() && b[i + 1] == '/' { while i < b.len() && b[i] != '\n' { i += 1; } continue; }
        if c == '/' && i + 1 < b.len() && b[i + 1] == '*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == '*' && b[i + 1] == '/') { if b[i] == '\n' { line += 1; } i += 1; }
            i += 2;
            continue;
        }
        if c == '"' {
            let s = i + 1; i += 1;
            while i < b.len() && b[i] != '"' { i += 1; }
            out.push((Tok::Str(b[s..i].iter().collect()), line)); i += 1; continue;
        }
        if is_word(c) {
            let s = i;
            while i < b.len() && is_word(b[i]) { i += 1; }
            out.push((Tok::Word(b[s..i].iter().collect()), line)); continue;
        }
        out.push((Tok::Punct(c), line)); i += 1;
    }
    out
}

type R<T> = Result<T, String>;

impl Lexer {
    fn skip_nl(&mut self) { while matches!(self.toks.get(self.pos), Some((Tok::Newline, _))) { self.pos += 1; } }
    fn peek(&mut self) -> Option<&Tok> { self.skip_nl(); self.toks.get(self.pos).map(|t| &t.0) }
    fn line(&self) -> usize { self.toks.get(self.pos.min(self.toks.len().saturating_sub(1))).map(|t| t.1).unwrap_or(0) }
    fn next(&mut self) -> R<Tok> {
        self.skip_nl();
        let t = self.toks.get(self.pos).cloned().ok_or("unexpected end of PTX")?;
        self.pos += 1;
        Ok(t.0)
    }
    fn word(&mut self) -> R<String> {
        match self.next()? { Tok::Word(w) => Ok(w), t => Err(format!("line {}: expected word, got {:?}", self.line(), t)) }
    }
    fn expect(&mut self, c: char) -> R<()> {
        match self.next()? { Tok::Punct(p) if p == c => Ok(()), t => Err(format!("line {}: expected '{}', got {:?}", self.line(), c, t)) }
    }
    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(&Tok::Punct(c)) { self.pos += 1; true } else { false }
    }
    fn peek_word(&mut self) -> Option<String> { match self.peek() { Some(Tok::Word(w)) => Some(w.clone()), _ => None } }
    fn skip_line(&mut self) {
        while let Some((t, _)) = self.toks.get(self.pos) { self.pos += 1; if *t == Tok::Newline { break; } }
    }
    fn skip_stmt(&mut self) {
        while let Some((t, _)) = self.toks.get(self.pos) { self.pos += 1; if *t == Tok::Punct(';') { break; } }
    }
}

pub fn parse_int(w: &str) -> Option<i128> {
    let w = w.trim_end_matches('U');
    if let Some(h) = w.strip_prefix("0x").or_else(|| w.strip_prefix("0X")) { return i128::from_str_radix(h, 16).ok(); }
    if w.len() > 1 && w.starts_with('0') && w.chars().all(|c| c.is_digit(8)) { return i128::from_str_radix(w, 8).ok(); }
    w.parse::<i128>().ok()
}

fn parse_number(w: &str, neg: bool) -> R<Operand> {
    if (w.starts_with("0f") || w.starts_with("0F")) && w.len() == 10 {
        let v = u32::from_str_radix(&w[2..], 16).map_err(|e| e.to_string())?;
        return Ok(Operand::F32(if neg { v ^ 0x8000_0000 } else { v }));
    }
    if (w.starts_with("0d") || w.starts_with("0D")) && w.len() == 18 {
        let v = u64::from_str_radix(&w[2..], 16).map_err(|e| e.to_string())?;
        return Ok(Operand::F64(if neg { v ^ (1 << 63) } else { v }));
    }
    if let Some(v) = parse_int(w) { return Ok(Operand::Imm(if neg { -v } else { v })); }
    if let Ok(f) = w.parse::<f64>() { return Ok(Operand::F64((if neg { -f } else { f }).to_bits())); }
    Err(format!("bad number '{}'", w))
}

const SPECIALS: &[&str] = &["%tid", "%ntid", "%ctaid", "%nctaid", "%gridid", "%warpid", "%nwarpid", "%smid", "%nsmid", "%lanemask_eq", "%clock", "%clock64"];

fn parse_operand(lx: &mut Lexer) -> R<Operand> {
    if lx.eat('[') {
        let base = parse_operand(lx)?;
        let mut off = 0i64;
        if lx.eat('+') {
            let neg = lx.eat('-');
            let w = lx.word()?;
            let v = parse_int(&w).ok_or(format!("bad offset {}", w))? as i64;
            off = if neg { -v } else { v };
        } else if lx.eat('-') {
            let w = lx.word()?;
            off = -(parse_int(&w).ok_or(format!("bad offset {}", w))? as i64);
        }
        lx.expect(']')?;
        return Ok(match base { Operand::Sym(n, o) => Operand::Mem(Box::new(Operand::Sym(n, 0)), o + off), b => Operand::Mem(Box::new(b), off) });
    }
    if lx.eat('{') || lx.eat('(') {
        let mut v = Vec::new();
        loop {
            if lx.eat('}') || lx.eat(')') { break; }
            v.push(parse_operand(lx)?);
            lx.eat(',');
        }
        return Ok(Operand::List(v));
    }
    let neg = lx.eat('-');
    let w = lx.word()?;
    if w.starts_with('%') {
        let (base, comp) = match w.rfind('.') { Some(i) => (&w[..i], &w[i + 1..]), None => (w.as_str(), "") };
        if SPECIALS.contains(&base) || SPECIALS.contains(&w.as_str()) {
            let c = match comp { "y" => 1, "z" => 2, _ => 0 };
            let b = if SPECIALS.contains(&w.as_str()) { w.as_str() } else { base };
            return Ok(Operand::Special(b[1..].to_string(), c));
        }
        return Ok(Operand::Reg(w));
    }
    if w.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) { return parse_number(&w, neg); }
    let mut off = 0i64;
    if lx.eat('+') {
        let w2 = lx.word()?;
        off = parse_int(&w2).ok_or(format!("bad symbol offset {}", w2))? as i64;
    }
    Ok(Operand::Sym(w, off))
}

/// `.align N`? `.ty` name (`[N]`)? ; returns (name, ty, size, align)
fn parse_decl(lx: &mut Lexer) -> R<(String, Ty, usize, usize)> {
    let mut align = 0usize;
    let mut w = lx.word()?;
    loop {
        if w == ".align" { let a = lx.word()?; align = parse_int(&a).ok_or("bad align")? as usize; w = lx.word()?; }
        else if w == ".ptr" || w == ".global" || w == ".const" || w == ".shared" || w == ".local" || w == ".texref" { w = lx.word()?; }
        else { break; }
    }
    let ty = Ty::parse(&w).ok_or(format!("line {}: expected type, got {}", lx.line(), w))?;
    if lx.peek_word().as_deref() == Some(".ptr") {
        lx.word()?;
        while matches!(lx.peek_word().as_deref(), Some(".global") | Some(".const") | Some(".shared") | Some(".local") | Some(".align")) {
            if lx.word()? == ".align" { lx.word()?; }
        }
    }
    let name = lx.word()?;
    let mut size = ty.size();
    while lx.eat('[') {
        if lx.eat(']') { size = 0; continue; }
        let n = lx.word()?;
        size *= parse_int(&n).ok_or("bad array size")? as usize;
        lx.expect(']')?;
    }
    if align == 0 { align = ty.size(); }
    Ok((name, ty, size, align))
}

fn parse_params(lx: &mut Lexer) -> R<Vec<Param>> {
    let mut out = Vec::new();
    lx.expect('(')?;
    loop {
        if lx.eat(')') { break; }
        let w = lx.word()?;
        if w != ".param" && w != ".reg" { return Err(format!("line {}: expected .param, got {}", lx.line(), w)); }
        let (name, ty, size, align) = parse_decl(lx)?;
        out.push(Param { name, ty, size, align });
        lx.eat(',');
    }
    Ok(out)
}

fn parse_var(lx: &mut Lexer, space: Space, external: bool) -> R<Var> {
    let (name, ty, size, align) = parse_decl(lx)?;
    let mut init = None;
    if lx.eat('=') {
        let mut bytes = Vec::new();
        let put = |op: &Operand, bytes: &mut Vec<u8>| -> R<()> {
            match (op, ty) {
                (Operand::Imm(v), _) => bytes.extend_from_slice(&(*v as u64).to_le_bytes()[..ty.size()]),
                (Operand::F32(v), Ty::F32) => bytes.extend_from_slice(&v.to_le_bytes()),
                (Operand::F64(v), Ty::F64) => bytes.extend_from_slice(&v.to_le_bytes()),
                (Operand::F32(v), Ty::F64) => bytes.extend_from_slice(&(f32::from_bits(*v) as f64).to_bits().to_le_bytes()),
                (Operand::F64(v), Ty::F32) => bytes.extend_from_slice(&(f64::from_bits(*v) as f32).to_bits().to_le_bytes()),
                (o, _) => return Err(format!("unsupported initialiser {:?} for {}", o, name)),
            }
            Ok(())
        };
        match parse_operand(lx)? {
            Operand::List(v) => { for o in &v { put(o, &mut bytes)?; } }
            o => put(&o, &mut bytes)?,
        }
        bytes.resize(size.max(bytes.len()), 0);
        init = Some(bytes);
    }
    lx.expect(';')?;
    Ok(Var { name, space, align, size, init, external })
}

fn parse_body(lx: &mut Lexer, f: &mut Func) -> R<()> {
    loop {
        let line = lx.line();
        match lx.peek().cloned() {
            None => return Err("unterminated function body".into()),
            Some(Tok::Punct('}')) => { lx.pos += 1; return Ok(()); }
            Some(Tok::Punct('{')) => { lx.pos += 1; parse_body(lx, f)?; continue; }
            Some(Tok::Punct('@')) | Some(Tok::Word(_)) => {}
            Some(t) => return Err(format!("line {}: unexpected {:?}", line, t)),
        }
        let mut pred = None;
        if lx.eat('@') {
            let neg = lx.eat('!');
            pred = Some((lx.word()?, neg));
        }
        let w = lx.word()?;
        match w.as_str() {
            ".loc" | ".file" | ".pragma" | ".section" => { lx.skip_line(); continue; }
            ".reg" => {
                let ty = Ty::parse(&lx.word()?).ok_or(format!("line {}: bad .reg type", line))?;
                loop {
                    let name = lx.word()?;
                    if lx.eat('<') {
                        let n = parse_int(&lx.word()?).ok_or("bad reg count")? as usize;
                        lx.expect('>')?;
                        for i in 0..=n { f.regs.push((format!("{}{}", name, i), ty)); }
                    } else { f.regs.push((name, ty)); }
                    if !lx.eat(',') { break; }
                }
                lx.expect(';')?;
                continue;
            }
            ".local" => { let v = parse_var(lx, Space::Local, false)?; f.vars.push(v); continue; }
            ".shared" => { let v = parse_var(lx, Space::Shared, false)?; f.vars.push(v); continue; }
            ".global" => { let v = parse_var(lx, Space::Global, false)?; f.vars.push(v); continue; }
            ".const" => { let v = parse_var(lx, Space::Const, false)?; f.vars.push(v); continue; }
            ".param" => {
                // call-sequence parameter slot: modelled as a local scratch variable
                let (name, _ty, size, align) = parse_decl(lx)?;
                lx.expect(';')?;
                f.vars.push(Var { name, space: Space::Param, align, size, init: None, external: false });
                continue;
            }
            _ => {}
        }
        if lx.eat(':') { f.body.push(Stmt::Label(w)); continue; }
        let op: Vec<String> = w.split('.').map(|s| s.to_string()).collect();
        let mut args = Vec::new();
        loop {
            if lx.eat(';') { break; }
            args.push(parse_operand(lx)?);
            lx.eat(',');
        }
        f.body.push(Stmt::Inst(Inst { op, args, pred, line }));
    }
}

pub fn parse(src: &str) -> R<Module> {
    let mut lx = Lexer { toks: lex(src), pos: 0 };
    let mut m = Module::default();
    let mut external = false;
    while lx.peek().is_some() {
        let w = match lx.next()? { Tok::Word(w) => w, t => return Err(format!("line {}: unexpected {:?}", lx.line(), t)) };
        match w.as_str() {
            ".version" | ".target" | ".address_size" | ".file" | ".loc" | ".section" | ".maxntid" | ".reqntid" | ".minnctapersm" | ".maxnreg" | ".noreturn" | ".pragma" | ".b8" | ".b16" | ".b32" | ".b64" => lx.skip_line(),
            ".visible" | ".weak" | ".common" => {}
            ".extern" => external = true,
            ".global" => { let v = parse_var(&mut lx, Space::Global, external)?; m.vars.push(v); external = false; }
            ".const" => { let v = parse_var(&mut lx, Space::Const, external)?; m.vars.push(v); external = false; }
            ".shared" => { let v = parse_var(&mut lx, Space::Shared, external)?; m.vars.push(v); external = false; }
            ".tex" | ".texref" | ".samplerref" | ".surfref" => lx.skip_stmt(),
            ".entry" | ".func" => {
                let mut f = Func { is_entry: w == ".entry", ..Default::default() };
                if !f.is_entry && lx.peek() == Some(&Tok::Punct('(')) { f.ret = parse_params(&mut lx)?.into_iter().next(); }
                f.name = lx.word()?;
                if lx.peek() == Some(&Tok::Punct('(')) { f.params = parse_params(&mut lx)?; }
                loop {
                    match lx.peek().cloned() {
                        Some(Tok::Punct(';')) => { lx.pos += 1; break; }
                        Some(Tok::Punct('{')) => { lx.pos += 1; f.defined = true; parse_body(&mut lx, &mut f)?; break; }
                        Some(Tok::Word(_)) => lx.skip_line(), // .maxntid etc.
                        t => return Err(format!("line {}: unexpected {:?} after function header", lx.line(), t)),
                    }
                }
                external = false;
                if let Some(old) = m.funcs.iter_mut().find(|g| g.name == f.name) { if f.defined { *old = f; } } else { m.funcs.push(f); }
            }
            _ => return Err(format!("line {}: unsupported top-level directive '{}'", lx.line(), w)),
        }
    }
    Ok(m)
}

/// Byte offsets of the kernel parameters in the launch-argument block.
pub fn param_layout(f: &Func) -> (HashMap<String, usize>, usize) {
    let mut off = 0usize;
    let mut map = HashMap::new();
    for p in &f.params {
        let a = p.align.max(1);
        off = (off + a - 1) / a * a;
        map.insert(p.name.clone(), off);
        off += p.size;
    }
    (map, (off + 7) / 8 * 8)
}
