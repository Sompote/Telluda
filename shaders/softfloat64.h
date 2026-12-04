// telluda softfloat64: IEEE-754 binary64 arithmetic on 64-bit integers.
// Round-to-nearest-even only. The file is valid C++ and valid Metal Shading
// Language, so the CPU test-suite checks the code that the GPU runs.
#ifndef TELLUDA_SOFTFLOAT64_H
#define TELLUDA_SOFTFLOAT64_H

#ifdef __METAL_VERSION__
typedef ulong u64;
typedef long i64;
typedef uint u32;
typedef int i32;
#define SF_INLINE static inline
#define SF_THREAD thread
SF_INLINE u32 sf_clz64(u64 a) { return (u32)clz(a); }
SF_INLINE u32 sf_clz32(u32 a) { return clz(a); }
SF_INLINE u64 sf_mulhi(u64 a, u64 b) { return mulhi(a, b); }
#else
#include <stdint.h>
typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;
typedef int32_t i32;
#define SF_INLINE static inline
#define SF_THREAD
SF_INLINE u32 sf_clz64(u64 a) { return a ? (u32)__builtin_clzll(a) : 64u; }
SF_INLINE u32 sf_clz32(u32 a) { return a ? (u32)__builtin_clz(a) : 32u; }
SF_INLINE u64 sf_mulhi(u64 a, u64 b) { return (u64)(((unsigned __int128)a * b) >> 64); }
#endif

#define SF_NAN 0x7FF8000000000000ul
#define SF_SIGN 0x8000000000000000ul
#define SF_FRAC 0x000FFFFFFFFFFFFFul
#define SF_HID 0x0010000000000000ul

SF_INLINE bool sf_sign(u64 a) { return (a >> 63) != 0; }
SF_INLINE i32 sf_exp(u64 a) { return (i32)((a >> 52) & 0x7FF); }
SF_INLINE u64 sf_frac(u64 a) { return a & SF_FRAC; }
SF_INLINE u64 sf_pack(bool s, i32 e, u64 sig) { return ((u64)(s ? 1 : 0) << 63) + ((u64)(i64)e << 52) + sig; }
SF_INLINE bool f64_isnan(u64 a) { return (a & ~SF_SIGN) > 0x7FF0000000000000ul; }

SF_INLINE u64 sf_shr_jam(u64 a, u32 d) {
    if (d == 0) return a;
    if (d < 64) return (a >> d) | (((a << (64 - d)) != 0) ? 1ul : 0ul);
    return (a != 0) ? 1ul : 0ul;
}

// sig has its leading bit at bit 62; exp is the biased exponent minus one.
SF_INLINE u64 sf_round_pack(bool sign, i32 exp, u64 sig) {
    u32 rb = (u32)(sig & 0x3FF);
    if (exp < 0 || exp >= 0x7FD) {
        if (exp < 0) {
            sig = sf_shr_jam(sig, (u32)(-exp));
            exp = 0;
            rb = (u32)(sig & 0x3FF);
        } else if (exp > 0x7FD || sig + 0x200 >= 0x8000000000000000ul) {
            return sf_pack(sign, 0x7FF, 0);
        }
    }
    sig = (sig + 0x200) >> 10;
    if (rb == 0x200) sig &= ~1ul;
    if (sig == 0) exp = 0;
    return sf_pack(sign, exp, sig);
}

SF_INLINE u64 sf_norm_round_pack(bool sign, i32 exp, u64 sig) {
    i32 sh = (i32)sf_clz64(sig) - 1;
    exp -= sh;
    if (sh >= 10 && exp >= 0 && exp < 0x7FD) return sf_pack(sign, sig ? exp : 0, sig << (sh - 10));
    return sf_round_pack(sign, exp, sig << sh);
}

SF_INLINE u64 sf_add_mags(u64 a, u64 b, bool sz) {
    i32 ea = sf_exp(a), eb = sf_exp(b);
    u64 sa = sf_frac(a), sb = sf_frac(b), z;
    i32 d = ea - eb, ez;
    if (d == 0) {
        if (ea == 0) return a + sb;
        if (ea == 0x7FF) return (sa | sb) ? SF_NAN : a;
        ez = ea;
        z = (0x0020000000000000ul + sa + sb) << 9;
    } else {
        sa <<= 9;
        sb <<= 9;
        if (d < 0) {
            if (eb == 0x7FF) return sb ? SF_NAN : sf_pack(sz, 0x7FF, 0);
            ez = eb;
            if (ea) sa += 0x2000000000000000ul; else sa <<= 1;
            sa = sf_shr_jam(sa, (u32)(-d));
        } else {
            if (ea == 0x7FF) return sa ? SF_NAN : a;
            ez = ea;
            if (eb) sb += 0x2000000000000000ul; else sb <<= 1;
            sb = sf_shr_jam(sb, (u32)d);
        }
        z = 0x2000000000000000ul + sa + sb;
        if (z < 0x4000000000000000ul) { --ez; z <<= 1; }
    }
    return sf_round_pack(sz, ez, z);
}

SF_INLINE u64 sf_sub_mags(u64 a, u64 b, bool sz) {
    i32 ea = sf_exp(a), eb = sf_exp(b);
    u64 sa = sf_frac(a), sb = sf_frac(b), z;
    i32 d = ea - eb, ez;
    if (d == 0) {
        if (ea == 0x7FF) return SF_NAN;
        i64 sd = (i64)sa - (i64)sb;
        if (sd == 0) return 0;
        if (ea) --ea;
        if (sd < 0) { sz = !sz; sd = -sd; }
        i32 sh = (i32)sf_clz64((u64)sd) - 11;
        ez = ea - sh;
        if (ez < 0) { sh = ea; ez = 0; }
        return sf_pack(sz, ez, (u64)sd << sh);
    }
    sa <<= 10;
    sb <<= 10;
    if (d < 0) {
        sz = !sz;
        if (eb == 0x7FF) return sb ? SF_NAN : sf_pack(sz, 0x7FF, 0);
        sa += ea ? 0x4000000000000000ul : sa;
        sa = sf_shr_jam(sa, (u32)(-d));
        sb |= 0x4000000000000000ul;
        ez = eb;
        z = sb - sa;
    } else {
        if (ea == 0x7FF) return sa ? SF_NAN : a;
        sb += eb ? 0x4000000000000000ul : sb;
        sb = sf_shr_jam(sb, (u32)d);
        sa |= 0x4000000000000000ul;
        ez = ea;
        z = sa - sb;
    }
    return sf_norm_round_pack(sz, ez - 1, z);
}

SF_INLINE u64 f64_add(u64 a, u64 b) {
    bool s = sf_sign(a);
    return (s == sf_sign(b)) ? sf_add_mags(a, b, s) : sf_sub_mags(a, b, s);
}
SF_INLINE u64 f64_sub(u64 a, u64 b) {
    bool s = sf_sign(a);
    return (s == sf_sign(b)) ? sf_sub_mags(a, b, s) : sf_add_mags(a, b, s);
}
SF_INLINE u64 f64_neg(u64 a) { return a ^ SF_SIGN; }
SF_INLINE u64 f64_abs(u64 a) { return a & ~SF_SIGN; }

SF_INLINE u64 f64_mul(u64 a, u64 b) {
    bool sz = sf_sign(a) != sf_sign(b);
    i32 ea = sf_exp(a), eb = sf_exp(b);
    u64 sa = sf_frac(a), sb = sf_frac(b);
    if (ea == 0x7FF) {
        if (sa || (eb == 0x7FF && sb)) return SF_NAN;
        return (eb | (i32)(sb != 0)) ? sf_pack(sz, 0x7FF, 0) : SF_NAN;
    }
    if (eb == 0x7FF) {
        if (sb) return SF_NAN;
        return (ea | (i32)(sa != 0)) ? sf_pack(sz, 0x7FF, 0) : SF_NAN;
    }
    if (ea == 0) {
        if (sa == 0) return sf_pack(sz, 0, 0);
        i32 sh = (i32)sf_clz64(sa) - 11;
        ea = 1 - sh;
        sa <<= sh;
    }
    if (eb == 0) {
        if (sb == 0) return sf_pack(sz, 0, 0);
        i32 sh = (i32)sf_clz64(sb) - 11;
        eb = 1 - sh;
        sb <<= sh;
    }
    i32 ez = ea + eb - 0x3FF;
    sa = (sa | SF_HID) << 10;
    sb = (sb | SF_HID) << 11;
    u64 lo = sa * sb;
    u64 z = sf_mulhi(sa, sb) | ((lo != 0) ? 1ul : 0ul);
    if (z < 0x4000000000000000ul) { --ez; z <<= 1; }
    return sf_round_pack(sz, ez, z);
}

SF_INLINE u64 f64_div(u64 a, u64 b) {
    bool sz = sf_sign(a) != sf_sign(b);
    i32 ea = sf_exp(a), eb = sf_exp(b);
    u64 sa = sf_frac(a), sb = sf_frac(b);
    if (ea == 0x7FF) {
        if (sa) return SF_NAN;
        if (eb == 0x7FF) return SF_NAN;
        return sf_pack(sz, 0x7FF, 0);
    }
    if (eb == 0x7FF) return sb ? SF_NAN : sf_pack(sz, 0, 0);
    if (eb == 0) {
        if (sb == 0) return (ea | (i32)(sa != 0)) ? sf_pack(sz, 0x7FF, 0) : SF_NAN;
        i32 sh = (i32)sf_clz64(sb) - 11;
        eb = 1 - sh;
        sb <<= sh;
    }
    if (ea == 0) {
        if (sa == 0) return sf_pack(sz, 0, 0);
        i32 sh = (i32)sf_clz64(sa) - 11;
        ea = 1 - sh;
        sa <<= sh;
    }
    i32 ez = ea - eb + 0x3FE;
    sa |= SF_HID;
    sb |= SF_HID;
    if (sa < sb) { --ez; sa <<= 1; }
    u64 q = 0, rem = sa;
    for (i32 i = 0; i < 63; ++i) {
        q <<= 1;
        if (rem >= sb) { rem -= sb; q |= 1; }
        rem <<= 1;
    }
    if (rem) q |= 1;
    return sf_round_pack(sz, ez, q);
}

SF_INLINE u64 f64_sqrt(u64 a) {
    i32 ea = sf_exp(a);
    u64 sa = sf_frac(a);
    if (ea == 0x7FF) {
        if (sa) return SF_NAN;
        return sf_sign(a) ? SF_NAN : a;
    }
    if (sf_sign(a)) return (ea | (i32)(sa != 0)) ? SF_NAN : a;
    if (ea == 0) {
        if (sa == 0) return a;
        i32 sh = (i32)sf_clz64(sa) - 11;
        ea = 1 - sh;
        sa <<= sh;
    }
    i32 e = ea - 0x3FF;
    i32 ez = (e >> 1) + 0x3FE;
    sa |= SF_HID;
    if (e & 1) sa <<= 1; // radicand mantissa now 54 bits, even exponent
    u64 root = 0, rem = 0;
    for (i32 i = 0; i < 56; ++i) {
        u64 pair = (i < 27) ? ((sa >> (52 - 2 * i)) & 3ul) : 0ul;
        rem = (rem << 2) | pair;
        u64 t = (root << 2) | 1ul;
        root <<= 1;
        if (rem >= t) { rem -= t; root |= 1; }
    }
    u64 z = (root << 7) | ((rem != 0) ? 1ul : 0ul);
    return sf_round_pack(false, ez, z);
}

// ---- exact fused multiply-add: a*b + c with one rounding ----
SF_INLINE u64 f64_fma(u64 a, u64 b, u64 c) {
    bool sp = sf_sign(a) != sf_sign(b), sc = sf_sign(c);
    i32 ea = sf_exp(a), eb = sf_exp(b), ec = sf_exp(c);
    u64 ma = sf_frac(a), mb = sf_frac(b), mc = sf_frac(c);
    if (f64_isnan(a) || f64_isnan(b) || f64_isnan(c)) return SF_NAN;
    bool pinf = (ea == 0x7FF) || (eb == 0x7FF);
    bool azero = (ea == 0 && ma == 0), bzero = (eb == 0 && mb == 0);
    if (pinf) {
        if (azero || bzero) return SF_NAN;
        if (ec == 0x7FF && sc != sp) return SF_NAN;
        return sf_pack(sp, 0x7FF, 0);
    }
    if (ec == 0x7FF) return c;
    if (azero || bzero) {
        if (ec == 0 && mc == 0) return (sp == sc) ? c : 0ul;
        return c;
    }
    if (ec == 0 && mc == 0) return f64_mul(a, b);
    if (ea == 0) { i32 sh = (i32)sf_clz64(ma) - 11; ea = 1 - sh; ma <<= sh; }
    if (eb == 0) { i32 sh = (i32)sf_clz64(mb) - 11; eb = 1 - sh; mb <<= sh; }
    if (ec == 0) { i32 sh = (i32)sf_clz64(mc) - 11; ec = 1 - sh; mc <<= sh; }
    ma |= SF_HID; mb |= SF_HID; mc |= SF_HID;
    // product P = ma*mb, in [2^104, 2^106); value = P * 2^(ea+eb-2150)
    u64 ph = sf_mulhi(ma, mb), pl = ma * mb;
    i32 ep = ea + eb - 2150;
    // normalise P so the leading bit is bit 125 of (ph,pl)
    u32 psh = sf_clz64(ph) - 2; // 20 or 21
    ph = (ph << psh) | (pl >> (64 - psh));
    pl <<= psh;
    ep -= (i32)psh;
    // C with leading bit at 125: mc << 73
    u64 ch = mc << 9, cl = 0;
    i32 ecx = ec - 1075 - 73;
    // align the smaller exponent to the larger
    i32 d = ep - ecx;
    i32 ez;
    if (d >= 0) {
        ez = ep;
        u32 s = (u32)d;
        if (s >= 128) { ch = 0; cl = 1; }
        else if (s >= 64) { u64 st = (cl != 0 || (s > 64 && (ch << (128 - s)) != 0)) ? 1ul : 0ul; cl = ((s == 64) ? ch : (ch >> (s - 64))) | st; ch = 0; }
        else if (s > 0) { u64 st = ((cl << (64 - s)) != 0) ? 1ul : 0ul; cl = (cl >> s) | (ch << (64 - s)) | st; ch >>= s; }
    } else {
        ez = ecx;
        u32 s = (u32)(-d);
        if (s >= 128) { ph = 0; pl = 1; }
        else if (s >= 64) { u64 st = (pl != 0 || (s > 64 && (ph << (128 - s)) != 0)) ? 1ul : 0ul; pl = ((s == 64) ? ph : (ph >> (s - 64))) | st; ph = 0; }
        else if (s > 0) { u64 st = ((pl << (64 - s)) != 0) ? 1ul : 0ul; pl = (pl >> s) | (ph << (64 - s)) | st; ph >>= s; }
    }
    bool sz = sp;
    u64 zh, zl;
    if (sp == sc) {
        zl = pl + cl;
        zh = ph + ch + ((zl < pl) ? 1ul : 0ul);
    } else {
        bool pge = (ph > ch) || (ph == ch && pl >= cl);
        if (pge) {
            zl = pl - cl;
            zh = ph - ch - ((pl < cl) ? 1ul : 0ul);
        } else {
            zl = cl - pl;
            zh = ch - ph - ((cl < pl) ? 1ul : 0ul);
            sz = sc;
        }
        if ((zh | zl) == 0) return 0;
    }
    // normalise so the leading bit is bit 126 (bit 62 of zh)
    u32 lz = zh ? sf_clz64(zh) : 64 + sf_clz64(zl);
    if (lz == 0) {
        zl = (zl >> 1) | (zh << 63) | (zl & 1ul);
        zh >>= 1;
        ez += 1;
    } else {
        u32 s = lz - 1;
        if (s >= 64) { zh = zl << (s - 64); zl = 0; }
        else if (s > 0) { zh = (zh << s) | (zl >> (64 - s)); zl <<= s; }
        ez -= (i32)s;
    }
    u64 z = zh | ((zl != 0) ? 1ul : 0ul);
    // value = z * 2^(ez+64); round_pack wants exp with value = z * 2^(exp-1084)
    return sf_round_pack(sz, ez + 64 + 1084, z);
}

// ---- comparisons (ordered: false when either operand is NaN) ----
SF_INLINE bool f64_eq(u64 a, u64 b) {
    if (f64_isnan(a) || f64_isnan(b)) return false;
    return a == b || ((a | b) << 1) == 0;
}
SF_INLINE bool f64_lt(u64 a, u64 b) {
    if (f64_isnan(a) || f64_isnan(b)) return false;
    bool sa = sf_sign(a), sb = sf_sign(b);
    if (sa != sb) return sa && (((a | b) << 1) != 0);
    return (a != b) && (sa != (a < b));
}
SF_INLINE bool f64_le(u64 a, u64 b) {
    if (f64_isnan(a) || f64_isnan(b)) return false;
    bool sa = sf_sign(a), sb = sf_sign(b);
    if (sa != sb) return sa || (((a | b) << 1) == 0);
    return (a == b) || (sa != (a < b));
}
SF_INLINE bool f64_unord(u64 a, u64 b) { return f64_isnan(a) || f64_isnan(b); }
SF_INLINE u64 f64_min(u64 a, u64 b) {
    if (f64_isnan(a)) return b;
    if (f64_isnan(b)) return a;
    return (f64_lt(a, b) || (sf_sign(a) && !sf_sign(b))) ? a : b;
}
SF_INLINE u64 f64_max(u64 a, u64 b) {
    if (f64_isnan(a)) return b;
    if (f64_isnan(b)) return a;
    return (f64_lt(b, a) || (!sf_sign(a) && sf_sign(b))) ? a : b;
}

// ---- conversions ----
SF_INLINE u64 f64_from_i64(i64 a) {
    if (a == 0) return 0;
    if ((u64)a == SF_SIGN) return 0xC3E0000000000000ul;
    bool s = a < 0;
    return sf_norm_round_pack(s, 0x43C, (u64)(s ? -a : a));
}
SF_INLINE u64 f64_from_u64(u64 a) {
    if (a == 0) return 0;
    if (a & SF_SIGN) return sf_round_pack(false, 0x43D, sf_shr_jam(a, 1));
    return sf_norm_round_pack(false, 0x43C, a);
}
SF_INLINE u64 f64_from_i32(i32 a) { return f64_from_i64((i64)a); }
SF_INLINE u64 f64_from_u32(u32 a) { return f64_from_u64((u64)a); }

SF_INLINE u64 f64_from_f32bits(u32 a) {
    bool s = (a >> 31) != 0;
    i32 e = (i32)((a >> 23) & 0xFF);
    u64 f = a & 0x7FFFFFu;
    if (e == 0xFF) return f ? SF_NAN : sf_pack(s, 0x7FF, 0);
    if (e == 0) {
        if (f == 0) return sf_pack(s, 0, 0);
        i32 sh = (i32)sf_clz32((u32)f) - 8;
        f <<= sh;
        e = 1 - sh;
        f &= 0x7FFFFFu;
    }
    return sf_pack(s, e + 0x380, f << 29);
}
SF_INLINE u32 f64_to_f32bits(u64 a) {
    bool s = sf_sign(a);
    i32 e = sf_exp(a);
    u64 f = sf_frac(a);
    u32 sb = s ? 0x80000000u : 0u;
    if (e == 0x7FF) return f ? 0x7FC00000u : (sb | 0x7F800000u);
    u32 sig = (u32)sf_shr_jam(f, 22);
    if (!(e | (i32)sig)) return sb;
    // round-pack to f32: sig has leading bit at 30, exp is biased exponent minus one
    i32 ex = e - 0x381;
    sig |= 0x40000000u;
    u32 rb = sig & 0x7F;
    if (ex < 0 || ex >= 0xFD) {
        if (ex < 0) {
            u32 d = (u32)(-ex);
            sig = (d < 31) ? ((sig >> d) | (((sig << (32 - d)) != 0) ? 1u : 0u)) : ((sig != 0) ? 1u : 0u);
            ex = 0;
            rb = sig & 0x7F;
        } else if (ex > 0xFD || sig + 0x40 >= 0x80000000u) {
            return sb | 0x7F800000u;
        }
    }
    sig = (sig + 0x40) >> 7;
    if (rb == 0x40) sig &= ~1u;
    if (sig == 0) ex = 0;
    return sb + ((u32)ex << 23) + sig;
}

// Rounding modes: 0 nearest-even, 1 toward zero, 2 toward -inf, 3 toward +inf.
// Returns the rounded magnitude; *over is set if it does not fit in 64 bits.
SF_INLINE u64 sf_round_mag(u64 a, i32 mode, bool SF_THREAD& over) {
    bool s = sf_sign(a);
    i32 e = sf_exp(a);
    u64 sig = sf_frac(a);
    over = false;
    if (e == 0 && sig == 0) return 0;
    bool up_dir = (mode == 3 && !s) || (mode == 2 && s);
    if (e < 0x3FF) {
        if (mode == 0) return (e == 0x3FE && sig != 0) ? 1ul : 0ul;
        return up_dir ? 1ul : 0ul;
    }
    sig |= SF_HID;
    i32 sh = e - 0x433;
    if (sh >= 0) {
        if (sh > 11) { over = true; return 0xFFFFFFFFFFFFFFFFul; }
        return sig << sh;
    }
    u32 k = (u32)(-sh);
    u64 q = sig >> k, r = sig & ((1ul << k) - 1), h = 1ul << (k - 1);
    if (mode == 0) { if (r > h || (r == h && (q & 1))) ++q; }
    else if (up_dir && r) ++q;
    return q;
}
SF_INLINE i64 f64_to_i64(u64 a, i32 mode) {
    if (f64_isnan(a)) return 0;
    bool over;
    u64 m = sf_round_mag(a, mode, over);
    if (sf_sign(a)) return (over || m > SF_SIGN) ? (i64)SF_SIGN : -(i64)m;
    return (over || m > 0x7FFFFFFFFFFFFFFFul) ? (i64)0x7FFFFFFFFFFFFFFFul : (i64)m;
}
SF_INLINE u64 f64_to_u64(u64 a, i32 mode) {
    if (f64_isnan(a)) return 0;
    bool over;
    u64 m = sf_round_mag(a, mode, over);
    if (sf_sign(a)) return 0;
    return over ? 0xFFFFFFFFFFFFFFFFul : m;
}
SF_INLINE i32 f64_to_i32(u64 a, i32 mode) {
    i64 v = f64_to_i64(a, mode);
    return (v > 2147483647l) ? 2147483647 : ((v < -2147483648l) ? (i32)0x80000000 : (i32)v);
}
SF_INLINE u32 f64_to_u32(u64 a, i32 mode) {
    u64 v = f64_to_u64(a, mode);
    return (v > 0xFFFFFFFFul) ? 0xFFFFFFFFu : (u32)v;
}
// round to an integral value, staying in f64 (rint/trunc/floor/ceil)
SF_INLINE u64 f64_round_int(u64 a, i32 mode) {
    i32 e = sf_exp(a);
    if (e >= 0x433) return f64_isnan(a) ? SF_NAN : a;
    bool over;
    u64 m = sf_round_mag(a, mode, over);
    u64 r = f64_from_u64(m);
    return sf_sign(a) ? (r | SF_SIGN) : r;
}

#endif
