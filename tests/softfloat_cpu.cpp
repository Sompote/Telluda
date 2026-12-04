// CPU check of softfloat64.h against hardware IEEE doubles.
#include "../shaders/softfloat64.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cfenv>
#include <random>
static double D(u64 x){ double d; memcpy(&d,&x,8); return d; }
static u64 U(double d){ u64 x; memcpy(&x,&d,8); return x; }
static u32 UF(float f){ u32 x; memcpy(&x,&f,4); return x; }
static bool same(u64 a, u64 b){ return a==b || (f64_isnan(a)&&f64_isnan(b)); }
static std::mt19937_64 rng(12345);
static u64 rnd(){
    static const u64 sp[]={0,SF_SIGN,0x7FF0000000000000ull,0xFFF0000000000000ull,SF_NAN,1,0x000FFFFFFFFFFFFFull,
        0x0010000000000000ull,0x7FEFFFFFFFFFFFFFull,0x3FF0000000000000ull,0xBFF0000000000000ull,0x3FE0000000000000ull,0x4340000000000000ull};
    u64 r=rng(); int m=r%10;
    if(m==0) return sp[rng()%13];
    if(m<=3){ // close exponents -> cancellation
        u64 e=1023+(rng()%8)-4; return (rng()&SF_SIGN)|(e<<52)|(rng()&SF_FRAC&((rng()%4)?~0ull:~0xFFFFFFull)); }
    if(m==4){ u64 e=rng()%4; return (rng()&SF_SIGN)|(e<<52)|(rng()&SF_FRAC); }      // subnormal range
    if(m==5){ u64 e=2043+rng()%4; return (rng()&SF_SIGN)|(e<<52)|(rng()&SF_FRAC); }  // near overflow
    if(m==6){ u64 e=1023+(rng()%120)-60; return (rng()&SF_SIGN)|(e<<52)|(rng()&SF_FRAC); }
    return rng();
}
int main(){
    long N=20000000, bad[16]={0};
    const char* nm[]={"add","sub","mul","div","sqrt","fma","lt","le","eq","to_i64","to_f32","from_i64","from_u64","from_f32","round","to_u64"};
    for(long i=0;i<N;i++){
        u64 a=rnd(), b=rnd(), c=rnd();
        double x=D(a), y=D(b), z=D(c);
        if(!same(f64_add(a,b),U(x+y))) { if(!bad[0]++) printf("add %016llx %016llx got %016llx want %016llx\n",a,b,f64_add(a,b),U(x+y)); }
        if(!same(f64_sub(a,b),U(x-y))) { if(!bad[1]++) printf("sub %016llx %016llx got %016llx want %016llx\n",a,b,f64_sub(a,b),U(x-y)); }
        if(!same(f64_mul(a,b),U(x*y))) { if(!bad[2]++) printf("mul %016llx %016llx got %016llx want %016llx\n",a,b,f64_mul(a,b),U(x*y)); }
        if(!same(f64_div(a,b),U(x/y))) { if(!bad[3]++) printf("div %016llx %016llx got %016llx want %016llx\n",a,b,f64_div(a,b),U(x/y)); }
        if(!same(f64_sqrt(a),U(sqrt(x)))) { if(!bad[4]++) printf("sqrt %016llx got %016llx want %016llx\n",a,f64_sqrt(a),U(sqrt(x))); }
        if(!same(f64_fma(a,b,c),U(fma(x,y,z)))) { if(!bad[5]++) printf("fma %016llx %016llx %016llx got %016llx want %016llx\n",a,b,c,f64_fma(a,b,c),U(fma(x,y,z))); }
        if(f64_lt(a,b)!=(x<y)) bad[6]++;
        if(f64_le(a,b)!=(x<=y)) bad[7]++;
        if(f64_eq(a,b)!=(x==y)) bad[8]++;
        if(std::isfinite(x) && fabs(x)<9.2e18){
            if(f64_to_i64(a,1)!=(long long)x) { if(!bad[9]++) printf("to_i64 rz %016llx\n",a); }
            if(f64_to_i64(a,0)!=llrint(x)) { if(!bad[9]++) printf("to_i64 rn %016llx\n",a); }
            if(f64_to_i64(a,2)!=(long long)floor(x)) bad[9]++;
            if(f64_to_i64(a,3)!=(long long)ceil(x)) bad[9]++;
            if(x>=0 && f64_to_u64(a,1)!=(unsigned long long)x) bad[15]++;
        }
        if(f64_to_f32bits(a)!=UF((float)x) && !(std::isnan(x))) { if(!bad[10]++) printf("to_f32 %016llx got %08x want %08x\n",a,f64_to_f32bits(a),UF((float)x)); }
        if(f64_from_i64((i64)a)!=U((double)(long long)a)) bad[11]++;
        if(f64_from_u64(a)!=U((double)(unsigned long long)a)) bad[12]++;
        float f; u32 fb=(u32)a; memcpy(&f,&fb,4);
        if(!same(f64_from_f32bits(fb),U((double)f))) { if(!bad[13]++) printf("from_f32 %08x\n",fb); }
        if(!same(f64_round_int(a,0),U(nearbyint(x)))||!same(f64_round_int(a,1),U(trunc(x)))||!same(f64_round_int(a,2),U(floor(x)))||!same(f64_round_int(a,3),U(ceil(x)))) { if(!bad[14]++) printf("round %016llx\n",a); }
    }
    long tot=0; for(int k=0;k<16;k++){ printf("%-9s mismatches %ld / %ld\n",nm[k],bad[k],N); tot+=bad[k]; }
    return tot!=0;
}
