// softfp_tests.cpp - src/gpu/softfp.h on the host: every E2M1 and E4M3 code to f16, and f32 to both formats against a
// search of the nearest code (all codes, all midpoints and their neighbours, random values). No GPU.
#include "src/gpu/softfp.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
using namespace fp4::softfp;
static double f16v(uint32_t h){int e=(h>>10)&31,m=h&1023;double v=e==31?(m?NAN:INFINITY):e?ldexp(1024+m,e-25):ldexp(m,-24);return h>>15?-v:v;}
static double dec(int c,int mb,int eb,int bias){int n=mb+eb;int m=c&((1<<mb)-1),e=(c>>mb)&((1<<eb)-1);double v=e?ldexp((1<<mb)+m,e-bias-mb):ldexp(m,1-bias-mb);return (c>>n)&1?-v:v;}
int main(){long bad=0,n=0;
 for(uint32_t c=0;c<65536;c++){uint32_t r=e2m1x2_to_f16x2(c);for(int k=0;k<2;k++){double a=f16v((r>>(16*k))&0xffff),b=dec((c>>(4*k))&15,1,2,1);n++;if(a!=b||std::signbit(a)!=std::signbit(b))bad++;}
  r=e4m3x2_to_f16x2(c);for(int k=0;k<2;k++){int by=(c>>(8*k))&255;double a=f16v((r>>(16*k))&0xffff),b=dec(by,3,4,7);n++;if((by&127)==127?!std::isnan(a):(a!=b||std::signbit(a)!=std::signbit(b)))bad++;}}
 // The word forms against the pair forms: every code at every place, random words; every scale but the NaN codes
 {uint64_t s=1;for(long i=0;i<2000000;i++){s=s*6364136223846793005ull+1442695040888963407ull;uint32_t c=i<65536?(uint32_t)i*0x10001u:(uint32_t)(s>>32),o[4];e2m1x8_to_f16x8(c,o);
   for(int p=0;p<4;p++){n++;if(o[p]!=e2m1x2_to_f16x2(c>>(8*p)))bad++;}}
  for(uint32_t c=0;c<65536;c++){if((c&127)==127||((c>>8)&127)==127)continue;uint32_t r=e4m3x2_to_f16x2(c),q=e4m3x2_to_f16x2_256th(c|0xa5a50000u);
   for(int k=0;k<32;k+=16){double a=f16v((r>>k)&0xffff),b=f16v((q>>k)&0xffff)*256;n++;if(a!=b||std::signbit(a)!=std::signbit(b))bad++;}}}
 auto chk=[&](float f,int mb,int eb,int bias,int maxc,uint32_t got){ // brute force nearest, ties to even code
  double v=std::min(fabs((double)f),1e6);int best=0;double bd=1e300;for(int c=0;c<=maxc;c++){double d=fabs(dec(c,mb,eb,bias)-v);if(d<bd||(d==bd&&!(c&1)))bd=d,best=c;}
  uint32_t w=best|(std::signbit(f)?1u<<(mb+eb):0);n++;if(got!=w){bad++;printf("f=%a mb=%d got %x want %x\n",f,mb,got,w);}};
 std::vector<float> t;for(int f=0;f<2;f++){int mc=f?7:0x7e,mb=f?1:3,eb=f?2:4,b=f?1:7;for(int c=0;c<mc;c++){float mid=(dec(c,mb,eb,b)+dec(c+1,mb,eb,b))/2;for(float x:{(float)dec(c,mb,eb,b),mid,nextafterf(mid,0),nextafterf(mid,1e9f)})t.push_back(x),t.push_back(-x);}}
 t.insert(t.end(),{0.f,-0.f,1e30f,-1e30f,1e-40f,448.f,464.f,465.f,480.f,6.5f,INFINITY});srand(1);for(int i=0;i<300000;i++){t.push_back(ldexpf((rand()/(float)RAND_MAX)*2-1,rand()%26-14));}
 for(float f:t){ if(std::isinf(f)){n++;if(f32_to_e4m3(f)!=0x7e)bad++;continue;} chk(f,3,4,7,0x7e,f32_to_e4m3(f));chk(f,1,2,1,7,f32_to_e2m1(f));}
 printf("softfp: %ld checks, %ld wrong\n",n,bad);return bad!=0;}
