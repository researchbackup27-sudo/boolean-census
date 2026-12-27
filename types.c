// types.c <n> <out.bin>: one representative (smallest code) and the size of every type of Boolean function of n<=5 inputs,
// where two functions are the same type if they differ only by renaming inputs, negating inputs or negating the output.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static int n,N; static uint32_t full; static const uint32_t M[5]={0x55555555u,0x33333333u,0x0f0f0f0fu,0x00ff00ffu,0x0000ffffu};
static inline uint32_t flip(uint32_t f,int i){int s=1<<i;return ((f&M[i])<<s|((f>>s)&M[i]))&full;}
static inline uint32_t swp(uint32_t f,int i){ // swap inputs i and i+1
  int s=1<<i; uint32_t m=0; for(int r=0;r<32;r++) if((r>>i&1)&&!(r>>(i+1)&1)) m|=1u<<r;
  uint32_t t=(f^(f>>s))&m&full; return (f^t^(t<<s))&full;}
int main(int c,char**v){ if(c!=3||atoi(v[1])<1||atoi(v[1])>5){fprintf(stderr,"usage: types <n, 1 to 5> <out.bin>\n");return 1;} n=atoi(v[1]); N=1<<n; full=N==32?0xffffffffu:(1u<<N)-1; uint64_t F=1ull<<N;
  uint64_t*seen=calloc(F/64+1,8); FILE*o=fopen(v[2],"wb"); uint64_t types=0,total=0;
  int seq[200],L=0; { // adjacent swaps that visit all n! orders (Johnson-Trotter)
    int p[5],d[5]; for(int i=0;i<n;i++)p[i]=i,d[i]=-1;
    for(;;){int b=-1,bi=-1; for(int i=0;i<n;i++){int j=i+d[i]; if(j>=0&&j<n&&p[j]<p[i]&&p[i]>b)b=p[i],bi=i;} if(bi<0)break;
      int j=bi+d[bi],a=bi<j?bi:j; seq[L++]=a; int t=p[bi];p[bi]=p[j];p[j]=t;t=d[bi];d[bi]=d[j];d[j]=t; for(int i=0;i<n;i++)if(p[i]>b)d[i]=-d[i];}}
  uint32_t sm[4]; for(int i=0;i+1<n;i++){uint32_t m=0; for(int r=0;r<32;r++) if((r>>i&1)&&!(r>>(i+1)&1)) m|=1u<<r; sm[i]=m&full;}
  for(uint64_t f=0;f<F;f++){ if(seen[f>>6]>>(f&63)&1)continue; uint32_t g=(uint32_t)f,size=0;
    for(int k=0;k<=L;k++){ for(int q=0;q<N/1&&q<(1<<n);q++){ uint32_t a[2]={g,~g&full}; for(int z=0;z<2;z++){uint64_t w=1ull<<(a[z]&63); if(!(seen[a[z]>>6]&w)){seen[a[z]>>6]|=w;size++;}}
        g=flip(g,q+1<(1<<n)?__builtin_ctz(q+1):n-1);} 
      if(k<L){int i=seq[k],s=1<<i; uint32_t t=(g^(g>>s))&sm[i]; g^=t^(t<<s);} }
    uint32_t r[2]={(uint32_t)f,size}; fwrite(r,4,2,o); types++; total+=size; }
  fclose(o); printf("n=%d types=%llu functions=%llu expected=%llu\n",n,(unsigned long long)types,(unsigned long long)total,(unsigned long long)F); return 0;}
