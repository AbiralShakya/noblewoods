"""Operands for every format from the same real-valued weights and activations, and the exact expected outputs."""
import sys, os, numpy as np
R=C=4; N=400
def quant_int(x, bits, axis=None):
    m=2**(bits-1)-1; s=np.abs(x).max(axis=axis,keepdims=axis is not None)/m; return np.clip(np.rint(x/s),-m,m).astype(int)
FP4=np.array([0,1,2,3,4,6,8,12])            # value x 2
def enc_fp4(x, s):
    v=np.abs(x)/s*2; i=np.abs(v[...,None]-FP4).argmin(-1); return (np.where(x<0,8,0)+i).astype(int), np.where(x<0,-1,1)*FP4[i]
SIG=np.array([(m if e==0 else 8+m)<<(max(e,1)-1) for e in range(16) for m in range(8)][:127],dtype=object)
SF=SIG.astype(float)
def enc_fp8(x, s):
    v=np.abs(x)/s*512; i=np.abs(v[...,None]-SF).argmin(-1); return (np.where(x<0,128,0)+i).astype(int), np.where(x<0,-1,1)*np.array(SIG[i],dtype=object)
def codes(fmt, w, a, block):
    if fmt==0: q=quant_int(w,8),quant_int(a,8); return (q[0]&255,q[0]),(q[1]&255,q[1])
    if fmt==1: q=quant_int(w,4),quant_int(a,8); return (q[0]&15,q[0]),(q[1]&255,q[1])
    if fmt==2: f=enc_fp4; top=6.0
    else: f=enc_fp8; top=448.0
    # block scale: a power of two that puts the block maximum just inside the element range (OCP MX)
    p=lambda m: 2.0**np.ceil(np.log2(m/top))
    return f(w,p(np.abs(w).max())), f(a,p(np.abs(a).max()))
def shape(a,K):
    # DATA: 'gauss' as before; 'zeros:0.5' a share of the activations is zero; 'relu:0.5' the lowest share is cut to zero and the rest is positive
    kind,_,z=os.environ.get('DATA','gauss').partition(':')
    if kind=='zeros': return np.where(np.random.default_rng(7).random(a.shape)<float(z),0.0,a)
    if kind=='relu': return np.maximum(a-np.quantile(a,float(z)),0.0)
    return a
def mesh(out, fmt, W, gem, S=1, seed=0):            # S: clocks a sum takes from one row to the next
    rng=np.random.default_rng(seed); os.makedirs(out,exist_ok=True)
    AB=4 if fmt==2 else 8; WB=4 if fmt in(1,2) else 8; DW=W if gem else WB
    K=(16 if W==13 else 32) if fmt==2 else 64                                           # rows summed by one accumulator
    w=rng.standard_normal((K,C)); a=shape(rng.standard_normal((N+60,K)),K)      # a full block, of which this mesh is the last 4 rows
    (wc,wv),(ac,av)=codes(fmt,w,a,K)
    hx=lambda vals,bits: "%x"%sum((int(v)&((1<<bits)-1))<<(i*bits) for i,v in enumerate(vals))
    top=K-R; T=N+41
    A=[[0]*R for _ in range(T)]; B=[[0]*C for _ in range(T)]; Q=[[0]*C for _ in range(T)]
    for t in range(T):
        for r in range(R):
            if t-r*S>=0: A[t][r]=ac[t-r*S][top+r]
        for c in range(C):
            if t-c>=0: B[t][c]=int(sum(int(av[t-c][k])*int(wv[k][c]) for k in range(top)))
            v=t-c-(R*S-1)
            if v>=0: Q[t][c]=int(sum(int(av[v][k])*int(wv[k][c]) for k in range(K)))
    open(out+'/a.hex','w').write("\n".join(hx(x,AB) for x in A)); open(out+'/b.hex','w').write("\n".join(hx(x,W) for x in B)); open(out+'/q.hex','w').write("\n".join(hx(x,W) for x in Q))
    # a chain hop takes two cycles and the load control one, so the last R of 2R load cycles carry rows R-1..0
    D=[];Ct=[]
    for t in range(16):
        r=min(max(2*R-1-t,0),R-1)
        D.append([int(wc[top+r][c])&((1<<WB)-1) for c in range(C)]); Ct.append([0]*C)
    # load into c1 with prop=0 while shifting: ctl bit0=load; then prop=1 computes from c1
    # chain hop = 2 cycles (c1 then d_o); control moves one row per cycle, so hold load for the whole shift
    for t in range(16): Ct[t]=[1 if t<2*R else 2]*C
    open(out+'/d.hex','w').write("\n".join(hx(x,DW) for x in D)); open(out+'/c.hex','w').write("\n".join(hx(x,8) for x in Ct))
def foot(out, S, mode, lsb, seed=1, n=3000):
    import math
    rng=np.random.default_rng(seed); os.makedirs(out,exist_ok=True); I=[];O=[]
    for t in range(n):
        s=int(np.clip(rng.standard_normal()/4,-1,1)*(2**(S-1)-1)) if t%50 else 0
        if mode: xs=int(rng.integers(4,10)*8+rng.integers(0,8)); ws=int(rng.integers(4,10)*8+rng.integers(0,8)); f=lambda c:(8+c%8)/8*2.0**(c//8-7)
        else: xs=int(127+rng.integers(-3,4)); ws=int(127+rng.integers(-3,4)); f=lambda c:2.0**(c-127)
        x=np.float32(float(s)*f(xs)*f(ws)*2.0**lsb); mag=(2.0**(S-3))*2.0**lsb*(f(xs)*f(ws))
        r=np.float32(rng.standard_normal()*mag*2); y=np.float32(x+r)
        I.append("%x"%(((s&((1<<S)-1))<<48)|(xs<<40)|(ws<<32)|int(r.view(np.uint32)))); O.append("%08x"%int(y.view(np.uint32)))
    open(out+'/i.hex','w').write("\n".join(I)); open(out+'/o.hex','w').write("\n".join(O))
if __name__=='__main__':
    k=sys.argv[1]
    if k=='mesh': mesh(sys.argv[2],*map(int,sys.argv[3:7]))
    else: foot(sys.argv[2],*map(int,sys.argv[3:6]))
