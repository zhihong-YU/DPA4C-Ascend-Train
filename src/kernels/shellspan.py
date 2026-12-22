"""Fuse two live column gathers with the angular force adjoint."""
import torch
import triton
import triton.language as tl
from edge_rules import counts
from pool_gems import cores

TILE=32


@triton.jit
def dpa4c_angular_span(A,B,W,G,H,S,X,Y,Z,N,J,K,R:tl.constexpr):
    j=tl.arange(0,128*R)
    row=tl.where(j<95*R,j//95,0)
    ia=tl.load(J+j%95).to(tl.int32)
    ib=tl.load(K+j%95).to(tl.int32)
    posa=row*16+tl.where((ia>=0)&(ia<16),ia,0)
    posb=row*16+tl.where((ib>=0)&(ib<16),ib,0)
    for t in range(tl.program_id(0),tl.cdiv(N,R),tl.num_programs(0)):
        lo=t*R
        k=lo+tl.arange(0,R)
        v=lo*16+tl.arange(0,R*16)
        p=lo*95+j
        ok=(p<N*95)&(j<R*95)
        a=tl.load(A+p,ok,other=0.)
        b=tl.load(B+p,ok,other=0.)
        w=tl.gather(tl.load(W+k,k<N,other=0.),row,axis=0)
        ds=tl.gather(tl.load(S+k,k<N,other=0.),row,axis=0)
        ga=tl.gather(tl.load(G+v,v<N*16,other=0.),posa,axis=0)
        gb=tl.gather(tl.load(H+v,v<N*16,other=0.),posb,axis=0)
        tl.store(Y+p,ga,ok)
        tl.store(Z+p,gb,ok)
        tl.store(X+p,ds*(a*b)+w*(ga*a+gb*b),ok)


def joint(t,a,b,w,budget,g,h,ds,j,k):
    import gp_gems
    gp_gems.check(a,b,w,budget)
    n=a.shape[0]
    assert n==1108994 and a.shape==b.shape==t.shape==(n,95)
    assert g.shape==(n,16) and h.shape==(n,16) and ds.shape==w.shape==(n,1)
    assert all(v.device==a.device and v.dtype==torch.float32 for v in (t,g,h,ds))
    assert all(v.is_contiguous() for v in (a,b,w,j,k))
    assert j.shape==k.shape==(95,) and j.device==k.device==a.device and j.dtype==k.dtype==torch.long
    x,y,z=[torch.empty_like(a) for _ in range(3)]
    g,h,ds=g.contiguous(),h.contiguous(),ds.contiguous()
    dpa4c_angular_span[(cores,)](a,b,w,g,h,ds,x,y,z,n,j,k,TILE,num_stages=1,enable_fp_fusion=False)
    if not counts["fused_span"]:
        with torch._C.DisableTorchFunction():
            u=g.T.contiguous().index_select(0,j).T.contiguous()
            v=h.T.contiguous().index_select(0,k).T.contiguous()
            expected=gp_gems.chain(t,a,b,w,budget,(u,v,ds),True)
            for q,r in zip((x,y,z),(expected[0],u,v)):
                assert torch.equal(q,r)
            counts["span_verified"]=3*x.numel()
    counts["fused_span"]+=1
    return x,None,None,None,t,y,z,ds
