from math_mode import hfword

"""Index whole contiguous 1D UB blocks for small unaligned products."""
import triton
import torch
import triton.language as tl
@triton.jit
def lane_read(P,t,C,L:tl.constexpr):
    return tl.load(tl.make_block_ptr(base=P,shape=(C*L,),strides=(1,),offsets=(t*L,),block_shape=(L,),order=(0,)))
@triton.jit
def dpa4c_reducepick(A,B,I,J,Y,N,M:tl.constexpr,K:tl.constexpr,W:tl.constexpr,R:tl.constexpr,H:tl.constexpr,L:tl.constexpr):
    if K==H:
        ia=lane_read(I,0,1,L)
        ib=lane_read(J,0,1,L)
    else:
        off=tl.arange(0,L)
        idx=tl.arange(0,L//H)
        ia=tl.load(I+off)
        ib=tl.load(J+off)
    for t in range(tl.program_id(0),N//R,tl.num_programs(0)):
        a=hfword(lane_read(A,t,N//R,R*M*K))
        b=hfword(lane_read(B,t,N//R,R*K*W))
        e=tl.gather(a,ia,axis=0)*tl.gather(b,ib,axis=0)
        if K<H:
            e=tl.where(off%H<K,e,0.)
        z=tl.sum(tl.reshape(e,(L//H,H)),axis=1)
        if K==H:
            ptr=tl.make_block_ptr(base=Y,shape=(N*M*W,),strides=(1,),offsets=(t*(R*M*W),),block_shape=(R*M*W,),order=(0,))
            tl.store(ptr,z)
        else:
            tl.store(Y+t*(R*M*W)+idx,z,idx<R*M*W)
def plan(device,m,k,w,ta,tb,r):
    h=max(triton.next_power_of_2(k),8)
    length=r*m*w*h if h==k else triton.next_power_of_2(r*m*w*h)
    assert 77824%r==0 and r*m*k%8==0 and r*k*w%8==0
    lane=torch.arange(length,dtype=torch.int32)
    j=lane%h%k
    i=(lane//h)%(r*m*w)
    a=i//w%m
    b=i%w
    s=i//(m*w)
    ai=s*(m*k)+(j*m+a if ta else a*k+j)
    bi=s*(k*w)+(b*k+j if tb else j*w+b)
    assert ai.max()<r*m*k and bi.max()<r*k*w
    return ai.contiguous().to(device),bi.contiguous().to(device),h,length
# Shape-only index maps. No data, weights or previous activations are retained.
INDEX={}
TILES={
    (8,16,3):(False,False,8),
    (16,16,3):(False,True,4),
    (8,8,5):(False,True,8),
    (5,10,2):(True,False,8),(2,10,5):(True,False,8),
    (7,16,1):(True,False,32),(1,16,7):(False,False,32),
    (7,14,1):(True,False,16),(1,14,7):(False,False,16),
    (16,8,3):(True,True,8),(3,8,16):(False,False,8),
}
def apply(a,b,spec,cores,record,counts):
    ta,tb,r=spec
    n,m,k=a.shape
    w=b.size(2)
    assert n==77824 and n%r==0
    tag=a.device,m,k,w,ta,tb,r
    import panelmat
    aa=panelmat.dense(a.transpose(1,2) if ta else a)
    bb=panelmat.dense(b.transpose(1,2) if tb else b)
    with torch.npu.device(a.device):
        if tag not in INDEX:
            with torch._C.DisableTorchFunction():
                INDEX[tag]=plan(a.device,m,k,w,ta,tb,r)
        i,j,h,l=INDEX[tag]
        y=a.new_empty((n,m,w))
        dpa4c_reducepick[(min(cores,n//r),)](aa,bb,i,j,y,n,m,k,w,r,h,l,num_stages=1,enable_fp_fusion=False)
    if record:
        key='red_'+str(tag[1:])
        counts[key]+=1
        if counts[key]==1:
            with torch.no_grad(),torch._C.DisableTorchFunction():
                x,z=a.detach().cpu().double(),b.detach().cpu().double()
                x,z=map(__import__("math_mode").ref_hf,(x,z));gold=torch.bmm(x,z)
                err=(gold-y.detach().cpu().double()).abs()
                tol=torch.bmm(x.abs(),z.abs())*2e-5+2e-7
                assert bool((err<=tol).all()),(key,float(err.max()),float(gold.abs().max()))
                counts['checked_'+key]=int(err.numel())
                counts['max_'+key]=float(err.max())
    return y
