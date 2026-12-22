from math_mode import hfword

"""Index whole contiguous 1D UB blocks for small unaligned products."""
import triton
import torch
import triton.language as tl
@triton.jit
def lane_read(P,t,C,L:tl.constexpr):
    return tl.load(tl.make_block_ptr(base=P,shape=(C*L,),strides=(1,),offsets=(t*L,),block_shape=(L,),order=(0,)))
@triton.jit
def dpa4c_pick(A,B,I,J,Y,N,M:tl.constexpr,K:tl.constexpr,W:tl.constexpr,R:tl.constexpr,L:tl.constexpr,TA:tl.constexpr,TB:tl.constexpr):
    i0=lane_read(I,0,1,L)
    j0=lane_read(J,0,1,L)
    for t in range(tl.program_id(0),N//R,tl.num_programs(0)):
        a=hfword(lane_read(A,t,N//R,R*M*K))
        b=hfword(lane_read(B,t,N//R,R*K*W))
        z=tl.full((L,),0.,tl.float32)
        for k in tl.static_range(K):
            ia=i0+k*(M if TA else 1)
            ib=j0+k*(1 if TB else W)
            z=z+tl.gather(a,ia,axis=0)*tl.gather(b,ib,axis=0)
        ptr=tl.make_block_ptr(base=Y,shape=(N*M*W,),strides=(1,),offsets=(t*L,),block_shape=(L,),order=(0,))
        tl.store(ptr,z)
def plan(device,m,k,w,ta,tb,r):
    length=r*m*w
    assert 77824%r==0 and r*m*k%8==0 and r*k*w%8==0
    i=torch.arange(length,dtype=torch.int32).remainder(r*m*w)[None,:]
    s=i//(m*w)
    a=i//w%m
    b=i%w
    h=0
    ai=s*(m*k)+(h*m+a if ta else a*k+h)
    bi=s*(k*w)+(b*k+h if tb else h*w+b)
    assert ai.max()+(k-1)*(m if ta else 1)<r*m*k and bi.max()+(k-1)*(1 if tb else w)<r*k*w
    return ai.contiguous().to(device),bi.contiguous().to(device),length

# Shape-only index maps. No data, weights or previous activations are retained.
INDEX={}
TILES={
    (5,2,10):(False,True,16),(5,2,4):(False,False,32),(2,4,5):(True,False,64),
    (4,5,2):(False,False,128),(4,2,5):(False,True,32),(5,4,2):(True,False,64),
    (16,7,1):(False,False,32),(14,7,1):(False,False,32),
    (10,5,2):(False,False,32),(10,2,5):(False,True,16),
    (56,5,2):(False,False,8),(56,2,5):(False,True,8),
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
        i,j,l=INDEX[tag]
        y=a.new_empty((n,m,w))
        dpa4c_pick[(min(cores,n//r),)](aa,bb,i,j,y,n,m,k,w,r,l,ta,tb,num_stages=1,enable_fp_fusion=False)
    if record:
        key='pick_'+str(tag[1:])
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
