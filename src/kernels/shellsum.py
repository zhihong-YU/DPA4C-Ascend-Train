"""Fuse the angular force product and l=1,2,3 reductions. Current IDs must match both maps."""
import torch
import triton
import operator
import triton.language as tl
from angle95 import read225
from gp_rules import register,ops
from edge_rules import counts
from pool_gems import cores
from xf2_plane import same
BLOCK=16

@triton.jit
def dpa4c_shell_force(T,A,B,W,X,Y,Z,N,ST:tl.constexpr,R:tl.constexpr):
    src=tl.arange(0,R*128)
    a=tl.arange(0,R*16)
    b=tl.arange(0,R*8)
    c=tl.arange(0,R)
    grp=tl.where(src<95*R,src//95,0)
    unpack=tl.where(src%128<95,(src//128)*95+src%128,95*R)
    for t in range(tl.program_id(0),tl.cdiv(N,R),tl.num_programs(0)):
        lo=t*R
        pos=lo*95+src
        ok=(src<95*R)&(pos<N*95)
        i=lo+c
        left=tl.load(A+pos,ok,other=0.)
        right=tl.load(B+pos,ok,other=0.)
        val=read225(T,lo,src,N,ST,R)
        w=tl.gather(tl.load(W+i,i<N,other=0.),grp,axis=0)
        q=tl.gather(val*(left*right),unpack,axis=0)
        tl.store(Z+i,tl.sum(tl.reshape(q,(R,128)),1),i<N)
        first=(val*w)*left
        raw=(val*w)*right
        big=tl.arange(0,R*64)
        idx=(big//64)*95+big%64
        u=tl.sum(tl.reshape(tl.gather(first,idx,axis=0),(R*4,16)),1)
        v=tl.sum(tl.reshape(tl.gather(first,idx+48,axis=0),(R*8,8)),1)
        outs=a%16
        u1=tl.gather(u,(a//16)*4+(outs+3)%4,axis=0)
        v1=tl.gather(v,(a//16)*8+(outs+4)%8,axis=0)
        tail=tl.gather(first,(a//16)*95+88+((outs+5)%7),axis=0)
        answer=tl.where(outs<4,tl.where(outs==0,0.,u1),tl.where(outs<9,v1,tail))
        tl.store(X+lo*16+a,answer,lo*16+a<N*16)
        ia=(a//16)*95+a%16
        ib=(b//8)*95+b%8+48
        h=tl.gather(raw,ia,axis=0)+tl.gather(raw,ia+16,axis=0)+tl.gather(raw,ia+32,axis=0)
        w2=tl.gather(raw,ib,axis=0)
        for j in tl.static_range(1,5):w2=w2+tl.gather(raw,ib+j*8,axis=0)
        f=tl.gather(raw,c*95+88,axis=0)
        for k in tl.static_range(89,95):f=f+tl.gather(raw,c*95+k,axis=0)
        y=h+tl.where(a%16<8,tl.gather(w2,(a//16)*8+a%8,axis=0),0.)
        y=y+tl.where(a%16==0,tl.gather(f,a//16,axis=0),0.)
        tl.store(Y+lo*16+a,y,lo*16+a<N*16)

SCHEMA="shell_force(Tensor t, Tensor a, Tensor b, Tensor w, Tensor kt, Tensor ka, Tensor kb, Tensor ks, int budget, Tensor j, Tensor k) -> (Tensor,Tensor,Tensor)"
index_map={}
def guard(i,h):
    assert i.ndim==1 and len(i)==95 and i.dtype==torch.long and i.is_contiguous()
    key=(h,i.device)
    if key not in index_map:
        ids=[c if h==128 else d*d+q for d,width in ((1,16),(2,8),(3,1)) for q in range(2*d+1) for c in range(width)]
        index_map[key]=torch.tensor(ids,dtype=torch.long,device=i.device)
    if not same(i,index_map[key]):raise ValueError('angular shell index changed')

def calc(t,a,b,w,kt,ka,kb,ks,budget,j,k):
    import gp_gems
    n=a.shape[0]
    def reference(left,right,z):
        return tuple(p.new_zeros((1,1)).expand(h,n).index_add(0,i,p.T).T for p,h,i in [(left,16,j),(right,128,k)])+(z,)
    if t.device.type!='npu':
        return reference(t*w*a,t*w*b,(t*(a*b)).sum(1,True))
    gp_gems.check(a,b,w,budget)
    assert t.device==w.device==j.device==k.device and t.dtype==torch.float32 and t.shape==a.shape==(1108994,95)
    assert t.stride(1)==1 and t.stride(0) in (95,225)
    guard(j,16);guard(k,128)
    y=tuple(t.new_empty((n,h))for h in (16,16,1))
    dpa4c_shell_force[(cores,)](t,a,b,w,*y,n,t.stride(0),BLOCK,num_stages=1,enable_fp_fusion=False)
    if not counts['shell_force']:
        with torch.no_grad(),torch._C.DisableTorchFunction():
            z=reference(*gp_gems.chain(t,a,b,w,budget))
            assert not torch.count_nonzero(z[1][:,16:]).item()
            z=(z[0],z[1][:,:16],z[2])
            for ix,(v,p) in enumerate(zip(y,z)):
                dif=float(((v-p).norm()/p.norm().clamp_min(1e-20)).cpu())
                assert dif<2e-6,(ix,dif)
                counts['shell_err_'+str(ix)]=dif
    counts['shell_force']+=1
    return y
def setup(ctx,inputs,output):
    ctx.save_for_backward(*inputs[:4],*inputs[-2:])
    ctx.budget=inputs[8]
def grad(ctx,ga,gb,ds):
    import gp_gems
    t,a,b,w,j,k=ctx.saved_tensors
    assert not torch.is_grad_enabled()
    from shellspan import joint
    return (*joint(t,a,b,w,ctx.budget,ga,gb,ds,j,k),None,None,None)
register(SCHEMA,calc,setup,grad)
def lower(gm):
    graph=gm.graph
    at=torch.ops.aten
    node,=[q for q in graph.nodes if q.target==ops.force.default]
    items={q.args[1]:q for q in node.users}
    assert set(items)=={0,1,2} and all(q.target==operator.getitem for q in items.values())
    ex=[]
    for k,h in enumerate([16,128]):
        p=items[k]
        rev,=p.users
        zero,add=sorted(rev.users,key=lambda q:q.target==at.index_add.default)
        assert rev.target==at.permute.default and list(rev.args[1])==[1,0]
        assert zero.target==at.new_zeros.default and add.target==at.index_add.default
        expand,=zero.users
        assert expand.target==at.expand.default and list(expand.args[1])==[h,1108994]
        base,dim,index,value=add.args
        assert base is expand and dim==0 and value is rev and not add.kwargs
        out,=add.users
        assert out.target==at.permute.default and list(out.args[1])==[1,0]
        ex.append(index)
        out.replace_all_uses_with(p)
        for n in (out,add,expand,zero,rev):graph.erase_node(n)
    node.target=ops.shell_force.default
    node.args=(*node.args,*ex)
    graph.lint();gm.recompile()
