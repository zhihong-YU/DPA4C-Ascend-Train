"""Fuse the edge weight and four table contractions on forward and adjoint paths."""
import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as tlx
from edge_rules import counts, swap, erase_dead
from source_rules import register,ops
import batch_ops as bo

ROWS=16
BACK=16

@triton.jit
def read(X,r,j,N,S:tl.constexpr,T:tl.constexpr):
    if T:
        return tl.trans(tl.load(X+j[:,None]*S+r[None,:],r[None,:]<N,other=0.))
    return tl.load(X+r[:,None]*S+j[None,:],r[:,None]<N,other=0.)

@triton.jit
def dpa4c_weight_rows(X,Y,Q,W,S,G,I,A,B,V,Z,N,H:tl.constexpr,R:tl.constexpr,
                      SX:tl.constexpr,SY:tl.constexpr,XT:tl.constexpr,YT:tl.constexpr):
    for t in range(tl.program_id(0),tl.cdiv(N,R),tl.num_programs(0)):
        r=t*R+tl.arange(0,R)
        j=tl.arange(0,H)
        idx=tl.load(I+r,r<N,other=0).to(tl.int32)
        ok=r[:,None]<N
        off=r[:,None]*H+j[None,:]
        x=read(X,r,j,N,SX,XT)
        row=tl.arange(0,R*16)
        data=tl.load(Y+t*R*16+row,t*R*16+row<N*16,other=0.)
        offset=tl.arange(0,R*128)
        val=tl.gather(data,(offset//128)*16+offset%16,axis=0)
        y=tl.reshape(tl.where(offset%128<16,val,0.),(R,128))
        q=tl.load(Q+off,ok,other=0.)
        w=tl.load(W+r,r<N,other=0.)
        a=x+y
        b=a*w[:,None]
        tl.store(A+off,a,ok)
        tl.store(B+off,b,ok)
        tl.store(V+r,tl.sum(a*q,1),r<N)
        gain=tl.load(G+idx[:,None]*H+j[None,:],ok,other=0.)
        tl.store(Z+r[:,None]*(H+4)+j[None,:],b*gain,ok)
        tile=tl.load(S+idx[:,None]*(H*4)+tl.arange(0,512)[None,:],ok,other=0.)
        for k in tl.static_range(4):
            h=tlx.extract_slice(tile,(0,k*H),(R,H),(1,1))
            tl.store(Z+r*(H+4)+H+k,tl.sum(b*h,1),r<N)


@triton.jit
def dpa4c_weight_grad(A,Q,W,S,G,I,D,E,DA,DQ,DW,N,H:tl.constexpr,R:tl.constexpr,SD:tl.constexpr):
    for t in range(tl.program_id(0),tl.cdiv(N,R),tl.num_programs(0)):
        r=t*R+tl.arange(0,R)
        j=tl.arange(0,H)
        idx=tl.load(I+r,r<N,other=0).to(tl.int32)
        ok=r[:,None]<N
        off=r[:,None]*H+j[None,:]
        d=tl.load(D+r[:,None]*SD+j[None,:],ok,other=0.)
        gain=tl.load(G+idx[:,None]*H+j[None,:],ok,other=0.)
        tile=tl.load(S+idx[:,None]*(H*4)+tl.arange(0,512)[None,:],ok,other=0.)
        v=tl.full((R,H),0.,tl.float32)
        for k in tl.static_range(4):
            h=tlx.extract_slice(tile,(0,k*H),(R,H),(1,1))
            vk=tl.load(D+r*SD+H+k,r<N,other=0.)
            v=v+h*vk[:,None]
        db=d*gain+v
        a=tl.load(A+off,ok,other=0.)
        q=tl.load(Q+off,ok,other=0.)
        w=tl.load(W+r,r<N,other=0.)
        e=tl.load(E+r,r<N,other=0.)
        tl.store(DA+off,db*w[:,None]+e[:,None]*q,ok)
        tl.store(DQ+off,a*e[:,None],ok)
        tl.store(DW+r,tl.sum(a*db,1),r<N)
def orient(t):
    if t.stride(1)==1:return t,t.stride(0),False
    if t.stride(0)==1:return t,t.stride(1),True
    return t.contiguous(),t.size(1),False


def check(key,got,ref):
    with torch._C.DisableTorchFunction(),torch.no_grad():
        for j,(u,v) in enumerate(zip(got,ref)):
            assert u.shape==v.shape and u.dtype==v.dtype and torch.equal(u,v),(key,j)
    counts[key+"_elements"]=sum(v.numel() for v in ref)


def value(x,y,q,w,s,g,i,ku,kb,kl,budget,start=None):
    if x.device.type!='npu':
        from source_rules import late
        a=x+y
        b=a*w
        return a,b,(a*q).sum(1,True),late(s,g,i,b,ku,kb,kl,budget)
    import source_gems as sg
    n,h,k,m,_,grid=sg.shape(s,i,g,q,budget)
    assert (n,h,k,m)==(1108994,128,4,128)
    assert q.is_contiguous() and x.shape==q.shape==(n,h) and y.shape==(n,16) and y.is_contiguous() and w.shape==(n,1)
    assert all(u.device==s.device and u.dtype==s.dtype and sum((r-1)*d for r,d in zip(u.shape,u.stride()))<2**31-1 for u in (x,y,q,w))
    x,sx,xt=orient(x)
    y,sy,yt=orient(y)
    a,b=torch.empty_like(q),torch.empty_like(q)
    v,z=q.new_empty((n,1)),q.new_empty((n,h+k))
    wc=w.contiguous()
    def prepare(sl):
        size=sl.stop-sl.start
        dpa4c_weight_rows[grid](x[sl],y[sl],q[sl],wc[sl],s,g,i[sl],a[sl],b[sl],v[sl],z[sl],size,h,ROWS,sx,sy,xt,yt,**sg.opts)
    if start is None:prepare(slice(0,n))
    else:
        ready=start(z,prepare)
        counts["weight_stream"]+=1
    if not counts['weight_rows']:
        from group_gems import pair
        ref=pair(x,torch.nn.functional.pad(y,(0,112)),q,w)
        check("weight_rows",(a,b,v,z),(*ref,sg.force(s,i,g,ref[1],budget)))
    counts['weight_rows']+=1
    counts['link']+=1
    counts['sf_force']+=1
    bo.hit('F1')
    if start is not None:return a,b,v,z,ready
    return a,b,v,z


def setup(ctx,inputs,output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*output[:2],*inputs[2:7])
    ctx.budget=inputs[-1]


def grad(ctx,ea,eb,ds,d):
    assert ea is eb is None and d is not None and ds is not None
    a,b,q,w,s,g,i=ctx.saved_tensors
    assert a.device.type=='npu' and not torch.is_grad_enabled()
    import source_gems as sg
    n,h,k,m,_,grid=sg.shape(s,i,g,q,ctx.budget)
    assert d.shape==(n,h+k) and ds.shape==w.shape
    assert d.device==ds.device==a.device and d.dtype==ds.dtype==a.dtype
    d=sg.row(d)
    da,dq,dw=torch.empty_like(a),torch.empty_like(q),w.new_empty((n,1))
    dpa4c_weight_grad[grid](a,q,w.contiguous(),s,g,i,d,ds.contiguous(),da,dq,dw,n,h,BACK,d.stride(0),**sg.opts)
    if not counts['weight_grad']:
        from group_gems import pair
        db=sg.force(s,i,g,b,ctx.budget,d)
        check('weight_grad',(da,dq,dw),pair(a,db,q,w,ds))
    counts['weight_grad']+=1
    counts['sf_late']+=1
    counts['link_vjp']+=1
    return da,da[:,:16],dq,dw,None,None,None,d[:,h:],b,d[:,:h],None


register("weight_rows(Tensor x, Tensor y, Tensor q, Tensor w, Tensor s, Tensor g, Tensor i, Tensor ku, Tensor kb, Tensor kl, int budget) -> (Tensor, Tensor, Tensor, Tensor)",value,setup,grad)


def lower(gm):
    graph=gm.graph
    old,=[n for n in graph.nodes if n.target==ops.late.default]
    s,g,i,b,*args=old.args
    link=b.args[0]
    assert link.target==torch.ops.fg_gc.link.default and set(b.users)=={old}
    second={n.args[1]:n for n in link.users}
    assert set(second)=={1,2} and second[1] is b
    with graph.inserting_before(link):
        merged=graph.call_function(ops.weight_rows.default,(*link.args,s,g,i,*args))
        swap(graph,[None,None,second[2],old],merged)
    erase_dead(graph,[link,b,second[2],old])
    graph.lint()
    gm.recompile()
