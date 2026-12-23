"""Undirected radial jets for force training, with independent directed radius pullbacks.

Only an edge and its live reverse share radial work. Distinct edges in repeated frames
remain separate. The derivative of a directed input radius is never averaged with
its reverse. No activations or trainable values are reused across optimizer steps.
"""
import operator
import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as tlx
import numpy as np
from gateptr import load_2d, store_2d
from pool_gems import cores, torch_device_fn
from edge_rules import counts
from gp_gems import opts
import batch_ops as bo
import rollcheck
import radwaves
import waveops

ROWS = 8
BACK = 8
_plan = None


@triton.jit
def dpa4c_jet_pairs(R, A, B, V, BAD, P, TILE: tl.constexpr):
    flag = tl.full((TILE,), 0, tl.int32)
    for k in range(tl.program_id(0), tl.cdiv(P, TILE), tl.num_programs(0)):
        j = k * TILE + tl.arange(0, TILE)
        a = tl.load(A + j, j < P, other=0)
        b = tl.load(B + j, j < P, other=0)
        ra = tl.load(R + a, j < P, other=0.)
        rb = tl.load(R + b, j < P, other=0.)
        flag = tl.where((ra != rb) | (ra < 0.) | (ra > 1.e10), 1, flag)
        tl.store(V + j, ra, j < P)
    tl.store(BAD + tl.program_id(0), tl.max(flag, 0))


def radius_pairs(r, edge):
    global _plan
    from xf2_plane import same

    n = r.shape[0]
    assert r.is_contiguous() and r.shape == (n, 1) and r.dtype == torch.float32
    assert n % 2 == 0 and edge.shape == (2, n) and edge.device == r.device
    assert edge.is_contiguous() and edge.dtype == torch.int64 and n < 2**21
    if _plan is None:
        # Build a permutation of the directed edge list, excluding the two guards.
        from radial_plan import reverse_plan

        left, right, inverse = reverse_plan(edge.detach().cpu().numpy())
        _plan = (edge.detach().clone(), *(torch.from_numpy(a).to(r.device)
                                         for a in (left, right, inverse)))
        counts['jet_directed'] = n
        counts['jet_pairs'] = len(left)
    ref, left, right, inverse = _plan
    if not same(edge, ref):
        raise ValueError('The topology changed during fixed-shape graph training')
    p = left.numel()
    rp = r.new_empty((p,1))
    bad = left.new_empty((48,))
    dpa4c_jet_pairs[(48,)](r, left, right, rp, bad, p, 1024, **opts)
    if not rollcheck.watch(bad, 'jet_reverse_radius'):
        raise ValueError('Reverse edges have different radii')
    counts['jet_checked'] += 1
    return rp, left, right, inverse


@triton.jit
def dpa4c_jet_curvature(R, F, D2, P, TILE: tl.constexpr):
    j = tl.arange(0,16)
    f = tl.load(F + j)
    for k in range(tl.program_id(0), tl.cdiv(P,TILE), tl.num_programs(0)):
        i = k*TILE + tl.arange(0,TILE)
        r = tl.load(R+i, i<P, other=0.)
        z = r[:,None]*f[None,:]
        w = tl.where(z==0.,1.,z)
        a = tl.where(z==0.,1.,tl.sin(z)/w)
        b = (tl.cos(z)-a)/w
        t = z*z
        h = tl.where(tl.abs(z)<1.e-3, -1./3.+t*(0.1-t/168.), -a-2.*b/w)
        d = h*f[None,:]*f[None,:]*f[None,:]
        tl.store(D2+i[:,None]*16+j[None,:],d,i[:,None]<P)


@triton.jit
def dpa4c_jet_gate(X, DX, XX, Y, DY, YY, P, H:tl.constexpr, R:tl.constexpr):
    for k in range(tl.program_id(0),tl.cdiv(P,R),tl.num_programs(0)):
        cells = load_2d(X,P,k*R,R,2*H,2*H)
        a = tlx.extract_slice(cells,(0,0),(R,H),(1,1))
        b = tlx.extract_slice(cells,(0,H),(R,H),(1,1))
        cells = load_2d(DX,P,k*R,R,2*H,2*H)
        u = tlx.extract_slice(cells,(0,0),(R,H),(1,1))
        v = tlx.extract_slice(cells,(0,H),(R,H),(1,1))
        cells = load_2d(XX,P,k*R,R,2*H,2*H)
        aa = tlx.extract_slice(cells,(0,0),(R,H),(1,1))
        bb = tlx.extract_slice(cells,(0,H),(R,H),(1,1))
        s = 1./(1.+tl.exp2(-a*1.4426950408889634))
        g = s*a
        ds = (1.-s)*s
        dg = s+a*ds
        gg = ds*(2.+a*(1.-2.*s))
        store_2d(Y,g*b,P,k*R,R,H,H)
        store_2d(DY,g*v+(dg*u)*b,P,k*R,R,H,H)
        store_2d(YY,g*bb+2.*(dg*u)*v+(dg*aa+gg*(u*u))*b,P,k*R,R,H,H)


@triton.jit
def dpa4c_jet_vjp(X, DX, U, V, J, K, P, H:tl.constexpr, R:tl.constexpr):
    for k in range(tl.program_id(0),tl.cdiv(P,R),tl.num_programs(0)):
        cells = load_2d(X,P,k*R,R,2*H,2*H)
        a = tlx.extract_slice(cells,(0,0),(R,H),(1,1))
        b = tlx.extract_slice(cells,(0,H),(R,H),(1,1))
        cells = load_2d(DX,P,k*R,R,2*H,2*H)
        u = tlx.extract_slice(cells,(0,0),(R,H),(1,1))
        v = tlx.extract_slice(cells,(0,H),(R,H),(1,1))
        d = load_2d(U,P,k*R,R,H,H)
        e = load_2d(V,P,k*R,R,H,H)
        s = 1./(1.+tl.exp2(-a*1.4426950408889634))
        g = a*s
        ds = (1.-s)*s
        dg = s+a*ds
        gg = ds*(2.+a*(1.-2.*s))
        store_2d(J,(d*b+e*v)*dg+(e*b)*(gg*u),P,k*R,R,H,2*H)
        store_2d(J+H,d*g+e*(dg*u),P,k*R,R,H,2*H)
        store_2d(K,(e*b)*dg,P,k*R,R,H,2*H)
        store_2d(K+H,e*g,P,k*R,R,H,2*H)


@triton.jit
def dpa4c_jet_expand(Z, D, I, X, Y, N, H:tl.constexpr, R:tl.constexpr):
    block = tl.arange(0,R*H)
    take = (block//H)*136+block%H
    col = tl.arange(0,136)[None,:]
    for k in range(tl.program_id(0),tl.cdiv(N,R),tl.num_programs(0)):
        r = k*R+tl.arange(0,R)
        i = tl.load(I+r,r<N,other=0)
        a = i[:,None]*H+col
        ok = (r[:,None]<N) & (col<H)
        z = tl.load(Z+a,ok,other=0.)
        d = tl.load(D+a,ok,other=0.)
        ptr = k*(R*H)+block
        tl.store(X+ptr,tl.gather(tl.reshape(z,(R*136,)),take,axis=0),ptr<N*H)
        tl.store(Y+ptr,tl.gather(tl.reshape(d,(R*136,)),take,axis=0),ptr<N*H)


@triton.jit
def dpa4c_jet_contract(G, D, Z1, Z2, A, B, X, Y, W, P, H:tl.constexpr, R:tl.constexpr):
    for k in range(tl.program_id(0),tl.cdiv(P,R),tl.num_programs(0)):
        p = k*R+tl.arange(0,R)
        ok = p<P
        a = tl.load(A+p,ok,other=0)
        b = tl.load(B+p,ok,other=0)
        col = tl.arange(0,136)[None,:]
        ix = p[:,None]*H+col
        good = ok[:,None] & (col<H)
        l = a[:,None]*H+col
        r = b[:,None]*H+col
        g0 = tl.load(G+l,good,other=0.)
        g1 = tl.load(G+r,good,other=0.)
        d0 = tl.load(D+l,good,other=0.)
        d1 = tl.load(D+r,good,other=0.)
        z1 = tl.load(Z1+ix,good,other=0.)
        z2 = tl.load(Z2+ix,good,other=0.)
        tl.store(X+ix,g0+g1,good)
        tl.store(Y+ix,d0+d1,good)
        tl.store(W+a,tl.sum(z1*g0+z2*d0,1),ok)
        tl.store(W+b,tl.sum(z1*g1+z2*d1,1),ok)


def row_gates(x,dx,xx):
    p = len(x)
    y = x.new_empty((3,p,384))
    dpa4c_jet_gate[(cores,)](x,dx,xx,y[0],y[1],y[2],p,384,ROWS,**opts)
    return y


def expand_weight(w):
    # Always pad each half separately to preserve the SiLU gating order.
    assert w.shape == (16,688)
    return torch.nn.functional.pad(w.reshape(16,2,344),(0,40)).view(16,768)


def crop_weight(g):
    return g.view(16,2,384)[:,:,:344].reshape(16,688)


def expand_coeff(c):
    assert c.shape==(344,132)
    return torch.nn.functional.pad(c,(0,0,0,40))


def jets(rp,f,w,c):
    w = expand_weight(w)
    c = expand_coeff(c)
    p = len(rp)
    y, k = radwaves.run(rp,f)
    d2 = torch.empty_like(y)
    dpa4c_jet_curvature[(cores,)](rp,f,d2,p,64,**opts)
    inputs = torch.cat((y,k,d2),dim=0)
    x = torch.mm(inputs,w).view(3,p,768)
    gates = row_gates(x[0],x[1],x[2])
    z = torch.mm(gates.view(3*p,384),c.t().contiguous().t()).view(3,p,132)
    return inputs[:2*p],x[:2],gates[:2],z


"""Run the small output-weight adjoint alongside the independent gate VJP."""
_jstream = {}



@triton.jit
def dpa4c_jet_dual_basis(A,R,F,Y,P,T:tl.constexpr):
    j=tl.arange(0,16)
    f=tl.load(F+j)
    for k in range(tl.program_id(0),tl.cdiv(P,T),tl.num_programs(0)):
        i=k*T+tl.arange(0,T)
        r=tl.load(R+i,i<P,other=0.)
        v=r[:,None]*f[None,:]
        a=i[:,None]*16+j[None,:]
        b=i[:,None]*32+j[None,:]
        mask=i[:,None]<P
        x=tl.load(A+a,mask,other=0.)
        dx=tl.load(A+P*16+a,mask,other=0.)
        tl.store(Y+b,x,mask)
        tl.store(Y+b+16,tl.cos(v),mask)
        tl.store(Y+P*32+b,dx,mask)
        tl.store(Y+P*32+b+16,-f[None,:]*tl.sin(v),mask)


def weight_frequency(a,j,w,rp,f):
    # For each frequency the derivative can be contracted with the incoming
    # weight gradient before the final sum over the expansion channels.
    # No N_edges x 16 gradient writeback or activation derivative GEMM.
    p=len(rp)
    basis=a.new_empty((2*p,32))
    dpa4c_jet_dual_basis[(cores,)](a,rp,f,basis,p,64,**opts)
    both=torch.mm(j.t(),basis).t().contiguous()
    dw=both[:16]
    df=(both[16:]*w).sum(dim=1).view_as(f)
    if not counts['jet_weight_frequency']:
        da=torch.mm(j,w.t())
        _,ref=waveops.pull(rp,f,da[:p],da[p:],False)
        waveops.validate(rp,f,da[:p],da[p:],False,(None,ref),radwaves.partials)
        report('freq_pull',df,ref)
        report('weight_pull',dw,torch.mm(j.t(),a).t())
    counts['jet_weight_frequency']+=1
    return df,dw


def reverse(a,x,gate,w,c,pair,rp=None,f=None):
    w = expand_weight(w)
    c = expand_coeff(c)
    p=x.shape[1]
    v=torch.mm(pair,c.t()).view(2,p,384)
    cur=torch.npu.current_stream()
    if x.device not in _jstream:
        _jstream[x.device]=torch.npu.Stream(device=x.device)
    lane=_jstream[x.device]
    assert lane!=cur
    j=a.new_empty((2*p,768))
    dc=c.new_empty(c.shape)
    lane.wait_stream(cur)
    with torch.npu.stream(lane):
        torch.mm(gate.reshape(2*p,384).t(),pair,out=dc)
    dpa4c_jet_vjp[(cores,)](x[0],x[1],v[0],v[1],j[:p],j[p:],p,384,BACK,**opts)
    cur.wait_stream(lane)
    if rp is not None:
        df,dw=weight_frequency(a,j,w,rp,f)
        return df,crop_weight(dw),dc[:344]
    da=torch.mm(j,w.t())
    dw=torch.mm(j.t(),a).t().contiguous()
    return da,crop_weight(dw),dc[:344]


class Jet(torch.autograd.Function):
    @staticmethod
    def forward(ctx,r,f,edge,w,c):
        assert w.shape==(16,688) and c.shape==(344,132) and f.numel()==16
        assert all(v.dtype==torch.float32 and v.device==r.device for v in (f,w,c))
        assert r.device.type=='npu' and not torch.is_grad_enabled()
        with torch_device_fn.device(r.device):
            rp,left,right,inv = radius_pairs(r,edge)
            a,x,g,z = jets(rp,f,w,c)
            y = r.new_empty((len(r),132))
            k = torch.empty_like(y)
            dpa4c_jet_expand[(cores,)](z[0],z[1],inv,y,k,len(r),132,32,**opts)
            ctx.save_for_backward(rp,f,w,c,left,right,a,x,g,z[1],z[2])
            if not counts['jet_forward']:
                global sample
                sample=(rp,f,w,c,z,a,x,g,r,y,k,inv)
        bo.hit('F5')
        counts['jet_forward'] += 1
        return y,k

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,u,v):
        rp,f,w,c,left,right,a,x,g,first,second = ctx.saved_tensors
        p = len(rp)
        assert u.shape==v.shape==(p*2,132)
        with torch_device_fn.device(rp.device):
            dr = rp.new_empty((p*2,1))
            packed = rp.new_empty((p*2,132))
            dpa4c_jet_contract[(cores,)](u.contiguous(),v.contiguous(),first,second,left,right,
                                         packed[:p],packed[p:],dr,p,132,8,**opts)
            df,dw,dc = reverse(a,x,g,w,c,packed,rp,f)
            if not counts['jet_reverse']:
                check_contract(u,v,first,second,left,right,packed,dr)
        counts['jet_reverse']+=1
        return dr,df,None,dw,dc


from gp_rules import register as _register

_producers = {}
_ticket = None


def start_jet(r, f, edge, w, c):
    """Run the complete independent radial subgraph while preparing angular tables."""
    global _ticket
    assert _ticket is None
    if rollcheck.active is None:
        return run_jet(r, f, edge, w, c)
    cur = torch.npu.current_stream()
    if r.device not in _producers:
        _producers[r.device] = torch.npu.Stream(device=r.device)
    aux = _producers[r.device]
    assert cur != aux
    aux.wait_stream(cur)
    with torch.npu.stream(aux):
        ready = run_jet(r, f, edge, w, c)
        complete = torch.npu.Event()
        complete.record(aux)
    _ticket = (complete, cur, ready, (r, f, edge, w, c))
    counts['jet_async'] += 1
    return ready


def finish_jet(z):
    global _ticket
    if _ticket is not None:
        complete, cur, ready, inputs = _ticket
        assert torch.npu.current_stream() == cur and z.data_ptr() == ready[0].data_ptr()
        cur.wait_event(complete)
        for v in ready:
            v.record_stream(cur)
        counts['jet_join'] += 1
        _ticket = None


def early_radial(g, op):
    dependencies = set()
    def collect(node):
        if node.op == 'placeholder' or node in dependencies:
            return
        dependencies.add(node)
        for x in node.all_input_nodes:
            collect(x)
    collect(op)
    anchor = next(n for n in g.nodes if n.op != 'placeholder')
    assert anchor not in dependencies
    for node in list(g.nodes):
        if node in dependencies:
            anchor.prepend(node)


@torch.no_grad()
def run_jet(r,f,edge,w,c):
    from types import SimpleNamespace
    stash=[]
    y,dy=Jet.forward(SimpleNamespace(save_for_backward=lambda *t:stash.extend(t)),r,f,edge,w,c)
    return y,dy,stash[0],*stash[4:]


def save_jet(ctx, inputs, output):
    # Any changed FX graph that introduces gradients on these scheduling
    # buffers is an invalid transformation. The table op owns the five inputs.
    if any(t.requires_grad for t in inputs):
        raise RuntimeError("Radial scheduling inputs must be detached")
    ctx.mark_non_differentiable(*output)


def grad_jet(ctx, *unused):
    raise RuntimeError("Use the joint table pullback for training")


def launch_with_frames(r,f,edge,w,c,atom,length,nloc):
    import frameids
    assert not any(t.requires_grad for t in (r,f,edge,w,c,atom,length,nloc))
    outputs = start_jet(r,f,edge,w,c)
    frame,mask = frameids.generate(atom,length,nloc)
    return (*outputs,frame,mask)


_register(
    "radial_jet(Tensor r, Tensor f, Tensor edge, Tensor w, Tensor c, Tensor atom, Tensor length, Tensor nloc) -> "
    "(Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor)",
    launch_with_frames, save_jet, grad_jet,
)



# The projection and its first/second radius derivatives are launched before the
# type table is available. This join owns differentiation of both computations.
_join_lanes = {}


def run_table(s,g,a,i,w,tile,budget,r,f,edge,weight,coeff,z,k,*state):
    import source_rules
    outputs = source_rules.early(s,g,a,i,z,w,w,True,tile,budget)
    return (*outputs,k.view_as(k))


def save_table(ctx,inputs,output):
    s,g,a,i,w,ctx.tile,ctx.budget,r,f,edge,weight,coeff,z,k,rp,left,right,data,x,gate,one,two = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(s,g,i,w,output[0],z,rp,f,weight,coeff,left,right,data,x,gate,one,two)


def pull_table(ctx,d,e,u,b,l,v):
    import source_gems as sg
    import source_rules
    import paired_vjp
    from types import SimpleNamespace

    assert all(t is not None for t in (d,e,u,b,l,v))
    assert not torch.is_grad_enabled()
    s,g,i,w,q,z,*state = ctx.saved_tensors
    y,t = source_rules.split(g,z,w,True)
    cur = torch.npu.current_stream()
    if s.device not in _join_lanes:
        _join_lanes[s.device]=torch.npu.Stream(device=s.device)
    lane = _join_lanes[s.device]
    assert cur!=lane
    rp,f,weight,coeff,left,right,a,x,gate,first,second=state
    p=len(rp)
    dr=rp.new_empty((p*2,1))
    packed=rp.new_empty((p*2,132))
    weight = expand_weight(weight)
    coeff = expand_coeff(coeff)
    dy=rp.new_empty((2,p,384))
    dc=torch.empty_like(coeff,memory_format=torch.contiguous_format)
    def start(dz):
        assert dz.shape==v.shape==packed.shape
        dpa4c_jet_contract[(cores,)](dz.contiguous(),v.contiguous(),first,second,left,right,
                                     packed[:p],packed[p:],dr,p,132,24,**opts)
        if not counts['jet_reverse']:
            check_contract(dz,v,first,second,left,right,packed,dr)
        lane.wait_stream(cur)
        with torch.npu.stream(lane):
            torch.mm(packed,coeff.t(),out=dy.view(2*p,384))
            torch.mm(gate.reshape(2*p,384).t(),packed,out=dc)

    ds,dg,da,dz,dv,dw = sg.backward(
        s,i,g,y,t,w,q,d,e,u,b,l,ctx.budget,ctx.tile,True,pending=start)
    assert dv is None
    cur.wait_stream(lane)
    if not counts['jet_reverse']:
        assert torch.equal(dy.view(2*p,384),torch.mm(packed,coeff.t()))
        assert torch.equal(dc,torch.mm(gate.reshape(2*p,384).t(),packed))
    da0=rp.new_empty((2*p,768))
    dpa4c_jet_vjp[(cores,)](x[0],x[1],dy[0],dy[1],da0[:p],da0[p:],p,384,BACK,**opts)
    df,dweight=weight_frequency(a,da0,weight,rp,f)
    derivatives=(dr,df,None,crop_weight(dweight),dc[:344])
    counts['jet_reverse']+=1

    counts['jet_parallel_reverse']+=1
    counts['sf_adjoint']+=1
    paired_vjp.COUNTS['source']=paired_vjp.COUNTS.get('source',0)+1
    return (ds,dg,da,None,dw,None,None,*derivatives,*(None for _ in range(10)))


_register(
    "jet_table(Tensor s, Tensor g, Tensor a, Tensor i, Tensor w, int tile, int budget, "
    "Tensor r, Tensor f, Tensor edge, Tensor weight, Tensor coeff, Tensor z, Tensor k, "
    "Tensor rp, Tensor left, Tensor right, Tensor data, Tensor x, Tensor gate, Tensor one, "
    "Tensor two) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
    run_table, save_table, pull_table,
)



@triton.jit
def dpa4c_jet_dot(A,B,D,U,V,Y,N,H:tl.constexpr,R:tl.constexpr,REV:tl.constexpr):
    if REV:
        col = tl.arange(0,R*H)
        ix = tl.arange(0,R)
        for k in range(tl.program_id(0),tl.cdiv(N,R),tl.num_programs(0)):
            ptr = k*(R*H)+col
            live = ptr < N*H
            row = k*R+ix
            a = tl.load(A+ptr,live,other=0.)
            b = tl.load(B+ptr,live,other=0.)
            scale = tl.load(D+row,row<N,other=0.)
            d = tl.gather(scale,col//H,axis=0)
            tl.store(U+ptr,b*d,live)
            tl.store(V+ptr,a*d,live)
    else:
        # Read complete contiguous rows, add four zero lanes in local
        # memory, and reduce an aligned tile. No global padding is stored.
        ix = tl.arange(0,R)
        col = tl.arange(0,R*H)
        tile = tl.arange(0,R*136)
        src = tile//136*H + tile%136
        live = tile%136 < H
        index = tl.where(live,src,0)
        for k in range(tl.program_id(0),tl.cdiv(N,R),tl.num_programs(0)):
            ptr = k*(R*H)+col
            ok = ptr < N*H
            a = tl.load(A+ptr,ok,other=0.)
            b = tl.load(B+ptr,ok,other=0.)
            product = tl.gather(a*b,index,axis=0)
            valid = tl.where(live,product,0.)
            row = k*R+ix
            tl.store(Y+row,tl.sum(tl.reshape(valid,(R,136)),1),row<N)


def dot(a,b):
    assert a.is_contiguous() and b.is_contiguous() and a.shape==b.shape==(1108994,132)
    assert a.device==b.device and a.dtype==b.dtype==torch.float32
    q=a.new_empty((len(a),1))
    dpa4c_jet_dot[(cores,)](a,b,a,a,a,q,len(a),132,48,False,**opts)
    if not counts["force_dot"]:
        with torch._C.DisableTorchFunction():
            report("dot",q,(a.cpu().double()*b.cpu().double()).sum(1,True))
        counts["dot_verified"]=a.numel()
    counts["force_dot"]+=1
    return q


def save_dot(ctx,inputs,output):
    ctx.save_for_backward(*inputs)


def grad_dot(ctx,d):
    a,b=ctx.saved_tensors
    u=torch.empty_like(a)
    v=torch.empty_like(b)
    assert d.shape==(len(a),1)
    dpa4c_jet_dot[(cores,)](a,b,d.contiguous(),u,v,d,len(a),132,64,True,**opts)
    if not counts["force_dot_grad"]:
        with torch._C.DisableTorchFunction():
            for t,x in ((u,b),(v,a)):
                for y,z,g in zip(t.chunk(32),x.chunk(32),d.chunk(32)):
                    assert torch.equal(y.cpu(),z.cpu()*g.cpu())
        counts["dot_grad_verified"]=u.numel()+v.numel()
    counts["force_dot_grad"]+=1
    return u,v


_register("jet_dot(Tensor a, Tensor b) -> Tensor",dot,save_dot,grad_dot)


def lower(gm):
    g=gm.graph
    at=torch.ops.aten
    gp=torch.ops.fg_gp
    fs=torch.ops.fg_source
    def unique(t):
        node,=[v for v in g.nodes if v.target==t]
        return node
    wave=unique(torch.ops.fg_wave.both.default)
    proj=unique(gp.project_vjp.default)
    table=unique(gp.project_table.default)
    force=unique(gp.row_force.default)
    radial=unique(gp.radial.default)
    r,f=wave.args
    source=radial.args[5].args[0]
    assert source.op=='placeholder' and radial.args[1] is r
    s,b,a,i,h,c,w,tile,budget,wait=table.args
    assert not wait and h.args==(proj,1) and proj.args[0].args==(wave,0)
    assert force.args[11].args==(proj,0) and force.args[12].args==(c,)
    assert force.args[15].args[0].target==proj.args[1].target
    old={v.args[1]:v for v in force.users}
    assert set(old)=={0,1}
    mul,=old[0].users
    assert mul.target==at.mul.Tensor and mul.args[1].args==(wave,1)
    sm,=mul.users
    assert sm.target==at.sum.dim_IntList and list(sm.args[1])==[1] and sm.args[2]
    args=(r,f,source,proj.args[1],c)
    with g.inserting_before(table):
        # The second, joined op below owns the pullback for *all* five live
        # inputs. These buffers carry no extra path in the autograd engine.
        data=tuple(g.call_function(at.detach.default,(v,)) for v in args)
        frames=unique(torch.ops.fg_scan.frame_ids.default)
        assert all(t.op=="placeholder" for t in frames.args)
        jet=g.call_function(gp.radial_jet.default,(*data,*frames.args))
        aux=tuple(g.call_function(operator.getitem,(jet,j)) for j in range(10))
    table.target=gp.jet_table.default
    table.args=(s,b,a,i,w,tile,budget,*args,*aux)
    with g.inserting_after(table):
        k=g.call_function(operator.getitem,(table,5))
    with g.inserting_before(force):
        rows=g.call_function(fs.weight_rows.default,force.args[:11])
        weight=g.call_function(operator.getitem,(rows,2))
        dual=g.call_function(operator.getitem,(rows,3))
    old[1].replace_all_uses_with(weight)
    sm.target=gp.jet_dot.default
    sm.args=(dual,k)
    g.erase_node(mul)
    for n in (old[0],old[1],force,*list(proj.users),proj,*list(wave.users),wave):
        assert not n.users,n
        g.erase_node(n)
    early_radial(g,jet)
    for node in list(frames.users):
        assert node.target==operator.getitem and node.args[1] in (0,1)
        node.args=(jet,10+node.args[1])
    g.erase_node(frames)
    g.lint()
    gm.recompile()


def report(label, value, exact):
    value = value.detach().cpu().double()
    exact = exact.detach().cpu().double()
    assert value.shape == exact.shape
    delta=(value-exact)
    rel=float(delta.norm()/exact.norm().clamp_min(1.e-16))
    err=float(delta.abs().max())
    print('jet check',label,rel,err,flush=True)
    assert np.isfinite(rel) and np.isfinite(err)
    assert rel < (0.02 if torch.npu.matmul.allow_hf32 else 0.0001) or err < 1.e-7, label
    counts['jet_error_'+label]=rel


def verify(rp,f,w,c,z,a,x,g,r,y,k,inv):
    n=min(len(rp)-1,1024)
    d=rp[:n].detach().cpu().double()
    omega=f.detach().cpu().double()
    wc=w.detach().cpu().double()
    cc=c.detach().cpu().double()
    def core(radius,weights,coeff):
        t=radius*omega
        tt=t*t
        sinc=1.+tt*(-1./6.+tt*(1./120.-tt/5040.))
        safe=torch.where(t==0.,torch.ones_like(t),t)
        u=omega*torch.where(t.abs()<1.e-3,sinc,torch.sin(t)/safe)
        left,right=(u@weights).chunk(2,1)
        return (left*left.sigmoid()*right)@coeff
    from torch.func import jvp
    def dual(radius,weights,coeff):
        return jvp(lambda t:core(t,weights,coeff),(radius,),(torch.ones_like(radius),))
    def deriv(radius):
        return dual(radius,wc,cc)[1]
    value,grad=dual(d,wc,cc)
    _,curve=jvp(deriv,(d,),(torch.ones_like(d),))
    for j,(tag,ref) in enumerate(zip(('value','tangent','curvature'),(value,grad,curve))):
        report(tag,z[j,:n],ref)
    test=torch.linspace(-1.,1.,2*n*132,dtype=torch.float32).view(2*n,132)
    test=torch.sin(test*17.)
    with torch.enable_grad():
        wa=wc.clone().requires_grad_()
        ca=cc.clone().requires_grad_()
        pair=dual(d,wa,ca)
        target=torch.autograd.grad(torch.cat(pair),(wa,ca),test.double())
    p=len(rp)
    da,dw,dc=reverse(torch.cat((a[:n],a[p:p+n])),x[:,:n].contiguous(),
                     g[:,:n].contiguous(),w,c,test.to(w.device))
    report('dw',dw,target[0])
    report('dc',dc,target[1])
    assert torch.equal(r.detach().cpu(),rp.detach().cpu()[inv.cpu().long()])
    for actual,expected in ((y,z[0]),(k,z[1])):
        # Check every directed row, including both padding edges.
        small=expected.detach().cpu()
        for data,idx in zip(actual.chunk(16),inv.chunk(16)):
            assert torch.equal(data.detach().cpu(),small.index_select(0,idx.cpu().long()))
    counts['jet_expanded']=2*y.numel()
    counts['jet_jvp_reference']=n


def check_contract(u,v,first,second,left,right,packed,dr):
    p=len(left)
    n=min(2048,p)
    ref=packed[:n].cpu()
    for data,t in [(u,0),(v,p)]:
        cpu=data.detach().cpu()
        ref=cpu.index_select(0,left[:n].cpu().long())+cpu.index_select(0,right[:n].cpu().long())
        assert torch.equal(ref,packed[t:t+n].cpu())
    u,v=u.detach().cpu().double(),v.detach().cpu().double()
    for key,index in [('a',left),('b',right)]:
        ix=index[:n].cpu().long()
        expected=(u[ix]*first[:n].cpu().double()+v[ix]*second[:n].cpu().double()).sum(1)
        report('directed_'+key,dr.cpu()[ix,0],expected)
    counts['jet_directed_check']=n*2
