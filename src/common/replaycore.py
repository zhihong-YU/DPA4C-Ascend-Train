
"""Whole core capture for fixed training inputs. Fresh edge tensors, live parameter reads and fresh adjoints.
Capture after instrumented warmup only. All ordinary and replayed invocations are accounted separately.
"""
import torch
import json
from collections import Counter
import rollcheck
import bounded
from pathlib import Path

class Tape:
    def __init__(self,core,ps,inputs):
        self.core=core
        self.stream=torch.npu.Stream(device=inputs[0].device)
        self.fwd=torch.npu.NPUGraph()
        self.bwd=torch.npu.NPUGraph()
        self.live=[p for p in ps if p.requires_grad]
        self.address=[(p.data_ptr(),p.shape,p.stride()) for p in self.live]
        self.n=len(inputs)
        self.F=0
        self.B=0
        self.copies=Counter()
    def warm(self,x):
        cur=torch.npu.current_stream()
        self.stream.wait_stream(cur)
        with torch.npu.stream(self.stream),bounded.region(x[0]):
            y=self.core(*x)
        cur.wait_stream(self.stream)
        return y
    def call(self,x):
        assert self.F==self.B
        assert self.address==[(p.data_ptr(),p.shape,p.stride()) for p in self.live]
        flat=Execute.apply(self,*x,*self.live)
        return {k:flat[self.keys.index(k)] if k in self.keys else None for k in self.out}
    def feed(self,slots,actual,tag):
        assert len(slots)==len(actual)
        for a,b in zip(slots,actual):
            assert (a.shape,a.dtype,a.device)==(b.shape,b.dtype,b.device)
            assert a.data_ptr()!=b.data_ptr()
            a.copy_(b.detach(),non_blocking=True)
            self.copies[tag]+=1
    def validate(self):
        assert self.F==self.B
        return dict(forward=self.F,backward=self.B,inputs=self.n,parameters=len(self.live),
            forward_guards=[y for x,y in self.guards],backward_guards=[y for x,y in self.gradchecks],
            inputs_digest_shape=[list(a.shape) for a in self.slots],outputs=self.keys,output_seeds=self.requested,
            active_grads=len([x for x in self.deriv if x is not None]),bounds=self.bounds[1],copies=self.copies)

class Execute(torch.autograd.Function):
    @staticmethod
    def forward(ctx,t,*args):
        ctx.t=t
        ctx.set_materialize_grads(False)
        request=args[:t.n]
        first=t.F==0
        if first:
            t.slots=[x.detach().clone().requires_grad_(x.requires_grad) for x in request]
            t.need=[j for j,x in enumerate(t.slots) if x.requires_grad]
            torch.npu.synchronize()
            with bounded.region(t.slots[0]),rollcheck.region() as t.guards:
                with torch.enable_grad(),torch.npu.graph(t.fwd,stream=t.stream):
                    t.out=t.core(*t.slots)
                t.bounds=bounded.state.active
                t.fwd.replay()
            t.keys=[k for k,v in t.out.items() if torch.is_tensor(v)]
            assert all(v is None or torch.is_tensor(v) for v in t.out.values())
        else:
            assert t.need==[j for j,x in enumerate(request) if x.requires_grad]
            t.feed(t.slots,request,'inputs')
            t.fwd.replay()
            import hostinput
            hostinput.submit_next()
            # Return the two sets of live failure flags together, before consuming outputs.
            buf,pos=t.bounds
            checks=t.guards+[(buf[:pos].reshape(-1), "forward_bounds")] if pos else t.guards
            rollcheck.check(checks)
        t.F+=1
        out=tuple(t.out[k].detach() for k in t.keys)
        ctx.mark_non_differentiable(*(out[j] for j,k in enumerate(t.keys) if not t.out[k].requires_grad))
        return out
    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,*d):
        t=ctx.t
        assert t.F==t.B+1
        selected=[j for j,x in enumerate(d) if x is not None]
        assert selected
        if not t.B:
            t.requested=selected
            vals=tuple(t.out[t.keys[j]] for j in selected)
            inp=tuple(t.slots[j]for j in t.need)+tuple(t.live)
            t.seeds=tuple(d[j].detach().clone() for j in selected)
            torch.npu.synchronize()
            with rollcheck.region() as t.gradchecks:
                with torch.npu.graph(t.bwd,stream=t.stream,pool=t.fwd.pool()):
                    t.deriv=torch.autograd.grad(vals,inp,t.seeds,allow_unused=True)
                t.bwd.replay()
        else:
            assert t.requested==selected
            t.feed(t.seeds,[d[j] for j in selected],'seeds')
            t.bwd.replay()
            rollcheck.check(t.gradchecks)
        t.B+=1
        if t.B==44-start:
            compare(t)
        g=[None]*t.n
        for j,p in enumerate(t.need):g[p]=t.deriv[j]
        g.extend(t.deriv[len(t.need):])
        assert all(y is not None for y in g[t.n:])
        return (None,*(None if y is None else y.detach() for y in g))

start=28
instance=None
done=False
def execute(core,inputs,ps,i):
    global instance
    if done or i<start-2:
        with bounded.region(inputs[0]):return core(*inputs)
    if instance is None:
        assert i==start-2
        instance=Tape(core,ps,inputs)
    assert core is instance.core
    if i<start:return instance.warm(inputs)
    return instance.call(inputs)
def finish(O):
    global done
    data=instance.validate()
    data["eager_reference_step"]=44
    data["live_vs_eager"]=instance.checked
    assert data['forward']==data['backward']==150-start
    assert data['copies']['inputs']==data['inputs']*(149-start)
    assert data['copies']['seeds']==len(data['output_seeds'])*(149-start)
    Path(O,'core-replay.json').write_text(json.dumps(data,indent=2))
    done=True

def compare(t):
    """Check a later live replay against a fresh eager evaluation before committing the update."""
    import math
    import batch_ops as bo
    assert not bo.FHITS and not hasattr(t,'checked')
    with torch.enable_grad(),bounded.region(t.slots[0]),rollcheck.region():
        ref=t.core(*t.slots)
        bo.finish_step(43)
        vals=tuple(ref[t.keys[j]] for j in t.requested)
        sources=tuple(t.slots[j] for j in t.need)+tuple(t.live)
        grad=torch.autograd.grad(vals,sources,t.seeds,allow_unused=True)
    rows=[]
    def compare_tensor(a,b,key):
        if a is None:
            assert b is None
            return
        assert a.dtype==b.dtype and a.shape==b.shape
        if not a.is_floating_point():
            assert torch.equal(a,b)
            return
        with torch.no_grad(),torch._C.DisableTorchFunction():
            x=a.detach().cpu().double()
            y=b.detach().cpu().double()
            diff=x-y
            rel=float(diff.norm()/y.norm().clamp_min(1e-16))
            m=float(diff.abs().max())
            assert math.isfinite(rel) and math.isfinite(m) and (rel<1e-5 or m<1e-8),(key,rel,m)
            rows.append(dict(name=key,relative_l2=rel,abs_max=m,elements=x.numel()))
    for key in t.keys:
        compare_tensor(t.out[key],ref[key],key)
    for j,(a,b) in enumerate(zip(t.deriv,grad,strict=True)):
        compare_tensor(a,b,'derivative_'+str(j))
    assert len(rows)>=len(t.live)+2
    t.checked=rows
