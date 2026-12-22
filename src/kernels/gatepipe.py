PARTS=3
"""Row-split large matrix products around the forward gate and the force VJP.
No reduction across chunks. The complete output is retained for the existing backward.
"""
import torch
from edge_rules import counts
import batch_ops as bo
from group_gems import compact

def ready(a):
    return a.device.type=='npu' and not torch.is_grad_enabled() and a.size(0)==1108994

def check(tag,x,y):
    assert x.dtype==y.dtype and x.shape==y.shape
    for p,q in zip(x.chunk(32),y.chunk(32)):
        assert torch.equal(p,q),tag
    counts['pipe_verified_'+tag]=x.numel()

def run(a,w,x=None,t=None,prepare=None):
    from projected import _streams
    force=(x is not None)
    n=a.size(0)
    assert (not torch.npu.matmul.allow_hf32) and a.dtype==w.dtype==torch.float32 and a.device==w.device
    assert ready(a) and (force==(t is not None))
    if force:
        assert x.is_contiguous() and x.shape==(n,688) and w.shape==(132,344) and t.shape==(688,16)
        assert a.device==t.device==x.device and x.dtype==t.dtype==a.dtype
    else:assert w.shape==(16,688)
    assert a.shape==(n,w.size(0))
    cur=torch.npu.current_stream()
    if a.device not in _streams:_streams[a.device]=torch.npu.Stream(device=a.device)
    lane=_streams[a.device]
    assert cur!=lane
    rhs=w.t().contiguous().t() if force else w
    if force:outw=t.t().contiguous().t()
    h=((n+256*PARTS-1)//(256*PARTS))*256
    parts=[slice(i,min(n,i+h)) for i in range(0,n,h)]
    assert len(parts)==PARTS
    source=a.new_empty((n,w.size(1)))
    value=a.new_empty((n,688 if force else 344))
    if force:end=a.new_empty((n,16))
    # All allocations and inputs are on cur. No storage is recycled before the final wait.
    lane.wait_stream(cur)
    ready_events=[];values=[]
    with torch.npu.stream(lane):
        for ix in parts:
            if prepare is not None:
                with torch.npu.stream(cur):
                    prepare(ix)
                lane.wait_stream(cur)
            torch.mm(a[ix],rhs,out=source[ix])
            ev=torch.npu.Event()
            ev.record(lane);ready_events.append(ev)
    for ix,ev in zip(parts,ready_events):
        cur.wait_event(ev)
        if force:compact(x[ix],source[ix],outbuf=value[ix])
        else:compact(source[ix],outbuf=value[ix])
        if force:
            signal=torch.npu.Event()
            signal.record(cur);values.append(signal)
    if force:
        with torch.npu.stream(lane):
            for ix,signal in zip(parts,values):
                lane.wait_event(signal)
                torch.mm(value[ix],outw,out=end[ix])
    cur.wait_stream(lane)
    tag='force' if force else 'forward'
    if not counts['pipe_'+tag]:
        with torch._C.DisableTorchFunction(),torch.no_grad():
            check(tag,source,torch.mm(a,w))
            ref=compact(x,source) if force else compact(source)
            check(tag+'_gate',value,ref)
            if force:check('projection',end,torch.mm(value,t))
    counts['pipe_'+tag]+=1
    counts['pipe_'+tag+'_pieces']+=len(parts)
    if force:
        counts['thin_force']+=1
        return end,source,value
    counts['thin']+=1
    bo.hit('F5')
    return source,value,source.new_empty(()).expand_as(value),source.new_empty(()).expand_as(source)
