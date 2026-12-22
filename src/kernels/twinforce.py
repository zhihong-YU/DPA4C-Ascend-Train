"""Schedule the table-weight VJP next to the independent gate matrix reduction."""
import torch
import operator
from types import SimpleNamespace
import gategrad
import weightrows
from gp_rules import register,ops
from edge_rules import counts

def run(x,y,q,w,s,g,i,ku,kb,kl,budget,gate,r,k,l,t):
    import gatepipe
    def start(z,prepare):
        return gatepipe.run(z,r,gate,t,prepare)
    if gatepipe.ready(x):
        a,b,v,z,outputs=weightrows.value(x,y,q,w,s,g,i,ku,kb,kl,budget,start)
        end,first,second=outputs
    else:
        a,b,v,z=weightrows.value(x,y,q,w,s,g,i,ku,kb,kl,budget)
        end,first,second=gategrad.execute(gate,z,r,k,l,t)
    return end,v,a,b,z,first,second

def save(ctx,inputs,output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*output[2:4],*inputs[2:7],inputs[11],output[4],inputs[12],inputs[15],*output[5:])
    ctx.budget=inputs[10]

def grad(ctx,dgate,dv,*extra):
    assert all(u is None for u in extra)
    assert dgate is not None and dv is not None and not torch.is_grad_enabled()
    slots=ctx.saved_tensors
    table=SimpleNamespace(saved_tensors=slots[:7],budget=ctx.budget)
    result=[]
    def compute(dz):
        result.extend(weightrows.grad(table,None,None,dv,dz))
    force=SimpleNamespace(saved_tensors=slots[7:],client=compute)
    dx,_,dr,dk,dl,dt=gategrad.grad(force,dgate,None,None)
    assert len(result)==11
    counts['twin_force']+=1
    return (*result,dx,dr,dk,dl,dt)

register("row_force(Tensor x,Tensor y,Tensor q,Tensor w,Tensor s,Tensor g,Tensor i,Tensor ku,Tensor kb,Tensor kl,int budget,Tensor gate,Tensor r,Tensor k,Tensor l,Tensor t)->(Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor)",run,save,grad)

def lower(gm):
    g=gm.graph
    f,=[n for n in g.nodes if n.target==ops.tiled_force.default]
    gate,z,r,k,l,t=f.args
    node=z.args[0]
    assert node.target==torch.ops.fg_source.weight_rows.default
    assert list(z.users)==[f]
    shell_arg=node.args[1]
    assert shell_arg.target==operator.getitem and shell_arg.args[1]==1
    assert shell_arg.args[0].target==ops.shell_force.default and list(shell_arg.users)==[node]
    pair={n.args[1]:n for n in node.users}
    assert set(pair)=={2,3} and pair[3] is z
    out,=f.users
    assert out.target==operator.getitem and out.args==(f,0)
    # Bring only the two transpose views and parameter lookup above the table operation.
    for arg in (r,t):
        assert arg.target==torch.ops.aten.t.default
        a,=arg.args
        if a.op=='get_attr':
            assert len(a.users)==1
            node.prepend(a)
        node.prepend(arg)
    with g.inserting_before(node):
        fused=g.call_function(ops.row_force.default,(*node.args,gate,r,k,l,t))
        for n,old in enumerate((out,pair[2])):
            v=g.call_function(operator.getitem,(fused,n))
            v.meta.update(old.meta)
            old.replace_all_uses_with(v)
    for n in (out,f,z,pair[2],node):
        g.erase_node(n)
    g.lint();gm.recompile()
