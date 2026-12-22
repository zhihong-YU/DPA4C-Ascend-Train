from pathlib import Path
import sqlite3
import json
import csv
import collections
from decimal import Decimal
import sys

if len(sys.argv) != 2 or not __debug__:
    raise SystemExit("usage: audit.py RUN_DIRECTORY")
run = Path(sys.argv[1]).resolve(strict=True)
W = run / "reports"
W.mkdir(exist_ok=True)
config = {}
for folder in ("profile", "clean/profile"):
    (project,) = (run / folder).glob("*_ascend_pt")
    meta = json.loads((project / "profiler_info.json").read_text())["config"]
    assert meta["experimental_config"]["_profiler_level"] == "Level1"
    activities = meta["common_config"]["activities"]
    assert {"ProfilerActivity.CPU", "ProfilerActivity.NPU"} <= set(activities)
    output = project / "ASCEND_PROFILER_OUTPUT"
    names = ("kernel_details.csv", "trace_view.json", "ascend_pytorch_profiler.db")
    sizes = {k: (output / k).stat().st_size for k in names}
    assert all(sizes.values())
    config[folder] = {"config": meta, "sizes": sizes}
(W / "profiler-config.json").write_text(json.dumps(config, indent=2))


def counts(data):
    evs = collections.defaultdict(list)
    for r in data:
        if r["ev"]:
            evs[r["ev"]].append(r)
    A = collections.Counter()
    F = collections.Counter()
    for rs in evs.values():
        assert len({x["op"] for x in rs}) == 1
        k = rs[0]["op"]
        A[k] += 1
        if all(x["fg"] for x in rs):
            F[k] += 1
    return dict(
        calls=sum(A.values()),
        fg=sum(F.values()),
        types=len(A),
        hit=len(F),
        full=sum(A[k] == F[k] for k in A),
        tasks=len(data),
        fg_tasks=sum(r["fg"] for r in data),
        ms=sum(r["ns"] for r in data) / 3e6,
        fg_ms=sum(r["ns"] for r in data if r["fg"]) / 3e6,
        operators={k: [A[k], F[k]] for k in A},
        kernels=sorted(set(r["k"] for r in data if r["fg"])),
    )


segments = collections.defaultdict(lambda: [0, 0])
regions = collections.defaultdict(lambda: [0, 0])
groups = []
details = collections.defaultdict(lambda: [0, 0, 0])
previous = False
manual = {
    "gp_pack225",
    "gp_strip",
    "gp_span95",
    "gp_mhalf",
    "gp_columns",
    "gp_edgeids",
    "cv8_shifted",
    "cv8_xyzsum",
    "gp_waves",
    "rm_lane",
    "gp_exact_gate",
    "gc_exact",
    "gp_gram_delta",
    "fg_cut_pair",
    "xf2_plane",
    "xf2_same",
    "xf2_bounds",
    "xf2_norm",
    "xf2_lift",
    "xf2_fold",
    "cd1_silu_vjp",
    "rm_fit",
    "rm_contract",
    "gp_mat_vjp",
    "gp_reduce_vjp",
    "gp_flat",
    "gp_segment",
    "gp_chain",
    "gp_grad",
    "gp_gate",
    "span_read",
    "span_reduce",
    "sf_gain",
    "sf_dot",
    "sf_rows",
    "sf_group",
    "sf_late",
    "sf_adjoint",
    "gc_compact",
    "gc_gate",
    "gc_join",
    "gc_link",
    "gc_atomic",
    "gc_group",
    "pool_columns",
    "pool_adjoint",
    "pool_segment",
    "pool_basis",
    "pool_dot",
    "pool_accumulate",
    "pool_angular_value",
    "pool_angular_jvp",
    "pool_angular_vjp",
    "pool_angular_hvp",
    "edge_projection_kernel",
    "edge_map_kernel",
    "edge_residual_kernel",
    "stitch_kernel",
    "gate_chain_kernel",
    "gate_adj_kernel",
    "table_gate_kernel",
    "gate_three_kernel",
    "xyz_second_kernel",
    "reduce_rows_kernel",
    "dual_tanh_kernel",
}
vector_calls = {}
for p in [run]:
    assert json.loads((p / "result.json").read_text())["status"] == "completed"
    db = sqlite3.connect(
        next((p / "profile").rglob("ascend_pytorch_profiler.db")).resolve().as_uri() + "?mode=ro",
        uri=True,
    )
    info = json.load(open(next((p / "profile").rglob("profiler_info.json"))))
    assert info["config"]["experimental_config"]["_profiler_level"] == "Level1"
    with next((p / "profile").rglob("kernel_details.csv")).open(encoding="utf-8-sig") as f:
        checks = {
            (
                int(Decimal(r["Start Time(us)"]) * 1000),
                int(r["Stream ID"]),
                int(r["Task ID"]),
            ): r
            for r in csv.DictReader(f)
        }
    custom = []
    markers = []
    jit = []
    spans = []
    aten = collections.defaultdict(list)
    steps = []
    for ix, a, b, tid, s in db.execute(
        "select p.rowid,p.startNs,p.endNs,p.globalTid,s.value from PYTORCH_API p join STRING_IDS s on p.name=s.id order by p.startNs"
    ):
        if s in ("fg_pool::aggregate", "fg_gp::aggregate", "fg_gp::foldagg"):
            custom.append(int(a))
        if s == "forward":
            jit.append((int(a), int(b)))
        if s.startswith("edge_boundary::"):
            markers.append((int(a), s.split("::")[1]))
        if s.startswith("dpa_train::"):
            spans.append((int(a), int(b), s[11:]))
        if s.startswith("ProfilerStep#"):
            steps.append((int(a), int(b), s))
        if s.startswith("aten::"):
            aten[tid].append((int(a), int(b), ix, s[6:]))
    q = """select t.rowid,ty.value,t.startNs,t.endNs,t.streamId,t.taskId,a.startNs,a.endNs,a.globalTid,n.value,a.rowid from compute_task_info c join task t on c.globalTaskId=t.globalTaskId join string_ids ty on c.opType=ty.id left join connection_ids l on l.connectionId=t.connectionId left join pytorch_api a on a.connectionId=l.id left join string_ids n on n.id=a.name order by a.startNs"""
    if markers:
        assert [m for _, m in markers] == [
            "core",
            "edge",
            "aggregate",
            "force",
            "end",
        ] * 3
        assert all(
            len([t for t, m in markers if u < t < v]) == 5
            for u, v, s in spans
            if s == "forward_force_loss"
        )
    boundaries = []
    if not previous:
        calls = sorted(z for thread in aten.values() for z in thread)
        for a, b, stage in spans:
            if stage != "forward_force_loss":
                continue
            u, v = max([(l, r) for l, r in jit if a <= l <= r <= b], key=lambda z: z[1] - z[0])
            window = [z for z in calls if u <= z[0] <= z[1] <= v]
            adds = [t for t, e, _, k in window if k == "index_add"]
            adds = sorted(adds + [t for t in custom if u <= t <= v])
            assert len(adds) == (
                11
                if (p / "fusion.json").exists()
                and json.load(open(p / "fusion.json"))["variant"] != "F02"
                else 13
            ), (p.name, len(adds))
            (seed,) = [t for t, e, _, k in window if adds[1] < t < adds[2] and k == "ones_like"]
            assert any(k == "sum" and adds[1] < t < seed for t, e, _, k in window)
            assert any(k == "new_zeros" and seed < t < adds[2] for t, e, _, k in window)
            if markers:
                mm = {k: t for t, k in markers if a <= t <= b}
                assert (
                    u
                    <= mm["core"]
                    < mm["aggregate"]
                    <= adds[0]
                    < mm["force"]
                    <= seed
                    <= mm["end"]
                    <= v
                )
            boundaries.append((a, b, u, adds[0], seed, v))
        assert len(boundaries) == 3
    unknown = collections.Counter()
    data = []
    seen = set()
    active = {}
    pos = collections.Counter()
    for ix, k, ts, te, stream, task, a, b, tid, api, action in db.execute(q):
        assert ix not in seen
        seen.add(ix)
        row = checks[int(ts), stream, task]
        dt = int(te) - int(ts)
        assert row["Type"] == k and abs(float(row["Duration(us)"]) * 1000 - dt) < 2
        fg = (
            k.startswith(
                (
                    "tl8_",
                    "bp9_",
                    "cs1_",
                    "bk2_",
                    "bk3_",
                    "ir1_",
                    "ir3_",
                    "ir4_",
                    "gn4_",
                    "fu1_",
                    "gn3_",
                    "gn2_",
                    "gn1_",
                    "op9_",
                    "dpa4c_",
                    "ba7_",
                    "sigmoid_forward_kernel_",
                    "tanh_kernel_",
                )
            )
            or k in manual
            or k.startswith(
                (
                    "cv8_",
                    "where_inner_kernel_",
                    "sum_dim_kernel",
                    "_index_add_contiguous_suffix_",
                )
            )
            or k
            in {
                "strided_copy",
                "exact_layout_tile_scalar_base",
                "_cat_copy_flat_kernel",
                "_cat_copy_strided_kernel",
                "_div_flat_kernel",
                "_div_strided_kernel",
                "zeros_kernel",
                "fill_scalar_kernel",
                "_where_uniform_condition_kernel",
            }
        )
        if fg and api != k:
            if api is not None:
                print("check FG", p.name, k, api)
            fg = False
        phase = "unlinked"
        op = None
        ev = None
        if a:
            a, b = int(a), int(b)
            phase = next((n for u, v, n in spans if u <= a <= b <= v), "other")
            x = aten[tid]
            if tid not in active:
                active[tid] = []
            while pos[tid] < len(x) and x[pos[tid]][0] <= a:
                active[tid].append(x[pos[tid]])
                pos[tid] += 1
            active[tid] = [z for z in active[tid] if z[1] >= a]
            parents = [z for z in active[tid] if z[1] >= b]
            if parents:
                start_op, end_op, ev, op = min(parents, key=lambda z: z[1] - z[0])
                if (
                    fg
                    and k == "ir3_flat"
                    and op in ("mul", "add")
                    and row["Input Shapes"].strip('"') == "1108994;1108994"
                ):
                    vector_calls.setdefault(
                        (p.name, ev),
                        dict(
                            tag=p.name,
                            event=ev,
                            op=op,
                            phase=phase,
                            cpu_us=(end_op - start_op) / 1e3,
                            device_us=0.0,
                        ),
                    )["device_us"] += dt / 1e3
        if api and not fg and not api.startswith("aclnn"):
            if op in ("empty_strided", "_to_copy") or (k == "Neg" and op != "neg"):
                ev = op = None
            else:
                unknown[k, api, op] += 1
        if boundaries:
            seg = phase
            if phase == "forward_force_loss":
                _, __, start, agg, seed, end = next(z for z in boundaries if z[0] <= a <= z[1])
                seg = (
                    "prep"
                    if a < start
                    else (
                        "edges"
                        if a < agg
                        else "network"
                        if a < seed
                        else "force"
                        if a < end
                        else "tail"
                    )
                )
                if markers:
                    origin = {key: t for t, key in markers if _ <= t <= __}
                    assert (origin["core"] <= a < origin["force"]) == (
                        seg in ("edges", "network")
                    ), (p.name, a, k, seg)
            z = segments[
                (
                    p.name,
                    seg,
                    op or "-",
                    k,
                    row["Accelerator Core"],
                    row["Input Shapes"],
                )
            ]
            z[0] += 1
            z[1] += dt / 3e6
        if markers and phase == "forward_force_loss":
            name = next(
                (
                    m
                    for t, m in reversed(markers)
                    if t <= a and any(u <= t <= a <= v for u, v, s in spans if s == phase)
                ),
                "before",
            )
            z = regions[(p.name, name, op or "-", k, row["Input Shapes"])]
            z[0] += 1
            z[1] += dt / 3e6
        z = details[
            (
                p.name,
                phase,
                op or "-",
                k,
                row["Accelerator Core"],
                stream,
                row["Input Shapes"],
                row["Block Num"],
            )
        ]
        z[0] += 1
        z[1] += dt / 3e6
        z[2] = max(z[2], dt / 1000)
        data.append(dict(phase=phase, k=k, fg=fg, ns=dt, api=api, op=op, ev=ev))
    assert len(data) == len(checks) and len(steps) == 3, (
        len(data),
        len(checks),
        len(steps),
    )
    times = collections.Counter()
    assert sum(e["k"] == "dpa4c_shell_force" for e in data) == 3, p.name
    freq = collections.Counter()
    for r in data:
        times[r["k"]] += r["ns"]
        freq[r["k"]] += 1
    res = dict(
        tag=p.name,
        task_stats={k: [freq[k], v / 3e6] for k, v in times.most_common()},
        unknown=[list(k) + [n] for k, n in unknown.items()],
    )
    for scope in ["model", "all", "forward_force_loss", "backward", "optimizer"]:
        rows = [
            r
            for r in data
            if scope == "all"
            or r["phase"] == scope
            or scope == "model"
            and r["phase"] in ["forward_force_loss", "backward"]
        ]
        res[scope] = counts(rows)
    a = res["model"]
    b = res["all"]
    print(
        p.name,
        a["fg"],
        a["calls"],
        round(100 * a["fg"] / a["calls"], 2),
        round(100 * b["fg"] / b["calls"], 2),
        a["hit"],
        a["types"],
        res["unknown"][:2],
        flush=True,
    )
    groups.append(res)
    db.close()
prefix = "previous-" if previous else ""
with (W / (prefix + "tasks.csv")).open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "tag",
            "phase",
            "op",
            "kernel",
            "core",
            "stream",
            "shapes",
            "blocks",
            "count3",
            "ms",
            "max_us",
        ]
    )
    for k, v in details.items():
        w.writerow([*k, *v])
(W / (prefix + "audit.json")).write_text(json.dumps(groups, indent=2))

with (W / "regions.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tag", "region", "op", "kernel", "shapes", "count3", "ms"])
    for k, v in regions.items():
        w.writerow([*k, *v])

with (W / "segments.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tag", "segment", "op", "kernel", "core", "shapes", "count3", "ms"])
    for k, v in segments.items():
        w.writerow([*k, *v])

if vector_calls:
    with (W / "vectors.csv").open("w") as fp:
        out = csv.DictWriter(fp, fieldnames=list(next(iter(vector_calls.values()))))
        out.writeheader()
        out.writerows(vector_calls.values())
