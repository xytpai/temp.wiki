bench_two_bf16.py

```python
#!/usr/bin/env python3
"""gfx950 BF16 A[M,K] @ W[N,K].T; public AITER out API, process-only configs.

Requires ROCm PyTorch, AITER and its compatible FlyDSL.
hipBLASLt solution IDs are specific to the installed library.
No repository CSV is edited. "hot" is not a cold-weight/model benchmark.
"""
import argparse
import copy
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
import aiter
import aiter.tuned_gemm as tg

SHAPES = [(128, 7168, 12288), (128, 3584, 7168)]
FLY_NAME = (
    "flydsl_hgemm_abf16_wbf16_bf16_t64x64x64x4_ks4_w2x4x1"
    "_bias0_ktail0_gm0_pft_gfx950"
)


def hip(sid):
    return dict(libtype="hipblaslt", solidx=sid, splitK=0, kernelName="")


def numerical_error(ref, out):
    if not bool(torch.isfinite(out).all()):
        raise RuntimeError("Non-finite output")
    x, r = out.float(), ref.float()
    return {
        "bad_pct_0.01": 100 * (~torch.isclose(x, r, rtol=.01, atol=.01)).float().mean().item(),
        "bad_pct_0.05": 100 * (~torch.isclose(x, r, rtol=.05, atol=.05)).float().mean().item(),
        "max_abs": (x-r).abs().max().item(),
    }


def public_call(a, w, out):
    tg.gemm_a16w16_out(a, w, out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shape", choices=["all", "0", "1"], default="all")
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--nodes", type=int, default=128)
    p.add_argument("--rotate", type=int, default=16)
    p.add_argument("--seed", type=int, default=5301)
    p.add_argument("--json", type=Path, default=Path("two_bf16_results.json"))
    p.add_argument("--trace", action="store_true", help="Save a separate eager-dispatch trace; not used for timing")
    args = p.parse_args()
    if args.nodes < 1 or args.rotate < 1 or args.nodes % args.rotate or args.rounds < 2:
        p.error("nodes must be positive and divisible by rotate; rounds >= 2")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx950" or props.multi_processor_count != 256:
        raise RuntimeError("These candidate configurations were qualified for gfx950/256 CU only")
    torch.backends.cuda.matmul.allow_tf32 = False
    table = tg.get_GEMM_A16W16_config_()
    result = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "torch": torch.__version__, "hip": torch.version.hip,
        "aiter_source": aiter.__file__, "device": str(props),
        "args": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        "method": "GPU events around ONE replay of nodes public-API GEMMs; paired AB/BA medians, not E2E",
        "results": []
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.json.write_text(json.dumps(result, indent=2))

    print("DEVICE", props, flush=True)
    print("Times include all GPU work of the public out API. CSVs are unchanged.", flush=True)
    for idx in ([0,1] if args.shape == "all" else [int(args.shape)]):
        m,n,k = SHAPES[idx]
        key = ("gfx950",256,m,n,k,False,"torch.bfloat16","torch.bfloat16",False,False)
        had_row = key in table
        original = table.get(key)
        default = copy.deepcopy(tg.get_GEMM_A16W16_config(
            m,n,k,False,"torch.bfloat16","torch.bfloat16",gfx="gfx950",cu_num=256))
        record = {"shape": [m,n,k], "default_config": default, "paths": []}
        result["results"].append(record)
        choices = ([("hip440676", hip(440676)), ("hip440342", hip(440342))]
                   if idx == 0 else
                   [("fly_w2x4", dict(libtype="flydsl", solidx=0, splitK=4, kernelName=FLY_NAME)),
                    ("hip441295_strict", hip(441295))])
        random.Random(args.seed + idx).shuffle(choices)
        choices.insert(0, ("default_AA", default))

        def select(c):
            table[key] = c
            tg.get_GEMM_A16W16_config.cache_clear()
            actual = tg.get_GEMM_A16W16_config(
                m,n,k,False,"torch.bfloat16","torch.bfloat16",gfx="gfx950",cu_num=256)
            for field in ("libtype","solidx","kernelName","splitK"):
                if actual.get(field) != c.get(field):
                    raise RuntimeError(f"Config not selected: {c} vs {actual}")

        # Keep allocation bounded; fail rather than silently reducing rotation.
        need = args.rotate * 2 * (m*k+n*k+m*n) + 4 * (n*k+m*k)
        free = torch.cuda.mem_get_info()[0]
        if free < need * 1.2:
            raise RuntimeError(f"Need about {need*1.2/2**30:.2f} GiB free for specified rotation")
        torch.manual_seed(args.seed + idx)
        ts = [(torch.randn(m,k,device="cuda",dtype=torch.bfloat16),
               torch.randn(n,k,device="cuda",dtype=torch.bfloat16),
               torch.empty(m,n,device="cuda",dtype=torch.bfloat16))
              for _ in range(args.rotate)]
        record["rotation_weight_bytes"] = args.rotate * n * k * 2

        def capture(c, rotate):
            select(c)
            for x in ts:
                public_call(*x)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for j in range(args.nodes):
                    public_call(*ts[j % args.rotate if rotate else 0])
            g.replay()
            torch.cuda.synchronize()
            return g

        def duration(g):
            for _ in range(2):
                g.replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            g.replay()
            end.record()
            end.synchronize()
            return start.elapsed_time(end) * 1000 / args.nodes

        try:
            baseline_graphs = {mode: capture(default, rot) for mode,rot in (("hot",False),("rotation",True))}
            for label, config in choices:
                path = {"label":label, "config":config}
                record["paths"].append(path)
                print("START", [m,n,k], label, flush=True)
                graphs = {mode: capture(config, rot) for mode,rot in (("hot",False),("rotation",True))}
                checks = []
                # Update both A and W AFTER capture; validate eager + both replay paths.
                for update in range(2):
                    ids = sorted({0, args.rotate//2, args.rotate-1})
                    refs = {}
                    for j in ids:
                        a,w,_ = ts[j]
                        a.normal_()
                        w.normal_()
                        refs[j] = (a.float() @ w.float().T).bfloat16()
                    for side,c,gs in (("default",default,baseline_graphs),("candidate",config,graphs)):
                        for mode in ("eager","hot","rotation"):
                            tested = ids if mode == "rotation" else [0]
                            for j in tested:
                                ts[j][2].fill_(float("nan"))
                            if mode == "eager":
                                select(c)
                                public_call(*ts[0])
                            else:
                                gs[mode].replay()
                            torch.cuda.synchronize()
                            for j in tested:
                                checks.append(dict(update=update,side=side,mode=mode,buffer=j,
                                                   **numerical_error(refs[j],ts[j][2])))
                path["accuracy"] = checks
                path["strict_0.01_pass"] = all(x["bad_pct_0.01"] == 0 for x in checks if x["side"]=="candidate")
                if any(x["bad_pct_0.05"] > 5 for x in checks if x["side"]=="candidate"):
                    raise RuntimeError(f"{label} fails original BF16 tuner criterion")
                if idx == 0 and not path["strict_0.01_pass"]:
                    raise RuntimeError(f"{label} would degrade the strict baseline")
                samples = {mode: {"default":[], "candidate":[]} for mode in graphs}
                for rep in range(args.rounds):
                    for mode in samples:
                        order = ("default","candidate") if rep % 2 == 0 else ("candidate","default")
                        for side in order:
                            gs = baseline_graphs if side == "default" else graphs
                            samples[mode][side].append(duration(gs[mode]))
                path["samples_us"] = samples
                path["timing"] = {}
                for mode,v in samples.items():
                    before,after = statistics.median(v["default"]),statistics.median(v["candidate"])
                    ratios = [a/b for a,b in zip(v["candidate"],v["default"])]
                    stats = dict(default_us=before,candidate_us=after,
                                 tflops=2*m*n*k/(after*1e6),
                                 reduction_pct=100*(1-after/before),
                                 paired_median_reduction_pct=100*(1-statistics.median(ratios)),
                                 pairs_won=sum(r<1 for r in ratios))
                    path["timing"][mode] = stats
                    print(f"RESULT shape={m}x{n}x{k} path={label} mode={mode} "
                          f"default={before:.3f}us candidate={after:.3f}us "
                          f"TFLOPS={stats['tflops']:.2f} reduction={stats['reduction_pct']:+.2f}% "
                          f"strict01={path['strict_0.01_pass']}", flush=True)
                if args.trace:
                    # Trace is diagnostic only. Some ROCTracer versions lose
                    # events for a pre-existing long HIP graph, so record
                    # separate eager public-API calls, never derive timing here.
                    select(config)
                    public_call(*ts[0])
                    torch.cuda.synchronize()
                    with torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU,
                                    torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=True,
                    ) as prof:
                        for _ in range(8):
                            public_call(*ts[0])
                            torch.cuda.synchronize()
                        time.sleep(.1)
                    trace = args.json.with_name(args.json.stem+f"_{idx}_{label}.trace.json")
                    prof.export_chrome_trace(str(trace))
                    data = json.loads(trace.read_text())
                    kernels = [e for e in data["traceEvents"] if e.get("cat")=="kernel"]
                    path["trace"] = {
                        "scope": "separate eager public-API dispatch; not timed graph",
                        "file": str(trace), "kernel_events": len(kernels),
                        "kernel_names": sorted({e["name"] for e in kernels}),
                        "observed_gpu_work": bool(kernels),
                    }
                    if not kernels:
                        print("WARNING: profiler collected no GPU events; "
                              "trace dispatch unverified", flush=True)
                path["state"] = "complete"
                save()
                del graphs
            del baseline_graphs,ts
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        finally:
            if had_row:
                table[key] = original
            else:
                table.pop(key,None)
            tg.get_GEMM_A16W16_config.cache_clear()
            save()
    print("SAVED", args.json.resolve(), flush=True)


if __name__ == "__main__":
    main()

```

Test CMD

```bash
HIP_VISIBLE_DEVICES=4 python bench_two_bf16.py --shape 0
HIP_VISIBLE_DEVICES=4 python bench_two_bf16.py --shape 1
```
