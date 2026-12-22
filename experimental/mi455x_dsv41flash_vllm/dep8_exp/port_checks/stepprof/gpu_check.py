#!/usr/bin/env python3
"""The device-dependent parts of the step profile on ONE GPU, without a server:
HIP timing events, the synchronizing timers against wall time, the timers
left out while a graph is captured, and a replayed breakable-graph break
reaching the wrappers. Prints PASS/FAIL lines; about 20 seconds.

--dry: the same on CPU (no events, no graphs): checks the script only."""

import sys
import time
import types

import torch

from vllm.v1.worker.gpu import gfx1250_step_profile as sp

DRY = "--dry" in sys.argv
dev = torch.device("cpu" if DRY else "cuda")
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")


def work(n=20, size=2048):
    x = torch.randn(size, size, device=dev)
    for _ in range(n):
        x = (x @ x).tanh_()
    return x


class Part(torch.nn.Module):
    def forward(self, x):
        return (x @ x).tanh_()


class Attn(torch.nn.Module):
    def forward(self, x):
        self.forward_mqa(x)
        return x

    def forward_mqa(self, x):
        x.copy_((x @ x).tanh_())


class Ffn(torch.nn.Module):
    use_mega_moe = True

    def __init__(self):
        super().__init__()
        self.experts = Part()

    def forward(self, x):
        return self.experts(x)


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn, self.ffn = Attn(), Ffn()

    def forward(self, x):
        return self.ffn(self.attn(x))


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(Layer() for _ in range(8))

    def forward_layers(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Backbone()

    def forward(self, x):
        return self.model.forward_layers(x)


sync = (lambda: None) if DRY else sp._device_sync()
event = None if DRY else sp._device_event()

# 1. an idle device synchronize
work(2)
sync()
t = time.perf_counter()
for _ in range(200):
    sync()
sync_us = (time.perf_counter() - t) / 200 * 1e6
check("idle synchronize", DRY or sync_us < 500, f"{sync_us:.1f} us a call")

# 2. timing events: the GPU span of queued work, read without waiting on it
if not DRY:
    sync()
    e0 = event()
    t = time.perf_counter()
    work(40)
    e1 = event()
    queued = (time.perf_counter() - t) * 1e3
    pending = not e1.query()
    sync()
    wall = (time.perf_counter() - t) * 1e3
    span = e0.elapsed_time(e1)
    check("event span vs wall", e1.query() and 0.5 * wall < span < 1.2 * wall,
          f"span {span:.2f} ms, wall {wall:.2f} ms, launches returned after {queued:.2f} ms"
          f" (end event pending then: {pending})")

# 3. the timers on a model: the keys add up to the wall time
model = Model().to(dev)
x = torch.randn(1024, 1024, device=dev)
p = sp.StepProfiler(sp.Settings(every=4, log_every=10**6, out_dir="/tmp"), sync=sync,
                    event=event, log=lambda line: print("   ", line))
sp.Installer(p).models(types.SimpleNamespace(model=model, speculator=None))
p.arm()
p.all_voting = True
model(x.clone())
sync()
for label, count in (("eager, timers", 1), ("no timers", 3)):
    p.count = count
    p.begin_step(dummy=False)
    t = time.perf_counter()
    model(x.clone())
    host = (time.perf_counter() - t) * 1e3
    sync()
    wall = (time.perf_counter() - t) * 1e3
    step = p.cur
    p.end_step_gpu()
    keys = {k: round(v[0], 3) for k, v in step.keys.items() if v[0] > 0.0005}
    total = sum(v[0] for k, v in step.keys.items() if not k.startswith("engine."))
    if count == 1:
        check(f"{label}: keys add up to the wall time", DRY or 0.9 * wall < total < 1.05 * wall,
              f"keys {total:.2f} ms, wall {wall:.2f} ms: {keys}")
        check(f"{label}: per-component keys", step.keys.get("moe.mega", [0, 0])[1] == 8
              and step.keys.get("attn.mqa_other", [0, 0])[1] == 8, f"layers {sorted(step.layers)}")
    else:
        check(f"{label}: only the host's time", "moe.mega" not in step.keys and total <= host + 0.5,
              f"keys {total:.2f} ms, host {host:.2f} ms, with the GPU {wall:.2f} ms")
p.begin_step(dummy=False)
sync()
p.begin_step(dummy=False)
if not DRY:
    gpu = list(p._total.get("none/decode", sp._Agg()).gpu)
    check("GPU span of the untimed step", len(gpu) == 1 and gpu[0] > 0, f"{gpu}")

# 4. no synchronize while a graph is captured; a replayed break reaches the wrapper
if not DRY:
    graph = torch.cuda.CUDAGraph()
    static = x.clone()
    p.count = 1
    p.begin_step(dummy=False)
    try:
        with torch.cuda.graph(graph):
            out = model.model.layers[0].ffn(static)   # timed section inside the capture
        graph.replay()
        sync()
        check("timers inside a capture do not synchronize", True)
    except Exception as error:  # noqa: BLE001
        check("timers inside a capture do not synchronize", False, repr(error))
    before = p.cur.keys.get("attn.mqa_other", [0, 0])[1] if p.cur else -1
    Attn.forward_mqa(model.model.layers[0].attn, static)   # what a breakable replay calls
    after = p.cur.keys.get("attn.mqa_other", [0, 0])[1] if p.cur else -1
    check("a break called through the class reaches the wrapper", after == before + 1)

check("the profiler did not stop itself", not p.dead)
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
