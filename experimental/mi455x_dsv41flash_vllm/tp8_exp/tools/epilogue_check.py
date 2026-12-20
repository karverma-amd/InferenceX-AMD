"""GPU check of the step's epilogue launch (epilogue.py): the widening, and the stores into page-locked host memory,
from a strided device source like the runner's; then its cost against the side-stream path's add and two copies."""
import time
import torch
from vllm.models.deepseek_v41.amd.mono.gfx1250.epilogue import Epilogue

dev = torch.device("cuda:0")
torch.manual_seed(0)
WORDS, NSTOP, NSTAMP = 120, 16, 259
scratch = torch.zeros(1 << 16, dtype=torch.uint8, device=dev)
out_words = scratch[: WORDS * 4].view(torch.int32)
out_words.copy_(torch.randint(-5, 200000, (WORDS,), dtype=torch.int32, device=dev))
plus = torch.zeros(WORDS, dtype=torch.int64, device=dev); plus[96:104] = 1
stop = scratch[4096 : 4096 + NSTOP * 4].view(torch.int32)
stop.copy_(torch.arange(NSTOP, dtype=torch.int32, device=dev) * 7 + 3)
stamps = scratch[8192 : 8192 + NSTAMP * 8].view(torch.int64)
stamps.copy_(torch.randint(0, 1 << 60, (NSTAMP,), dtype=torch.int64, device=dev))
stop_host = torch.zeros(NSTOP, dtype=torch.int32, pin_memory=True)
stamps_host = torch.zeros(NSTAMP, dtype=torch.int64, pin_memory=True)
e = Epilogue(out_words, plus, stop, stamps, stop_host, stamps_host)
wide = e.launch()
torch.cuda.synchronize()
ok = (torch.equal(wide, out_words.to(torch.int64) + plus) and torch.equal(stop_host, stop.cpu())
      and torch.equal(stamps_host, stamps.cpu()))
print("PASS" if ok else "FAIL", "epilogue: widened outputs, STOP area and stamps in page-locked memory")
# a second launch after the sources changed: the host copies follow
stop.add_(1); stamps.add_(5)
ev = torch.cuda.Event(); e.launch(); ev.record(); ev.synchronize()
ok2 = torch.equal(stop_host, stop.cpu()) and torch.equal(stamps_host, stamps.cpu())
print("PASS" if ok2 else "FAIL", "epilogue: the host copies behind an event's synchronize")
for name, fn in (("epilogue (1 launch)", lambda: e.launch()),
                 ("add + 2 copies (3 launches)", lambda: (torch.add(out_words, plus), stop_host.copy_(stop, non_blocking=True), stamps_host.copy_(stamps, non_blocking=True)))):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(2000): fn()
    th = time.perf_counter() - t; torch.cuda.synchronize(); tt = time.perf_counter() - t
    print(f"{name}: host {th / 2000 * 1e6:.1f} us a call, with the device {tt / 2000 * 1e6:.1f} us")
print("ALL PASS" if ok and ok2 else "SOME FAILED")
