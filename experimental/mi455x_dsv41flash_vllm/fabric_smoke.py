"""Cross-host smoke test of the HIP fabric peer memory the TP8 step kernel needs (patches_tp8_base 0013).

One GPU a host, no vLLM: the exporter allocates a fabric buffer, writes a pattern and publishes its handle; the
importer (the other host of the same UALink pod) maps the handle, checks the pattern and writes a word back; the
exporter then checks that word. `hip_fabric.py` is the file the patch adds, mounted next to this script.

  python3 fabric_smoke.py export /out/handle.txt [nbytes]      # waits for /out/go, then checks the peer's word
  python3 fabric_smoke.py import <handle hex> <size>
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hip_fabric as F  # noqa: E402

WORDS = 8
PEER_WORD = 0xBEEF


class _DeviceBytes:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3}


def view(va, nbytes, dev):
    return torch.as_tensor(_DeviceBytes(va, nbytes), device=dev).view(torch.int64)


def main():
    role = sys.argv[1]
    dev = torch.device("cuda", 0)
    torch.zeros(1, device=dev)
    print("device", torch.cuda.get_device_name(0), "| fabric calls in HIP:", F.fabric_supported(), flush=True)
    rt = F.FabricRuntime()
    if role == "export":
        out, nbytes = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1 << 21
        t = time.perf_counter()
        m = rt.allocate(nbytes)
        handle = rt.export_handle(m)
        print(f"allocated {m.size} bytes at {m.va:#x}, exported a {len(handle)}-byte handle "
              f"in {(time.perf_counter() - t) * 1e3:.1f} ms", flush=True)
        v = view(m.va, m.size, dev)
        v.zero_()
        v[:WORDS] = torch.arange(100, 100 + WORDS, device=dev)
        torch.cuda.synchronize()
        with open(out, "w") as f:
            f.write(f"{handle.hex()} {m.size}\n")
        go = os.path.join(os.path.dirname(out), "go")
        end = time.time() + 240
        while not os.path.exists(go) and time.time() < end:
            time.sleep(0.2)
        end = time.time() + 20
        while int(v[1].item()) != PEER_WORD and time.time() < end:
            time.sleep(0.05)
        got = int(v[1].item())
        print("EXPORT", "PASS: the peer's word arrived" if got == PEER_WORD else f"FAIL: word 1 is {got:#x}", flush=True)
    else:
        handle, size = bytes.fromhex(sys.argv[2]), int(sys.argv[3])
        t = time.perf_counter()
        m = rt.open_handle(handle, size)
        print(f"mapped the peer's {size} bytes at {m.va:#x} in {(time.perf_counter() - t) * 1e3:.1f} ms", flush=True)
        v = view(m.va, size, dev)
        got = v[:WORDS].tolist()
        ok = got == list(range(100, 100 + WORDS))
        print("IMPORT read", "PASS" if ok else f"FAIL: {got}", flush=True)
        v[1] = PEER_WORD
        torch.cuda.synchronize()
        # a few-word push and read back, timed (the step kernel's peer pushes are this size)
        t = time.perf_counter()
        for i in range(200):
            v[2] = i
            _ = int(v[2].item())
        print(f"IMPORT wrote word 1; 200 host write+read round trips: {(time.perf_counter() - t) * 5:.3f} ms each", flush=True)
        rt.close_mapping(m)


if __name__ == "__main__":
    main()
