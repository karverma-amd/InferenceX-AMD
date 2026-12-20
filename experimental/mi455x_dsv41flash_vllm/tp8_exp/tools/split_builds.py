import os, hashlib
os.environ["COMPILE_ONLY"] = "1"
from vllm.models.deepseek_v41.amd.mono.gfx1250 import config as C, device_query as Q, runner as R
from vllm.models.deepseek_v41.amd.mono.gfx1250.code_objects import launcher_code_objects
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import step, dims as D

def build(rank, own, ifp4, part="target"):
    launch, info = step.build(C.ROWS_PER_REQ, rank, part=part, sources="same", NL=C.NL, ndr=C.NDR, trd=C.SPEC_TOKENS,
                              kv_rec="fp8", index_fp4=ifp4, index_own=own)
    launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
    (code,) = launcher_code_objects(launch)
    return len(code), Q.scratch_bytes(code), hashlib.sha1(code).hexdigest()[:12]

ranks = sorted({0, D.TP - 1})
for ifp4 in (True, False):
    for rank in ranks:
        rows = R.index_rows(rank, D.TP)
        print(f"TP{D.TP} index_fp4={ifp4} rank {rank} rows {rows}: default {build(rank, None, ifp4)} | split {build(rank, (*rows, False), ifp4)} | check {build(rank, (*rows, True), ifp4)}", flush=True)
