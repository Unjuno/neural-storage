#!/usr/bin/env python3
"""Black-box CPU storage workload; no GPU performance claims."""
import argparse
import csv
import hashlib
import io
import json
import platform
import random
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

def run(args, fail=False):
    t = time.perf_counter_ns()
    p = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=180)
    if (p.returncode == 0) == fail:
        raise RuntimeError(f"unexpected exit {p.returncode}: {args}: {p.stderr}")
    return p.stdout, (time.perf_counter_ns()-t)/1e6

def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def signed(b):
    return b if b < 128 else b-256

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store", type=Path)
    ap.add_argument("source", type=Path)
    ap.add_argument("--updates", type=int, default=8)
    a = ap.parse_args()
    if not 1 <= a.updates <= 100:
        ap.error("updates must be 1..100")
    exe = a.store.resolve()
    rng = random.Random(20261210)
    source = a.source.read_bytes()
    check(bool(source), "empty source")
    cases = {"source": source[:65536], "random": rng.randbytes(16384),
             "ramp": bytes(range(256))*64}
    print(json.dumps({"kind":"CPU_CLI_NOT_GPU", "platform":platform.platform(),
                      "cpu":platform.processor(), "updates":a.updates,
                      "batch":1, "clock":"uncontrolled", "seed":20261210}))
    with tempfile.TemporaryDirectory(prefix="nse-workload-") as tmp:
        root = Path(tmp)
        for name, raw in cases.items():
            d = root/name
            d.mkdir()
            j = d/"store"
            inp = d/"input"
            inp.write_bytes(raw)
            cols = 256 if len(raw)%256 == 0 else 1
            rows = len(raw)//cols
            run([exe,"init",j])
            out, put_ms = run([exe,"put",j,7,rows,cols,inp])
            fields = dict(line.split("=",1) for line in out.splitlines() if "=" in line)
            h = fields["handle"]
            initial = j.stat().st_size
            model = bytearray(raw)
            times = []
            growth = []
            for i in range(a.updates):
                off = min(len(raw)-1, 4095+i*4096) if i%2==0 else rng.randrange(len(raw))
                patch = bytes([model[off]^255])
                f = d/"patch"
                f.write_bytes(patch)
                before = j.stat().st_size
                _, ms = run([exe,"write",j,7,h,off,f])
                times.append(ms)
                growth.append(j.stat().st_size-before)
                model[off] = patch[0]
                dest = d/f"read-{i}"
                run([exe,"read",j,7,h,0,len(model),dest])
                check(dest.read_bytes()==model,"reopened bytes differ")
            x = rng.randbytes(cols)
            v = d/"vector"
            v.write_bytes(x)
            dest = d/"result"
            route, compute_ms = run([exe,"matvec",j,7,h,v,dest])
            expected = [sum(signed(b)*signed(t) for b,t in zip(model[i:i+cols],x))
                        for i in range(0,len(model),cols)]
            check(dest.read_bytes()==struct.pack("<"+"q"*rows,*expected),"matvec mismatch")
            run([exe,"read",j,7,h,0,1,dest],fail=True)
            check(dest.read_bytes()==struct.pack("<"+"q"*rows,*expected),"overwrite")
            listing,_ = run([exe,"ls",j,7])
            item = next(csv.DictReader(io.StringIO(listing)))
            check(item["handle"]==h,"handle changed")
            baselines = {}
            for tool, args in [("zstd",["-q","-3","-c"]),("lz4",["-q","-c"])]:
                if shutil.which(tool):
                    p = subprocess.run([tool,*args,str(inp)],capture_output=True,check=True)
                    baselines[tool] = len(p.stdout)
                else:
                    baselines[tool] = None
            print(json.dumps({"case":name,"input_sha256":hashlib.sha256(raw).hexdigest(),
                "logical_B":len(raw),"initial_image_B":int(fields["stored_bytes"]),
                "final_image_B":int(item["stored_bytes"]),"initial_journal_B":initial,
                "journal_growth_B":sum(growth),"journal_bytes_per_changed_byte":sum(growth)/a.updates,
                "update_ms_median":statistics.median(times),"update_ms_min":min(times),
                "update_ms_max":max(times),"put_ms":put_ms,"compute_ms":compute_ms,
                "route":route.splitlines()[0],"whole_file_baselines_B":baselines,
                "verified_updates":a.updates,"verified_rows":rows}),flush=True)
    print("WORKLOAD_PASS")
if __name__=="__main__":
    main()
