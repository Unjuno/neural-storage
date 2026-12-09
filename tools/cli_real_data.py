#!/usr/bin/env python3
"""Independent process-boundary acceptance and equivalent-page size comparator.
Only checked-in source/docs and generated test data, no external/user files.
"""
import hashlib
import pathlib
import struct
import subprocess
import sys
import tempfile
import zlib

exe = pathlib.Path(sys.argv[1]).resolve()
root = pathlib.Path(sys.argv[2]).resolve()

def call(*args, fail=False):
    p = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, timeout=120)
    if (p.returncode == 0) == fail:
        raise RuntimeError(f"unexpected CLI status {p.returncode}: {args[0]} {p.stderr}")
    return p.stdout

def fields(s):
    return dict(line.split("=", 1) for line in s.splitlines() if "=" in line)

def comparator(data):
    # Independently encode each 4 KiB block with zlib/DEFLATE level 3,
    # raw fallback, CRC32 and explicit header/descriptor accounting equal
    # to NSEIMG1's fixed 64-byte header and 24-byte/page descriptor.
    # This is a size baseline, not an interoperable NSE image or fsync service.
    entries = []
    for i in range(0, len(data), 4096):
        page = data[i:i+4096]
        coded = zlib.compress(page, 3)
        raw = len(coded) >= len(page)
        entries.append((page if raw else coded, raw, zlib.crc32(page)))
    restored = []
    for payload, raw, crc in entries:
        out = payload if raw else zlib.decompress(payload)
        if zlib.crc32(out) != crc:
            raise RuntimeError("baseline CRC mismatch")
        restored.append(out)
    if b"".join(restored) != data:
        raise RuntimeError("baseline roundtrip mismatch")
    return 64 + 24*len(entries) + sum(len(p) for p, _, _ in entries), 64 + 24*len(entries) + len(data)

def check(ok):
    if not ok:
        raise RuntimeError('CLI oracle mismatch')

def signed(b):
    return b if b < 128 else b-256

print(f"# CLI_REAL_DATA_AND_BLOCK_COMPARATOR zlib={zlib.ZLIB_RUNTIME_VERSION} level=3 page=4096")
with tempfile.TemporaryDirectory(prefix="nse-cli-real-") as td:
    d = pathlib.Path(td)
    for i, name in enumerate(("src/archive.cpp", "docs/direct-compute.md")):
        data = (root/name).read_bytes()
        if not 4096 < len(data) <= 131072:
            raise RuntimeError("corpus size outside bounds")
        journal, src, out, patch, vector, result = [d/f"{i}-{p}" for p in ("journal", "input", "read", "patch", "vector", "result")]
        src.write_bytes(data)
        call("init", journal)
        info = fields(call("put", journal, 7, 1, len(data), src))
        h = info["handle"]
        call("read", journal, 7, h, 0, len(data), out)
        check(out.read_bytes() == data)
        # Independent commands always reopen the journal; output exclusivity.
        call("read", journal, 7, h, 0, len(data), out, fail=True)
        check(out.read_bytes() == data)
        before = journal.read_bytes()
        patch.write_bytes(b"changed bytes 123")
        call("write", journal, 7, h, len(data)-1, patch, fail=True)
        check(journal.read_bytes() == before)
        call("write", journal, 7, h, 4094, patch)
        updated = data[:4094] + patch.read_bytes() + data[4094+len(patch.read_bytes()):]
        call("read", journal, 7, h, 4090, 24, d/f"{i}-segment")
        check((d/f"{i}-segment").read_bytes() == updated[4090:4114])
        x = bytes((j*73+11)&255 for j in range(len(data)))
        vector.write_bytes(x)
        call("matvec", journal, 7, h, vector, result)
        check(result.read_bytes() == struct.pack("<q",sum(signed(a)*signed(b) for a,b in zip(updated,x))))
        call("grant", journal, 7, h, 11, 1)
        call("read", journal, 11, h, 4090, 24, d/f"{i}-guest")
        check((d/f"{i}-guest").read_bytes() == updated[4090:4114])
        call("revoke", journal, 7, h, 11)
        call("read", journal, 11, h, 0, 1, d/f"{i}-denied", fail=True)
        check(not (d/f"{i}-denied").exists())
        opt = fields(call("optimize", journal, 7, h))
        call("read", journal, 7, h, 0, len(data), d/f"{i}-final")
        check((d/f"{i}-final").read_bytes() == updated)
        z, raw = comparator(data)
        print(f"CLI_CORPUS name={name} sha256={hashlib.sha256(data).hexdigest()} logical_B={len(data)} "
              f"nse_image_B={info['stored_bytes']} raw_image_B={raw} deflate_block_B={z} "
              f"journal_after_workflow_B={journal.stat().st_size} final_image_B={opt['stored_bytes']} verified=1", flush=True)
print("CLI real data: independent reopen, exact ranges/update/matvec, failure rollback, rights and overwrite guard PASS")
