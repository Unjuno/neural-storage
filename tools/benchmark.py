#!/usr/bin/env python3
"""Reproducible size-only comparison, including all archive overhead."""
import argparse
import pathlib
import random
import shutil
import subprocess
import tempfile

p = argparse.ArgumentParser()
p.add_argument('binary', type=pathlib.Path)
p.add_argument('--bytes', type=int, default=131072)
p.add_argument('--train-pages', type=int, default=16)
a = p.parse_args()
if a.bytes < 1 or a.train_pages < 0:
    p.error('positive --bytes and nonnegative --train-pages required')
exe = str(a.binary.resolve())
N = a.bytes
rng = random.Random(2026)
text = b'GPU storage: each independent page can be decoded using its model and entropy-coded data.\n'
cases = {
    'zeros': bytes(N),
    'periodic-8': bytes(i % 8 for i in range(N)),
    'repeated-text': (text * ((N + len(text)-1)//len(text)))[:N],
    'pseudorandom': bytes(rng.randrange(256) for _ in range(N)),
}
with tempfile.TemporaryDirectory() as td:
    print('case,original_bytes,nse_bytes,zstd3_bytes,neural_pages')
    for name, data in cases.items():
        root = pathlib.Path(td)
        source = root / (name + '.bin'); source.write_bytes(data)
        dest = root / (name + '.nse'); restored = root / (name + '.restored')
        info = subprocess.check_output([exe,'pack',str(source),str(dest),str(a.train_pages)],text=True)
        fields = dict(line.split('=',1) for line in info.splitlines())
        subprocess.run([exe,'verify',str(dest)],check=True,stdout=subprocess.DEVNULL)
        subprocess.run([exe,'unpack',str(dest),str(restored)],check=True)
        if restored.read_bytes() != data:
            raise RuntimeError('round trip failed: ' + name)
        z = 'NA'
        if shutil.which('zstd'):
            z = len(subprocess.check_output(['zstd','-q','-3','-c',str(source)]))
        print(f'{name},{N},{dest.stat().st_size},{z},{fields["neural_pages"]}')
