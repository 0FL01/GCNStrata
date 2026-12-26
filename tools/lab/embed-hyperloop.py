"""Build hyperloop.o in the CMake binary directory (Linux host assembler)."""
import hashlib
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

bridge = Path(sys.argv[1])
snapshot = Path('hyperloop')
snapshot.mkdir(exist_ok=True)
for source, name, digest in (
    (bridge, 'loop_bridge.safetensors', '68bb3af115f267b5b52b15a65757abd4de91806c0d54a1351b192a0be265ef12'),
    (bridge.with_name('lite1.f32'), 'lite1.f32', '044092a3f0513cc3273f90f59dbb3bfe0941dac749d4783842dad8a0df8c1db8'),
    (bridge.with_name('LICENSE.md'), 'LICENSE.md', '6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b'),
):
    with tempfile.NamedTemporaryFile(dir=snapshot, delete=False) as copy, source.open('rb') as src:
        shutil.copyfileobj(src, copy)
    dest = Path(copy.name)
    dest.chmod(0o444)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
        dest.unlink()
        sys.exit(f'error: Hyperloop SHA256 mismatch: {source}')
    if name == 'loop_bridge.safetensors':
        # D17 injection-only recipe. Keep the input immutable and verify it
        # above. The existing READY and cache keys identify the materialized
        # bridge, so its [8,3] step table must describe the executed graph.
        image = bytearray(dest.read_bytes())
        struct.pack_into('<24f', image, 368 + 9216 * 4, *([1.] * 24))
        dest.chmod(0o600)
        dest.write_bytes(image)
        dest.chmod(0o444)
        actual = subprocess.check_output(['b3sum', '--num-threads', '0', '--no-names', dest], text=True)
        if actual.strip() != '34d19e42a56b18b1e43ec00916293767db15d6ed90225bc48b9a4b321ad6ed30':
            sys.exit('error: incorrect D17 identity-scale bridge')
    dest.replace(snapshot / name)

# Keep the attribution in the same section, outside the adapter symbol extent.
subprocess.run([sys.argv[2], '-x', 'assembler', '-c', '-', '-o', 'hyperloop.o'], check=True, input=b'''
.section .rodata.nemo_loop,"a",@progbits
.balign 64
.global nemo_loop_data
.type nemo_loop_data,@object
nemo_loop_data:
.incbin "hyperloop/loop_bridge.safetensors"
.incbin "hyperloop/lite1.f32"
.size nemo_loop_data, .-nemo_loop_data
.incbin "hyperloop/LICENSE.md"
.section .note.GNU-stack,"",@progbits
''')
