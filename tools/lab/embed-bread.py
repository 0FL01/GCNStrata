"""Pin the private release inputs before assembling the host-only constant section."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

folder = Path(sys.argv[1])
with tempfile.TemporaryDirectory(dir='.') as tmp:
    for name, expected in (
        ('adapter_model.safetensors', '80c157a3c2c81e1f33a69d458b859f96c13abc7b1a2551ce38edc3a5bbfbcd55'),
        ('LICENSE.md', 'd828044bd2863761f65cecaacb2a3a98119af9dc1ac4bd8b31d3d1e12b436d81'),
    ):
        dest = Path(tmp, name)
        shutil.copyfile(folder / name, dest)
        if subprocess.check_output(['b3sum', '--num-threads', '0', '--no-names', dest], text=True).strip() != expected:
            sys.exit(f'error: Bread v5 BLAKE3 mismatch: {name}')
    subprocess.run([sys.argv[2], '-x', 'assembler', '-c', '-', '-o', 'bread.o'], check=True,
                   input=f'''
.section .rodata.nemo_bread,"a",@progbits
.balign 64
.global nemo_bread_data
.type nemo_bread_data,@object
nemo_bread_data:
.incbin "{tmp}/adapter_model.safetensors"
.size nemo_bread_data, .-nemo_bread_data
.incbin "{tmp}/LICENSE.md"
.section .note.GNU-stack,"",@progbits
'''.encode())
