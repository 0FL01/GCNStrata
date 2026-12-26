"""Nemo input pins. Never trust a cached stat or a client-provided proof."""
import json
import os
import socket
import stat
import subprocess
import sys

H5_B3 = '6eccc311a78e87ad7e3600631dd59a931a4ef98776aff58593badec4e3b27e49'
STEERING_B3 = 'b0a2512736e4aa9116c32afc72101f60f1ddb5dc984ad3cb35be59f1475740eb'
VISION_B3 = '1a00cf52fc91cb5e2cef3af58df819c82acd385a380d104ccda2fd7e0b4ffdf5'
CONFIGS = '/src/configs'
# Versioned copy of the system package inside the guard-verified read-only frontend.
RELEASE_B3 = '/src/serve/nemo/b3sum'


def stamp(st):
    if not stat.S_ISREG(st.st_mode):
        raise ValueError('not a regular weight file')
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def leased(expected, identity):
    # Only the guard's read-only config bind, never a CLI argument or env var.
    # Each connection gets a fresh F_GETLEASE check, no request/control channel.
    if not os.path.isdir(CONFIGS) or not os.statvfs(CONFIGS).f_flag & os.ST_RDONLY:
        return False
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer:
        peer.settimeout(3)
        try:
            peer.connect(CONFIGS + '/.weight-proof.sock')
        except (FileNotFoundError, ConnectionRefusedError):
            return False
        pins = json.loads(peer.recv(1024))
    if not isinstance(pins, dict) or expected in pins and pins[expected] != identity:
        raise ValueError('weight lease mismatch')
    return expected in pins


def verify_open(file, expected):
    fd = file.fileno()
    before = stamp(os.fstat(fd))
    reused = leased(expected, before)
    if not reused:
        # Regular fd, not stdin: the system CLI needs mmap for multicore.
        tool = RELEASE_B3 if os.path.isfile(RELEASE_B3) else 'b3sum'
        cmd = [tool, '--num-threads', '0', '--raw', f'/proc/self/fd/{fd}']
        result = subprocess.run(cmd, pass_fds=(fd,), stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        if result.returncode or result.stdout.hex() != expected:
            raise ValueError('unqualified profile input')
    if stamp(os.fstat(fd)) != before or stamp(os.stat(file.name)) != before:
        raise ValueError('profile input changed')
    if os.path.isfile(RELEASE_B3):
        print('Nemo weight admission', expected[:12], 'lease' if reused else 'blake3', file=sys.stderr, flush=True)
