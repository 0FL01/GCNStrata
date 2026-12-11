#!/usr/bin/env python3
"""Transfer only the finished, fixed-directory MoE capture from its owned container."""
import json
import os
import re
import resource
import stat
import sys

CAPTURE_ROOT = '/strata-qwen4-decode-capture'
NAME = re.compile(r'moe-p\d+-d\d+-v\d+-l\d+-w\d+-t[1-8]\.bin')
HC_NAME = re.compile(r'hc-p\d+-d\d+-v\d+-l\d+-h[01]-w\d+-t[1-8]\.bin')
TAPS_NAME = 'dflash2-taps.bin'
TAPS_LIMIT = 384 << 20


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def export(root, uid, gid, writer_uid=0, kind='moe'):
    require(type(uid) is int and type(gid) is int and 0 <= uid < 2**32-1 and 0 <= gid < 2**32-1,
            'Invalid host identity')
    require(kind in ('moe', 'taps', 'hc'), 'Unknown capture kind')
    descriptors = []
    original_limit = None
    try:
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        descriptors.append(directory)
        ds = os.fstat(directory)
        require(ds.st_uid == uid and stat.S_IMODE(ds.st_mode) == 0o700, 'Capture bind ownership changed')
        names = sorted(os.listdir(directory))
        require(0 < len(names) <= (2048 if kind == 'hc' else 163840), 'Invalid bounded capture file count')
        require(kind != 'taps' or names == [TAPS_NAME], 'Tap export requires its one fixed file')
        # Keep every validated inode open until mutation, including large captures.
        # Raise only this process's soft limit within the existing hard limit.
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        needed = len(names) + 32
        require(hard == resource.RLIM_INFINITY or needed <= hard,
                'Capture file descriptors exceed the existing hard limit')
        if soft != resource.RLIM_INFINITY and soft < needed:
            resource.setrlimit(resource.RLIMIT_NOFILE, (needed, hard))
            original_limit = (soft, hard)
        total, files = 0, []
        for name in names:
            require(name == TAPS_NAME if kind == 'taps' else (HC_NAME if kind == 'hc' else NAME).fullmatch(name), 'Unexpected capture entry')
            before = os.stat(name, dir_fd=directory, follow_symlinks=False)
            require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_uid == writer_uid
                    and before.st_dev == ds.st_dev and 0 < before.st_size <= (TAPS_LIMIT if kind == 'taps' else 1 << 20),
                    'Capture is not a bounded singly-linked writer-owned file')
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
            descriptors.append(fd)
            after = os.fstat(fd)
            require((after.st_dev, after.st_ino, after.st_uid, after.st_nlink, after.st_size) ==
                    (before.st_dev, before.st_ino, before.st_uid, before.st_nlink, before.st_size),
                    'Capture changed during export validation')
            files.append(fd)
            total += after.st_size
        require(total <= ((2 if kind == 'hc' else 8) << 30), 'Capture export exceeds its bounded byte limit')
        # All entries are checked before changing any ownership or mode.
        for fd in files:
            os.fchown(fd, uid, gid)
            os.fchmod(fd, 0o600)
        return {'status': 'OWNED_CAPTURE_EXPORTED', 'uid': uid, 'gid': gid,
                'root_device': ds.st_dev, 'root_inode': ds.st_ino, 'files': len(files), 'bytes': total, 'kind': kind}
    finally:
        for fd in reversed(descriptors):
            os.close(fd)
        if original_limit is not None:
            resource.setrlimit(resource.RLIMIT_NOFILE, original_limit)


if __name__ == '__main__':
    require(len(sys.argv) in (3, 4), 'Expected numeric host uid and gid, optional capture kind')
    print(json.dumps(export(CAPTURE_ROOT, int(sys.argv[1]), int(sys.argv[2]),
                            kind=sys.argv[3] if len(sys.argv) == 4 else 'moe')))
