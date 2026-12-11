#!/usr/bin/env python3
"""Export one finished capture from an already verified owned container.

The runtime invocation accepts only numeric host uid/gid. The mount and leaf
paths are fixed; no recursive chown, symlinks, hard links or other paths enter
the mutation set. The parent driver verifies the container and bind identity.
"""
import json
import os
import re
import stat
import sys

CAPTURE_ROOT = "/strata-mtp-capture"
CAPTURE_LEAF = "capture"


def require(value, message):
    if not value:
        raise RuntimeError(message)


def export_owned_capture(root, uid, gid, writer_uid=0):
    """Validate every fd before mutating any; root/writer_uid vary only in CPU tests."""
    require(type(uid) is int and type(gid) is int and 0 <= uid < 2**32 - 1 and 0 <= gid < 2**32 - 1,
            "invalid host ownership")
    fds = []
    try:
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        fds.append(root_fd)
        root_st = os.fstat(root_fd)
        require(root_st.st_uid == uid and stat.S_IMODE(root_st.st_mode) == 0o700,
                "capture bind is not the private host-owned directory")
        require(os.listdir(root_fd) == [CAPTURE_LEAF], "capture bind contains unexpected entries")
        leaf_fd = os.open(CAPTURE_LEAF, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
        fds.append(leaf_fd)
        leaf_st = os.fstat(leaf_fd)
        require(leaf_st.st_uid == writer_uid and leaf_st.st_dev == root_st.st_dev and
                stat.S_IMODE(leaf_st.st_mode) == 0o700, "capture leaf has unexpected ownership or device")
        entries = sorted(os.listdir(leaf_fd))
        require(1 <= len(entries) <= 1 + 3 * 64 and "manifest.json" in entries, "capture file count is invalid")
        opened = []
        total_bytes = 0
        for name in entries:
            match = re.fullmatch(r"sample-(\d{4})\.(json|hn\.f32|h2\.f32)", name)
            require(name == "manifest.json" or (match is not None and int(match[1]) < 64),
                    "unexpected capture basename")
            before = os.stat(name, dir_fd=leaf_fd, follow_symlinks=False)
            require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_uid == writer_uid and
                    before.st_dev == root_st.st_dev, "capture entry is not a private regular file")
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=leaf_fd)
            fds.append(fd)
            now = os.fstat(fd)
            require((now.st_dev, now.st_ino, now.st_uid, now.st_nlink, now.st_size) ==
                    (before.st_dev, before.st_ino, before.st_uid, before.st_nlink, before.st_size),
                    "capture entry changed during validation")
            limit = 262144 if name.endswith(".f32") else 16384
            require(0 < now.st_size <= limit, "capture file size is out of bounds")
            opened.append(fd)
            total_bytes += now.st_size
        # No file or directory is modified until the entire bounded set passes.
        for fd in opened:
            os.fchown(fd, uid, gid)
            os.fchmod(fd, 0o600)
        os.fchown(leaf_fd, uid, gid)
        os.fchmod(leaf_fd, 0o700)
        return {"status": "OWNED_CAPTURE_EXPORTED", "uid": uid, "gid": gid,
                "root_device": root_st.st_dev, "root_inode": root_st.st_ino,
                "leaf_inode": leaf_st.st_ino, "regular_files": len(opened), "total_bytes": total_bytes,
                "scope": "one fixed leaf and validated regular singly-linked files"}
    finally:
        for fd in reversed(fds):
            os.close(fd)


def main():
    require(len(sys.argv) == 3, "expected only numeric host uid and gid")
    result = export_owned_capture(CAPTURE_ROOT, int(sys.argv[1]), int(sys.argv[2]))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
