"""Add a training-key alias to a verified adapter in a separate new file.

Use a private working copy. Preserve the relative import layout. This
creates a distinct implementation and does not satisfy any original
launcher's digest check. Never install it in an authenticated workflow.
"""
import argparse
import hashlib
from pathlib import Path

# Approved public copies, default followed by tuned.
KNOWN = (
    "04000c51ee842840b84c3b7adbfaeacc744a1658ad848c2ec143bc6c10fa08cc",
    "e33d546561586ab14f34a46100e335dd8b126bead11dcba77bbd3a68ea889c77",
)

def insert_alias(buf):
    anchor = b'"q": d["qseqs"].long()}'
    if buf.count(anchor) != 1:
        raise ValueError("unexpected adapter format")
    return buf.replace(anchor, b'"qseqs": d["qseqs"].long(), ' + anchor)

def verified(buf):
    if hashlib.sha256(buf).hexdigest() not in KNOWN:
        raise ValueError("unknown adapter digest")
    return insert_alias(buf)

def self_test():
    toy = b'return {"q": d["qseqs"].long()}'
    want = b'return {"qseqs": d["qseqs"].long(), "q": d["qseqs"].long()}'
    if insert_alias(toy) != want:
        raise AssertionError("alias absent")
    for fn, value in [(insert_alias, b""), (insert_alias, toy + toy), (verified, toy)]:
        try:
            fn(value)
        except ValueError:
            continue
        raise AssertionError("unsafe input accepted")
    print("Synthetic alias and rejection checks passed")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--source", type=Path)
    p.add_argument("--dest", type=Path)
    a = p.parse_args()
    if a.self_test and not a.source and not a.dest:
        self_test()
    elif not a.self_test and a.source and a.dest:
        if (a.source.is_symlink() or a.dest.is_symlink() or a.dest.exists()
                or a.dest.suffix != ".py" or a.dest.parent.resolve() != a.source.parent.resolve()):
            p.error("use a new sibling Python file in a separate working copy")
        data = verified(a.source.read_bytes())
        with a.dest.open("xb") as f:
            f.write(data)
        print(hashlib.sha256(data).hexdigest())
    else:
        p.error("choose --self-test alone or supply both paths")
