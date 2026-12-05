# build.py
#
# One-shot rebuild of the baked avatar. Run after changing the spoken lines in
# common.py, the framing/lighting, or the idle animation:
#
#     python3 avatar_bake/build.py
#
# Requires: blender on PATH (brew install --cask blender) and edge-tts.

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BUILD_DIR, GLB_PATH, ROOT  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def main() -> int:
    if not os.path.exists(GLB_PATH):
        print("error: missing %s" % GLB_PATH)
        return 1
    for cmd in ("blender", "edge-tts"):
        if not have(cmd):
            print("error: %r not found on PATH" % cmd)
            return 1

    print("=" * 62)
    print("1/3  audio + lip-sync cues")
    print("=" * 62)
    subprocess.check_call([sys.executable,
                           os.path.join(HERE, "prepare_audio.py")] + sys.argv[1:])

    print("\n" + "=" * 62)
    print("2/3  rendering frames in Blender")
    print("=" * 62)
    subprocess.check_call([
        "blender", "-b", "--factory-startup",
        "--python", os.path.join(HERE, "bake_blender.py"),
    ])

    print("\n" + "=" * 62)
    print("3/3  packing frames")
    print("=" * 62)
    subprocess.check_call([sys.executable, os.path.join(HERE, "pack_frames.py")])

    print("\nbaked avatar written to %s" % os.path.relpath(BUILD_DIR, ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
