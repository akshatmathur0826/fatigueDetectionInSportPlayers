# pack_frames.py
#
# Step 3 of the bake: fold the rendered PNG sequences into one contiguous
# uint8 BGRA array plus a manifest.
#
# The renderer memory-maps this array, so frames cost no resident memory --
# the OS page cache keeps the hot clips in RAM and evicts the rest. Decoding
# ~340 PNGs on every startup instead would add seconds to init and stutter
# the capture loop.

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    FRAMES_DIR, FRAMES_NPY, MANIFEST_JSON, PACK_DIR, PACK_SCALE,
)


def load_clip(name):
    d = os.path.join(FRAMES_DIR, name)
    files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
    if not files:
        raise RuntimeError("no frames rendered for clip %r" % name)

    frames = []
    for fn in files:
        img = cv2.imread(os.path.join(d, fn), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError("unreadable frame %s" % fn)
        if img.shape[2] == 3:                       # no alpha -> fully opaque
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        frames.append(img)
    return frames


def main(scale: float = PACK_SCALE):
    with open(os.path.join(FRAMES_DIR, "clips.json"), "r", encoding="utf-8") as f:
        clips = json.load(f)

    os.makedirs(PACK_DIR, exist_ok=True)

    order = ["idle"] + [k for k in clips["clips"] if k != "idle"]
    all_frames = []
    index = {}

    for name in order:
        frames = load_clip(name)
        src = clips["clips"][name]
        index[name] = {
            "start": len(all_frames),
            "count": len(frames),
            "loop": src.get("loop", False),
            "wav": src.get("wav"),
            "text": src.get("text"),
            # The renderer keys squat handling off these, so they have to
            # survive the repack rather than being dropped here.
            "squat": src.get("squat", False),
            "reps": src.get("reps"),
        }
        all_frames.extend(frames)
        print(f"  {name:46s} {len(frames):3d} frames")

    h, w = all_frames[0].shape[:2]
    if scale != 1.0:
        w, h = int(round(w * scale)), int(round(h * scale))
        all_frames = [cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
                      for f in all_frames]

    arr = np.stack(all_frames, axis=0)
    np.save(FRAMES_NPY, arr)

    manifest = {
        "fps": clips["fps"],
        "width": w,
        "height": h,
        "frames": int(arr.shape[0]),
        "clips": index,
        # Rep timing the renderer needs to pace the exercise.
        "squat": clips.get("squat", {}),
    }
    with open(MANIFEST_JSON, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    mb = arr.nbytes / (1024 * 1024)
    print(f"[pack] {arr.shape[0]} frames at {w}x{h} -> {FRAMES_NPY} ({mb:.1f} MB)")
    print(f"[pack] wrote {MANIFEST_JSON}")


if __name__ == "__main__":
    s = PACK_SCALE
    if "--scale" in sys.argv:
        s = float(sys.argv[sys.argv.index("--scale") + 1])
    main(scale=s)
