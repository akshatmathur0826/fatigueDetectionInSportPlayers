# verify_against_bake.py
#
# Checks the browser renderer against Blender, pose for pose:
#
#     python3 avatar_live/verify_against_bake.py
#
# The two renderers shade differently and always will, so this compares
# silhouettes rather than pixels. A silhouette is decided entirely by the
# skeleton, so if the browser's matches Blender's then the exported clips,
# the fatigue blend and the camera framing are all correct -- and if the rig
# is ever re-exported wrong, this catches it.
#
# Needs Google Chrome. Blender is only needed with --render-refs.

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from server import AvatarServer  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
MAGENTA = np.array([255, 0, 255], dtype=np.int16)   # BGR: blue+red, no green

# Fatigue and clip-time pairs to check. Times are seconds into the 3 s rep:
# 0.0 standing, 1.5 the bottom, 0.75 mid-descent.
PAIRS = [(0, 0.0), (0, 1.5), (50, 1.5), (100, 0.0), (100, 1.5), (100, 0.75)]

# A silhouette match this good means any disagreement is confined to
# antialiased edge pixels; the two renderers antialias differently, so
# demanding more than this would be measuring the wrong thing.
MIN_IOU = 0.985
MAX_CENTROID_PX = 2.0


def silhouette(img: np.ndarray) -> np.ndarray:
    """Foreground mask from an image drawn on the magenta ground."""
    if img.shape[2] == 4:                       # Blender RGBA -> flatten first
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3] * a + MAGENTA * (1.0 - a)).astype(np.uint8)
    d = np.abs(img[:, :, :3].astype(np.int16) - MAGENTA).sum(axis=2)
    return d > 60


def centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return (float(xs.mean()), float(ys.mean())) if len(xs) else (0.0, 0.0)


def shoot(url: str, out: str, w: int, h: int) -> np.ndarray:
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--enable-unsafe-swiftshader",
         "--hide-scrollbars", "--default-background-color=00000000",
         "--virtual-time-budget=15000", "--window-size=%d,%d" % (w, h),
         "--screenshot=%s" % out, url],
        check=True, capture_output=True)
    img = cv2.imread(out, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError("chrome produced no screenshot for %s" % url)
    # Chrome will not go below a 500 px window width, so the shot can be wider
    # than the render. The page pins the canvas to the top-left corner, so the
    # render is always the first w x h pixels.
    return img[:h, :w]


def render_refs(ref_dir: str) -> None:
    spec = ";".join("%d:%s" % (f, t) for f, t in PAIRS)
    subprocess.check_call(
        ["blender", "-b", "--factory-startup", "--python",
         os.path.join(ROOT, "avatar_bake", "fatigue_blender.py"),
         "--", "--refs", spec, "--out", ref_dir],
        stdout=subprocess.DEVNULL)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", default=os.path.join(HERE, "_refs"),
                    help="where the Blender reference stills live")
    ap.add_argument("--render-refs", action="store_true",
                    help="re-render the references in Blender first")
    ap.add_argument("--keep", action="store_true",
                    help="keep the browser screenshots for inspection")
    args = ap.parse_args()

    if args.render_refs or not os.path.isdir(args.ref_dir):
        os.makedirs(args.ref_dir, exist_ok=True)
        print("rendering Blender references...")
        render_refs(args.ref_dir)

    import json
    with open(os.path.join(HERE, "scene.json"), encoding="utf-8") as f:
        meta = json.load(f)
    w, h = meta["width"], meta["height"]

    srv = AvatarServer(port=0)
    base = srv.start().rsplit("/", 1)[0]
    time.sleep(0.3)

    shot_dir = args.ref_dir if args.keep else tempfile.mkdtemp()
    print("%-18s %8s %10s %s" % ("fatigue / time", "IoU", "centroid", ""))
    worst = 1.0
    failures = 0
    try:
        for pct, t in PAIRS:
            ref_path = os.path.join(args.ref_dir,
                                    "_ref_f%03d_t%04d.png" % (pct, round(t * 1000)))
            ref = cv2.imread(ref_path, cv2.IMREAD_UNCHANGED)
            if ref is None:
                print("missing reference %s -- run with --render-refs"
                      % os.path.basename(ref_path))
                return 1

            url = "%s/index.html?still&f=%d&t=%s" % (base, pct, t)
            shot = shoot(url, os.path.join(shot_dir, "shot_f%03d_t%04d.png"
                                           % (pct, round(t * 1000))), w, h)

            a, b = silhouette(ref), silhouette(shot)
            inter = np.logical_and(a, b).sum()
            union = np.logical_or(a, b).sum()
            iou = inter / union if union else 0.0
            ca, cb = centroid(a), centroid(b)
            off = float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]))

            ok = iou >= MIN_IOU and off <= MAX_CENTROID_PX
            failures += 0 if ok else 1
            worst = min(worst, iou)
            print("%-18s %8.4f %8.2f px  %s"
                  % ("%d%% / %.2fs" % (pct, t), iou, off,
                     "ok" if ok else "MISMATCH"))
    finally:
        srv.stop()

    print("\nworst IoU %.4f over %d poses" % (worst, len(PAIRS)))
    if failures:
        print("VERDICT: FAIL -- %d pose(s) disagree with the bake" % failures)
        return 1
    print("VERDICT: PASS -- browser matches Blender within antialiasing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
