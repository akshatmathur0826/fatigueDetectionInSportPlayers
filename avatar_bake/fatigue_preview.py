# fatigue_preview.py
#
# Renders the avatar at a range of fatigue levels and lays them out on one
# contact sheet, so the fatigue-to-posture mapping can be judged by eye:
#
#     python3 avatar_bake/fatigue_preview.py
#     python3 avatar_bake/fatigue_preview.py --levels 0,25,50,75,100
#
# This answers one question and no others: does the avatar at high fatigue
# actually look tired next to the avatar at zero? Nothing downstream is worth
# building until it does.
#
# Requires blender on PATH. The posture mapping itself lives in
# fatigue_blender.py; this file only drives it and assembles the sheet.

import argparse
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BODY_YAW_DEG, FRAMES_DIR, ROOT  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# Mid grey, so both the dark hair and the light shirt stay visible against it.
# The real frames composite over live camera video, which is busier than this;
# a flat ground makes the silhouette easier to compare level to level.
BACKDROP = 90

PHASES = ("standing", "bottom")
LABEL_H = 34
PAD = 8


def composite(path: str) -> np.ndarray:
    """Flatten one RGBA still onto the flat backdrop."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError("could not read %s" % path)
    if img.shape[2] == 3:
        return img
    a = img[:, :, 3:4].astype(np.float32) / 255.0
    fg = img[:, :, :3].astype(np.float32)
    return (fg * a + BACKDROP * (1.0 - a)).astype(np.uint8)


def label(img: np.ndarray, text: str) -> np.ndarray:
    """Caption strip above a tile."""
    h, w = img.shape[:2]
    strip = np.full((LABEL_H, w, 3), 32, dtype=np.uint8)
    cv2.putText(strip, text, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([strip, img])


def build_sheet(out_dir: str, levels: list[int]) -> np.ndarray:
    rows = []
    for phase in PHASES:
        tiles = []
        for pct in levels:
            path = os.path.join(out_dir, "_fatigue_%03d_%s.png" % (pct, phase))
            tile = label(composite(path), "%s  |  fatigue %d%%" % (phase, pct))
            tiles.append(tile)
            tiles.append(np.full((tile.shape[0], PAD, 3), 20, dtype=np.uint8))
        rows.append(np.hstack(tiles[:-1]))
        rows.append(np.full((PAD, rows[-1].shape[1], 3), 20, dtype=np.uint8))
    return np.vstack(rows[:-1])


# The variant sheet crops to the head and scales up -- eyelids are a handful
# of pixels in a full-body frame, so an uncropped comparison shows nothing.
#
# The crop is found from the alpha channel rather than fixed, because the head
# drops several centimetres as fatigue rises: any constant crop that frames the
# face at 0% cuts the forehead off at 100%.
HEAD_BAND = 0.26        # fraction of frame height, measured down from the crown
HEAD_WIDTH = 0.42       # fraction of frame width, centred on the head
HEAD_ZOOM = 2.6


def head_crop(path: str) -> np.ndarray:
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError("could not read %s" % path)
    img = composite(path)
    h, w = img.shape[:2]

    rows = np.where((raw[:, :, 3] > 32).any(axis=1))[0] if raw.shape[2] == 4 \
        else np.array([0])
    top = int(rows[0]) if len(rows) else 0

    band = int(h * HEAD_BAND)
    y0, y1 = max(0, top - 4), min(h, top + band)

    cols = np.where((raw[y0:y1, :, 3] > 32).any(axis=0))[0] if raw.shape[2] == 4 \
        else np.array([0, w - 1])
    cx = int((cols[0] + cols[-1]) * 0.5) if len(cols) else w // 2
    half = int(w * HEAD_WIDTH * 0.5)
    x0, x1 = max(0, cx - half), min(w, cx + half)

    crop = img[y0:y1, x0:x1]
    return cv2.resize(crop, None, fx=HEAD_ZOOM, fy=HEAD_ZOOM,
                      interpolation=cv2.INTER_CUBIC)


def build_eyelid_sheet(out_dir: str, values: list[float]) -> np.ndarray:
    tiles = []
    for v in values:
        path = os.path.join(out_dir, "_eyelid_%03d.png" % round(v * 100))
        tiles.append(label(head_crop(path), "eyelids %.2f" % v))
        tiles.append(np.full((tiles[-1].shape[0], PAD, 3), 20, dtype=np.uint8))
    return np.hstack(tiles[:-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="0,50,100",
                    help="comma-separated fatigue percentages (default 0,50,100)")
    ap.add_argument("--out", default=FRAMES_DIR,
                    help="where to write the stills and the sheet")
    ap.add_argument("--yaw", type=float, default=BODY_YAW_DEG,
                    help="body yaw in degrees; defaults to the bake's %.0f"
                         % BODY_YAW_DEG)
    ap.add_argument("--eyelids", default=None,
                    help="render eyelid variants at the top fatigue level "
                         "instead of the sweep, e.g. --eyelids 0,0.2,0.4,0.6")
    ap.add_argument("--no-render", action="store_true",
                    help="rebuild the sheet from stills already on disk")
    args = ap.parse_args()

    levels = [int(s) for s in args.levels.split(",") if s.strip()]

    if not args.no_render:
        if shutil.which("blender") is None:
            print("error: 'blender' not found on PATH")
            return 1
        cmd = [
            "blender", "-b", "--factory-startup",
            "--python", os.path.join(HERE, "fatigue_blender.py"),
            "--", "--levels", ",".join(str(n) for n in levels),
            "--out", args.out, "--yaw", str(args.yaw),
        ]
        if args.eyelids:
            cmd += ["--eyelid-variants", args.eyelids]
        subprocess.check_call(cmd)

    if args.eyelids:
        vals = [float(x) for x in args.eyelids.split(",") if x.strip()]
        sheet = build_eyelid_sheet(args.out, vals)
        sheet_path = os.path.join(args.out, "_eyelid_sheet.png")
        caption = "cropped to the head; all at the top fatigue level."
    else:
        sheet = build_sheet(args.out, levels)
        sheet_path = os.path.join(args.out, "_fatigue_sheet.png")
        caption = "top row is between reps, bottom row is the bottom of the rep."
    cv2.imwrite(sheet_path, sheet)

    print("\nwrote %s  (%dx%d)"
          % (os.path.relpath(sheet_path, ROOT), sheet.shape[1], sheet.shape[0]))
    print(caption)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
