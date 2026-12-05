# run_avatar.py
#
# Standalone preview for the baked avatar -- no OAK-D required.
#
#   python3 run_avatar.py            # idle loop, press 1-4 to speak a line
#   python3 run_avatar.py "text"     # speak one line and exit
#
# The avatar renders with an alpha channel so it can be composited onto the
# camera feed; this preview draws it over a checkerboard so the cut-out is
# visible.

import os
import sys
import time

import cv2
import numpy as np

from avatar_rendered import AvatarNotBakedError, AvatarRenderer

ROOT = os.path.dirname(os.path.abspath(__file__))
WIN = "Avatar preview"


def checkerboard(h: int, w: int, square: int = 16) -> np.ndarray:
    ys = (np.arange(h) // square)[:, None]
    xs = (np.arange(w) // square)[None, :]
    return np.where(((ys + xs) % 2) == 0, 70, 100).astype(np.uint8)[..., None] \
        .repeat(3, axis=2)


def composite(frame: np.ndarray, bg: np.ndarray) -> np.ndarray:
    if frame.shape[2] == 3:
        return frame.copy()
    a = frame[:, :, 3:4].astype(np.float32) / 255.0
    return (frame[:, :, :3].astype(np.float32) * a
            + bg.astype(np.float32) * (1.0 - a)).astype(np.uint8)


def main() -> int:
    try:
        avatar = AvatarRenderer(root=ROOT)
    except AvatarNotBakedError as e:
        print("error:", e)
        return 1

    lines = [c["text"] for c in avatar.clips.values() if c.get("text")]

    print(f"[preview] {avatar.width}x{avatar.height} @ {avatar.fps:g} fps, "
          f"{avatar.manifest['frames']} baked frames")
    for i, text in enumerate(lines, 1):
        print(f"  press {i} -> {text!r}")
    print("  press q or ESC to quit")

    once = len(sys.argv) > 1
    if once:
        avatar.speak_async(" ".join(sys.argv[1:]))
        spoke_at = time.time()

    bg = checkerboard(avatar.height, avatar.width)
    scale = max(1, int(round(700 / avatar.height)))

    while True:
        out = composite(avatar.get_frame(), bg)
        if scale > 1:
            out = cv2.resize(out, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_LANCZOS4)
        cv2.imshow(WIN, out)

        key = cv2.waitKey(int(1000 / avatar.fps)) & 0xFF
        if key in (27, ord("q")):
            break
        if ord("1") <= key <= ord("9"):
            i = key - ord("1")
            if i < len(lines):
                avatar.speak_async(lines[i])

        # Only auto-exit in one-shot mode, and only after the line has both
        # finished playing and settled back into idle.
        if once and (time.time() - spoke_at) > 1.0 and not avatar.is_speaking():
            break

        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
