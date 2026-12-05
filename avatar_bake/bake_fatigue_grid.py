# bake_fatigue_grid.py
#
# Runs INSIDE Blender. Renders the avatar across a grid of fatigue levels so
# the capture app can composite a fatigue-driven avatar into the OpenCV window
# with no browser and no 3D renderer of its own:
#
#   blender -b --factory-startup --python avatar_bake/bake_fatigue_grid.py
#
# Output: avatar3d/fatigue/<clip>/f<level>/<frame>.webp  plus grid.json
#
# WHY A GRID AND NOT A BLEND
#
# Cross-fading two rendered fatigue levels does not work -- the head moves
# several pixels between them, so the blend shows two heads. Picking the
# nearest level outright is fine, provided the steps are small enough that the
# jump is invisible. Measured on this rig, the silhouette edge moves:
#
#     2% step   0.4 px mean, 1.9 px at the 99th percentile
#     5% step   1.7 px mean, 21  px at the 99th percentile
#
# So the squat is baked at 2% steps. Fatigue also moves slowly, so boundary
# crossings are rare as well as small.
#
# The idle loop is baked coarser. It only plays before the set starts and
# during rests, where nobody is watching for a 2 px shift.
#
# WEBP, NOT PNG
#
# Alpha survives WebP losslessly (verified: max alpha error 0) while the colour
# channels compress ~60x. That turns a 10 GB raw grid into about 95 MB, and it
# decodes in under 2 ms, which the capture loop can afford.

import json
import math
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake_blender as bake  # noqa: E402
import fatigue_blender as fat  # noqa: E402
from common import (  # noqa: E402
    BODY_YAW_DEG, BUILD_DIR, FPS, IDLE_SECONDS, RENDER_H, RENDER_W, ROOT,
    SQUAT_REP_FRAMES, SQUAT_REP_S,
)

OUT_DIR = os.path.join(BUILD_DIR, "fatigue")
GRID_JSON = os.path.join(OUT_DIR, "grid.json")

SQUAT_STEP_PCT = 2          # 51 levels
IDLE_STEP_PCT = 10          # 11 levels
WEBP_QUALITY = 90


def squat_breath(t):
    # Must match export_live_glb.py: lungs empty at the top, full at the
    # bottom, so the avatar inhales down and exhales up.
    return -math.cos(2.0 * math.pi * t / SQUAT_REP_S)


def setup_webp():
    img = bpy.context.scene.render.image_settings
    img.file_format = "WEBP"
    img.color_mode = "RGBA"
    img.quality = WEBP_QUALITY


def bake_clip(arm, meshes, name, n_frames, step_pct, pose_fn):
    levels = list(range(0, 101, step_pct))
    total = len(levels) * n_frames
    done = 0
    for pct in levels:
        d = os.path.join(OUT_DIR, name, "f%03d" % pct)
        os.makedirs(d, exist_ok=True)
        for i in range(n_frames):
            t = i / float(FPS)
            pose_fn(t, pct / 100.0)
            fat.fatigue_face(meshes, pct / 100.0)
            bpy.context.view_layer.update()
            bpy.context.scene.render.filepath = os.path.join(d, "%03d.webp" % i)
            bpy.ops.render.render(write_still=True)
            done += 1
        print("[grid] %s f%03d  (%d/%d frames)" % (name, pct, done, total),
              flush=True)
    return levels


def main():
    bake.reset_scene()
    arm = bake.import_character()
    bake.prepare_bones(arm)
    meshes = bake.morph_meshes()

    arm.rotation_mode = "XYZ"
    arm.rotation_euler = (0.0, 0.0, math.radians(BODY_YAW_DEG))
    bake.relax_arms(arm)
    bpy.context.view_layer.update()

    lo, hi = bake.character_bounds()
    bake.setup_camera(lo, hi)
    bake.setup_lighting()
    bake.setup_render()
    setup_webp()
    bake.setup_leg_ik(arm)

    os.makedirs(OUT_DIR, exist_ok=True)
    n_idle = int(round(IDLE_SECONDS * FPS))

    squat_levels = bake_clip(
        arm, meshes, "squat", SQUAT_REP_FRAMES, SQUAT_STEP_PCT,
        lambda t, f: fat.fatigue_pose(arm, t, f, breath=squat_breath(t)))
    idle_levels = bake_clip(
        arm, meshes, "idle", n_idle, IDLE_STEP_PCT,
        lambda t, f: fat.fatigue_idle_pose(arm, t, f, IDLE_SECONDS))

    grid = {
        "width": RENDER_W, "height": RENDER_H, "fps": FPS,
        "clips": {
            "squat": {"frames": SQUAT_REP_FRAMES, "seconds": SQUAT_REP_S,
                      "levels": squat_levels},
            "idle": {"frames": n_idle, "seconds": IDLE_SECONDS,
                     "levels": idle_levels},
        },
    }
    with open(GRID_JSON, "w", encoding="utf-8") as f:
        json.dump(grid, f, indent=2)
    print("[grid] wrote %s" % os.path.relpath(GRID_JSON, ROOT))


if __name__ == "__main__":
    main()
