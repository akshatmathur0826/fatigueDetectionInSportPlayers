# export_live_glb.py
#
# Runs INSIDE Blender. Exports the character plus four baked animation clips
# for the live browser renderer:
#
#   blender -b --factory-startup --python avatar_bake/export_live_glb.py
#
# Output: avatar_live/avatar_live.glb
#
# WHY POSES AND NOT PIXELS
#
# The pixel bake cannot represent a continuously varying fatigue level. Frames
# rendered at neighbouring fatigue levels cannot be cross-faded -- the head
# moves several pixels between them, so the blend shows two heads. Blending
# *poses* has no such problem: interpolating two skeletons gives a real pose,
# not a double exposure. So the fatigue sweep moves out of the renderer and
# into the skeleton, and the browser interpolates at runtime.
#
# Each clip is exported twice, at fatigue 0 and at fatigue 1. Everything in
# apply_fatigue() is linear in fatigue, so the browser can reach any level in
# between by weighting the two clips -- no intermediate levels to bake.
#
# TEMPO
#
# Both fatigue variants of a clip are the same length, frame for frame. Fatigue
# selects a blend weight and nothing else, so it cannot alter rep timing even
# in principle -- there is no code path from the fatigue value to a duration.

import json
import math
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake_blender as bake  # noqa: E402
import fatigue_blender as fat  # noqa: E402
from common import (  # noqa: E402
    BODY_YAW_DEG, FPS, FRAME_BOTTOM, IDLE_SECONDS, RENDER_H, RENDER_W, ROOT,
    SQUAT_REP_FRAMES, SQUAT_REP_S,
)

OUT_DIR = os.path.join(ROOT, "avatar_live")
OUT_GLB = os.path.join(OUT_DIR, "avatar_live.glb")
OUT_JSON = os.path.join(OUT_DIR, "scene.json")


def build_action(arm, name, n_frames, pose_fn):
    """
    Keyframe one clip and hand back a named, retained action.

    Frames run 0..n_frames, with the closing frame holding the same pose as
    the first. Two details matter and both bit us once:

      * The clip must start at frame 0. glTF key times come out as frame/fps
        regardless of frame_start, so keying from frame 1 shifts every clip by
        one frame and stretches a 3.000 s rep to 3.042 s. That is a 1.4% tempo
        error in a study whose whole premise is a fixed tempo.

      * The closing frame is what makes the loop seamless; glTF clip length is
        derived from key times, so without it the rep is one frame short and
        jumps at the wrap.
    """
    if arm.animation_data:
        arm.animation_data_clear()

    for i in range(n_frames + 1):
        pose_fn(i / float(FPS))
        bake.keyframe_idle_bones(arm, i)

    action = arm.animation_data.action
    action.name = name
    # The action has to outlive the next clear_animation() call or the export
    # finds nothing; a fake user is what keeps it in the file.
    action.use_fake_user = True
    print("[live] built action %-10s %3d frames (%.2f s)"
          % (name, n_frames + 1, n_frames / float(FPS)))
    return action


def main():
    bake.reset_scene()
    arm = bake.import_character()
    bake.prepare_bones(arm)
    meshes = bake.morph_meshes()

    # Drop any shape-key animation the import brought with it. Otherwise the
    # exporter emits a one-channel morph animation per mesh, which would fight
    # the browser for control of the eyelids.
    bake.clear_animation(arm, meshes)

    arm.rotation_mode = "XYZ"
    arm.rotation_euler = (0.0, 0.0, math.radians(BODY_YAW_DEG))
    bake.relax_arms(arm)
    bpy.context.view_layer.update()

    # Measured HERE, in the relaxed rest pose, before a single clip is built.
    # bake_blender.main() frames its camera at exactly this point, and the
    # bounds move once the character is posed -- measuring them after the
    # clips were built framed the camera on a mid-idle pose and put the
    # browser render 47 px and 2.5% away from the bake.
    lo, hi = bake.character_bounds()

    # The legs are IK-driven, which glTF has no concept of. The exporter's
    # per-frame sampling resolves that: it evaluates the constrained result and
    # writes plain bone rotations, so the browser receives a skeleton that
    # needs no solver.
    bake.setup_leg_ik(arm)

    n_idle = int(round(IDLE_SECONDS * FPS))

    # Chest volume across one rep. -cos puts the lungs empty at the top and
    # full at the bottom, so the avatar inhales through the whole descent and
    # exhales through the whole ascent -- which is the breathing pattern a
    # lifter is taught, and the one the participant is copying.
    #
    # sin() was used here first and is wrong: it fills the lungs at
    # mid-descent, so the avatar starts exhaling on the way DOWN and is still
    # exhaling most of the way up. Nobody breathes like that, and the breathing
    # sound is driven off this same phase, so the error would have been audible
    # as well as visible.
    def squat_breath(t):
        return -math.cos(2.0 * math.pi * t / SQUAT_REP_S)

    build_action(arm, "squat_f0", SQUAT_REP_FRAMES,
                 lambda t: fat.fatigue_pose(arm, t, 0.0, breath=squat_breath(t)))
    build_action(arm, "squat_f1", SQUAT_REP_FRAMES,
                 lambda t: fat.fatigue_pose(arm, t, 1.0, breath=squat_breath(t)))
    build_action(arm, "idle_f0", n_idle,
                 lambda t: fat.fatigue_idle_pose(arm, t, 0.0, IDLE_SECONDS))
    build_action(arm, "idle_f1", n_idle,
                 lambda t: fat.fatigue_idle_pose(arm, t, 1.0, IDLE_SECONDS))

    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = max(SQUAT_REP_FRAMES, n_idle)
    scene.render.fps = FPS

    os.makedirs(OUT_DIR, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_force_sampling=True,       # resolves the leg IK into keys
        export_optimize_animation_size=False,
        export_bake_animation=True,
        export_morph=True,                # eyesClosed drives the eyelids live
        export_morph_animation=False,     # the browser sets the eyelids, not a clip
        export_skins=True,
        export_cameras=False,
        export_lights=False,
        export_apply=False,
    )
    # Camera framing, computed with the same arithmetic setup_camera() uses.
    # Handing the browser the finished numbers keeps one source of truth: if
    # FRAMING changes, a re-export moves the browser camera with it.
    margin = 0.13
    top = hi.z + margin
    bottom = lo.z + FRAME_BOTTOM * (hi.z - lo.z) - margin
    span = top - bottom
    half_fov = math.atan(12.0 / 85.0)      # sensor_height 24 mm, 85 mm lens

    meta = {
        "glb": os.path.basename(OUT_GLB),
        "fps": FPS,
        "width": RENDER_W,
        "height": RENDER_H,
        "camera": {
            "yfov_deg": math.degrees(half_fov * 2.0),
            "distance": (span * 0.5) / math.tan(half_fov),
            "height": (top + bottom) * 0.5,
        },
        "clips": {
            # breath_phase shifts the airflow curve the sound is built from,
            # so it always matches the chest movement that was baked.
            # Airflow is cos(2*pi*(t - phase)/seconds): positive is inhaling.
            "squat": {"fresh": "squat_f0", "spent": "squat_f1",
                      "seconds": SQUAT_REP_S, "loop": True,
                      "breath_phase": SQUAT_REP_S * 0.25},
            "idle": {"fresh": "idle_f0", "spent": "idle_f1",
                     "seconds": IDLE_SECONDS, "loop": True,
                     "breath_phase": 0.0},
        },
        "eyelid_close_at_full_fatigue": fat.FAT_EYELID_CLOSE,
        "eyelid_shape_key": "eyesClosed",
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    size_mb = os.path.getsize(OUT_GLB) / (1024 * 1024)
    print("[live] wrote %s (%.1f MB)" % (os.path.relpath(OUT_GLB, ROOT), size_mb))
    print("[live] wrote %s  camera dist %.3f m, height %.3f m, yfov %.1f deg"
          % (os.path.relpath(OUT_JSON, ROOT), meta["camera"]["distance"],
             meta["camera"]["height"], meta["camera"]["yfov_deg"]))


if __name__ == "__main__":
    main()
