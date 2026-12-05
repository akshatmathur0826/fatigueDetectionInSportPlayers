# fatigue_blender.py
#
# Runs INSIDE Blender. Renders the avatar at several fatigue levels so the
# mapping can be judged by eye before any of it is built for real:
#
#   blender -b --factory-startup --python avatar_bake/fatigue_blender.py \
#           -- --levels 0,50,100
#
# Normally driven by the host-side runner, which also builds the contact
# sheet:  python3 avatar_bake/fatigue_preview.py
#
# Nothing here touches the bake pipeline. The scene, rig, lighting, camera and
# squat posing are all imported from bake_blender; this module only adds a
# posture layer on top of squat_pose() and renders stills.

import argparse
import math
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake_blender as bake  # noqa: E402
from common import (  # noqa: E402
    BODY_YAW_DEG, FRAMES_DIR, KEY_EYES_CLOSED, SQUAT_DOWN_S, SQUAT_REP_S,
    SQUAT_TORSO_LEAN_DEG,
)


# ======================================================================
# The fatigue mapping
#
# One number, 0..1, drives every value below. They are deliberately linear in
# fatigue: the study calls for the body to scale smoothly rather than snap
# between states, and a straight line is the easiest thing to defend when
# asked why the avatar looked the way it did at any given moment.
#
# WHAT IS DELIBERATELY NOT HERE
#
#   Tempo.  SQUAT_DOWN_S and SQUAT_UP_S are never read in this file. The
#           fixed 3.0 s/rep pace is the premise the fatigue analysis rests on,
#           so fatigue is not allowed to reach the timing parameters at all --
#           not by convention, but because the code that would do it does not
#           exist.
#
#   Depth.  SQUAT_DEPTH_M is likewise untouched. The barbell and bodyweight
#           squat literatures disagree on which way depth moves under fatigue,
#           and here the avatar would be *showing* that direction to the
#           participant rather than merely recording it. Settle the direction
#           against the bodyweight literature before adding it.
#
# The numbers below are first guesses, chosen large enough to be obvious. The
# question the stills answer is "does tired read as tired at all"; dialling it
# back is easy once something is clearly visible.
# ======================================================================

# Torso folds further forward. Increased trunk flexion is the most consistent
# postural fatigue sign in the squat literature, and it reads well from the
# three-quarter camera angle the avatar is rendered at.
FAT_TRUNK_LEAN_DEG = 18.0

# Gaze falls toward the floor. squat_pose() deliberately counter-rotates the
# head to hold the gaze level -- that is correct form -- so fatigue works by
# cancelling that discipline rather than by adding a new motion.
FAT_HEAD_DROP_DEG = 26.0

# Shoulders round forward and the upper back sinks. Applied at every point in
# the rep, not just the bottom, so the standing posture between reps carries
# the fatigue too. That matters: between-rep standing is where a viewer spends
# most of the time looking at the body.
FAT_SHOULDER_ROUND_DEG = 14.0
FAT_CHEST_SINK_DEG = 11.0

# Arms hang heavier -- less of the counterbalance swing, more dead weight.
FAT_ARM_HANG_DEG = 12.0

# Weight shifts onto one leg between reps -- the universal "I need a moment"
# stance. Pure rotation, so unlike a hip sag it cannot touch rep amplitude.
#
# A downward hip sag was tried here first and removed. Dropping the hips while
# standing shortens the distance travelled to a fixed bottom position, so it
# is a squat-depth change wearing a different name -- exactly what this
# mapping is supposed to stay out of.
FAT_WEIGHT_SHIFT_DEG = 6.0

# Breathing gets deeper. Chest excursion multiplier at full fatigue. In a
# still frame this shows only as a bigger chest rise at peak inhale -- the
# rate change is invisible until these are animated.
FAT_BREATH_MULT = 2.6

# Baseline chest excursion at peak inhale, degrees, matching idle_pose().
BREATH_SPINE_DEG = 1.10

# Eyelids lower as fatigue rises, reusing the model's eyesClosed shape key.
#
# The face is the first place a viewer looks, and posture alone leaves it
# completely unchanged -- a fully alert face on an exhausted body is the kind
# of mismatch that reads as "broken" rather than as "tired". Values much above
# 0.5 stop looking tired and start looking asleep.
FAT_EYELID_CLOSE = 0.40


def add_rot(arm, name, x=0.0, y=0.0, z=0.0):
    """Add degrees on top of whatever squat_pose() already set."""
    pb = arm.pose.bones.get(name)
    if pb is None:
        return
    e = pb.rotation_euler
    pb.rotation_euler = (e.x + math.radians(x),
                         e.y + math.radians(y),
                         e.z + math.radians(z))


def set_shape(meshes, name, value):
    """Set a shape key directly. No keyframes -- these are single stills."""
    for o in meshes:
        keys = o.data.shape_keys
        if keys is None:
            continue
        kb = keys.key_blocks.get(name)
        if kb is not None:
            kb.value = value


def fatigue_face(meshes, fatigue, eyelid=None):
    """
    Lower the eyelids with fatigue.

    `eyelid` overrides the computed amount, for rendering side-by-side
    variants of the same fatigue level.
    """
    f = max(0.0, min(1.0, float(fatigue)))
    amount = FAT_EYELID_CLOSE * f if eyelid is None else float(eyelid)
    set_shape(meshes, KEY_EYES_CLOSED, amount)
    return amount


def fatigue_pose(arm, t, fatigue, breath=1.0):
    """
    Pose the body at time t in the squat cycle, at the given fatigue.

    fatigue  0..1
    breath   -1..1, phase of the breath cycle; 1.0 is peak inhale.

    squat_pose() sets every driven bone absolutely, so calling it first and
    adding on top is stateless -- no residue carries between renders.
    """
    bake.squat_pose(arm, t)
    apply_fatigue(arm, bake.squat_depth(t), fatigue, breath)


def fatigue_idle_pose(arm, t, fatigue, loop_s, breath=1.0):
    """The same posture layer over the standing idle loop rather than a rep."""
    bake.idle_pose(arm, t, loop_s)
    apply_fatigue(arm, 0.0, fatigue, breath)


def apply_fatigue(arm, d, fatigue, breath=1.0):
    """
    Add the fatigue posture on top of whatever pose is currently set.

    `d` is squat depth, 0 standing and 1 at the bottom of the rep. Several
    channels fade with it, so this is shared between the squat and the idle
    loop rather than duplicated.
    """
    f = max(0.0, min(1.0, float(fatigue)))

    # --- torso folds further forward ------------------------------
    # Spread down the spine in the same proportions squat_pose() uses, so the
    # back keeps curving instead of hinging at one joint. A share applies even
    # when standing (the 0.35 floor), which is what makes the between-rep
    # posture look worn rather than snapping upright.
    lean = FAT_TRUNK_LEAN_DEG * f * (0.80 + 0.20 * d)
    add_rot(arm, "Hips",   x=lean * 0.25)
    add_rot(arm, "Spine",  x=lean * 0.30)
    add_rot(arm, "Spine1", x=lean * 0.25)
    add_rot(arm, "Spine2", x=lean * 0.20)

    # --- upper back sinks, shoulders round ------------------------
    sink = FAT_CHEST_SINK_DEG * f
    add_rot(arm, "Spine1", x=sink * 0.45)
    add_rot(arm, "Spine2", x=sink * 0.55)

    round_deg = FAT_SHOULDER_ROUND_DEG * f
    add_rot(arm, "LeftShoulder",  z=-round_deg)
    add_rot(arm, "RightShoulder", z=round_deg)

    # --- head drops -----------------------------------------------
    # Positive X pitches the head down; squat_pose() uses negative X to hold
    # the gaze up, so this eats into that correction.
    drop = FAT_HEAD_DROP_DEG * f
    add_rot(arm, "Neck", x=drop * 0.40)
    add_rot(arm, "Head", x=drop * 0.60)
    # Eyes are left to follow the head. squat_pose() lifts them to hold the
    # horizon; not adding anything here means the gaze falls with the skull,
    # which is most of what makes a dropped head read as tired rather than as
    # simply looking down at something.

    # --- arms hang heavier ----------------------------------------
    hang = FAT_ARM_HANG_DEG * f
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        add_rot(arm, "%sArm" % side, x=hang * 0.35, z=-hang * sign)
        add_rot(arm, "%sForeArm" % side, x=hang * 0.6)

    # --- breathing ------------------------------------------------
    # Chest extends on the inhale, so this is negative X -- the opposite sign
    # to the fold above. Amplitude grows with fatigue.
    amp = BREATH_SPINE_DEG * (1.0 + (FAT_BREATH_MULT - 1.0) * f) * breath
    add_rot(arm, "Spine",  x=-amp * 1.00)
    add_rot(arm, "Spine1", x=-amp * 1.35)
    add_rot(arm, "Spine2", x=-amp * 1.55)

    # --- weight shifts onto one leg between reps -------------------
    # Faded out at the bottom of the rep, where both legs are obviously
    # loaded. Z is the axis idle_pose() uses for its weight shift.
    shift = FAT_WEIGHT_SHIFT_DEG * f * (1.0 - d)
    add_rot(arm, "Hips",  z=shift)
    add_rot(arm, "Spine", z=-shift * 0.45)
    add_rot(arm, "Neck",  z=-shift * 0.30)
    add_rot(arm, "LeftShoulder",  z=-shift * 0.5)
    add_rot(arm, "RightShoulder", z=-shift * 0.5)

    # Breathing lifts the hips slightly, as in idle_pose().
    #
    # Deliberately NOT scaled by fatigue, and faded out by (1 - d). Hip height
    # is what squat depth is measured from, so no fatigue term is allowed to
    # reach this line -- the deeper breathing at high fatigue shows in the
    # spine rotation above, which moves the chest without moving the hips.
    hips = arm.pose.bones.get("Hips")
    if hips is not None:
        lift = 0.006 * breath * (1.0 - d)
        x, y, z = hips.location
        hips.location = (x, y + lift, z)


# ======================================================================
# Rendering
# ======================================================================

# The two moments worth comparing. Standing is where the exhausted posture
# reads most clearly; the bottom of the rep is where trunk lean does.
PHASES = (("standing", 0.0), ("bottom", SQUAT_DOWN_S))


def render_still(arm, meshes, path, t, fatigue, eyelid=None):
    fatigue_pose(arm, t, fatigue)
    fatigue_face(meshes, fatigue, eyelid)
    bpy.context.view_layer.update()
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="0,50,100",
                    help="comma-separated fatigue percentages to render")
    ap.add_argument("--out", default=None,
                    help="output directory (default: avatar3d/frames)")
    ap.add_argument("--yaw", type=float, default=BODY_YAW_DEG,
                    help="body yaw in degrees; defaults to the bake's %.0f. "
                         "0 faces the camera straight on, which foreshortens "
                         "the thighs and hides the fatigue trunk fold"
                         % BODY_YAW_DEG)
    ap.add_argument("--refs", default=None,
                    help="semicolon-separated fatigue:time pairs to render as "
                         "clip references, e.g. '0:0;100:1.5'. Breath phase "
                         "matches export_live_glb.py so the poses are identical")
    ap.add_argument("--eyelid-variants", default=None,
                    help="comma-separated eyesClosed values to render at the "
                         "top fatigue level, instead of the fatigue sweep")
    args = ap.parse_args(argv)

    levels = [int(s) for s in args.levels.split(",") if s.strip()]
    out_dir = args.out or FRAMES_DIR
    os.makedirs(out_dir, exist_ok=True)

    # Scene setup, identical to the bake -- same camera, same lights, same
    # framing, so these stills are directly comparable to the real frames.
    bake.reset_scene()
    arm = bake.import_character()
    bake.prepare_bones(arm)
    meshes = bake.morph_meshes()

    arm.rotation_mode = "XYZ"
    arm.rotation_euler = (0.0, 0.0, math.radians(args.yaw))
    bake.relax_arms(arm)
    bpy.context.view_layer.update()

    lo, hi = bake.character_bounds()
    bake.setup_camera(lo, hi)
    bake.setup_lighting()
    bake.setup_render()
    bake.setup_leg_ik(arm)

    print("[fatigue] yaw %.0f deg" % args.yaw)
    print("[fatigue] at 100%%: trunk +%.0f deg, head +%.0f deg, shoulders "
          "+%.0f deg, weight shift %.0f deg (baseline lean %.0f deg)"
          % (FAT_TRUNK_LEAN_DEG, FAT_HEAD_DROP_DEG, FAT_SHOULDER_ROUND_DEG,
             FAT_WEIGHT_SHIFT_DEG, SQUAT_TORSO_LEAN_DEG))

    if args.refs:
        for pair in args.refs.split(";"):
            pct_s, t_s = pair.split(":")
            pct, t = float(pct_s), float(t_s)
            # Must match squat_breath() in export_live_glb.py, or the
            # references drift from the clips they are checking.
            breath = -math.cos(2.0 * math.pi * t / SQUAT_REP_S)
            path = os.path.join(out_dir, "_ref_f%03d_t%04d.png"
                                % (round(pct), round(t * 1000)))
            print("[fatigue] rendering %s" % os.path.basename(path))
            fatigue_pose(arm, t, pct / 100.0, breath=breath)
            fatigue_face(meshes, pct / 100.0)
            bpy.context.view_layer.update()
            bpy.context.scene.render.filepath = path
            bpy.ops.render.render(write_still=True)
        print("[fatigue] done")
        return

    if args.eyelid_variants:
        top = max(levels)
        for v in [float(x) for x in args.eyelid_variants.split(",") if x.strip()]:
            path = os.path.join(out_dir, "_eyelid_%03d.png" % round(v * 100))
            print("[fatigue] rendering %s" % os.path.basename(path))
            render_still(arm, meshes, path, 0.0, top / 100.0, eyelid=v)
        print("[fatigue] done")
        return

    for pct in levels:
        for tag, t in PHASES:
            path = os.path.join(out_dir, "_fatigue_%03d_%s.png" % (pct, tag))
            print("[fatigue] rendering %s" % os.path.basename(path))
            render_still(arm, meshes, path, t, pct / 100.0)

    print("[fatigue] done")


if __name__ == "__main__":
    main()
