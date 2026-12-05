# bake_blender.py
#
# Step 2 of the bake. Runs INSIDE Blender:
#
#   blender -b --factory-startup --python avatar_bake/bake_blender.py -- [args]
#
# Builds the scene from cha_male_v3.glb, animates a seamless idle loop plus one
# lip-synced clip per spoken line, and renders each to an RGBA PNG sequence.
#
# The model is a Ready Player Me character: Mixamo-standard 67-bone skeleton,
# and 17 shape keys (15 Oculus visemes + eyesClosed + mouthSmile) on the Head,
# Teeth, EyeLeft and EyeRight meshes.

import argparse
import json
import math
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    AUDIO_DIR, BODY_YAW_DEG, CLIP_TAIL_SECONDS, FPS, FRAME_BOTTOM, FRAMES_DIR,
    FRAMING, GLB_PATH, IDLE_SECONDS, KEY_EYES_CLOSED, KEY_SMILE, MORPH_MESHES,
    RENDER_H, RENDER_W, RHUBARB_TO_VISEME, SQUAT_ARM_RAISE_DEG, SQUAT_DEPTH_M,
    SQUAT_DOWN_S, SQUAT_HIP_SETBACK_M, SQUAT_KNEE_POLE_DEG,
    SQUAT_KNEE_POLE_DIST_M, SQUAT_PHRASES, SQUAT_REP_FRAMES, SQUAT_REP_S,
    SQUAT_TORSO_LEAN_DEG, SQUAT_UP_S, VISEMES,
)

TAU = math.pi * 2.0


# ======================================================================
# Scene construction
# ======================================================================

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_character():
    bpy.ops.import_scene.gltf(filepath=GLB_PATH)

    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise RuntimeError("no armature found in %s" % GLB_PATH)

    # The source file ships a stray Icosphere alongside the character. Drop
    # anything that is not the rig or one of its skinned meshes, otherwise it
    # shows up in frame and wrecks the auto-framing.
    keep = {arm}
    keep.update(o for o in bpy.data.objects if o.parent == arm)
    for o in list(bpy.data.objects):
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)

    return arm


def character_bounds():
    """World-space bounding box of the visible character meshes."""
    lo = Vector((1e9, 1e9, 1e9))
    hi = Vector((-1e9, -1e9, -1e9))
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        for corner in o.bound_box:
            w = o.matrix_world @ Vector(corner)
            for i in range(3):
                lo[i] = min(lo[i], w[i])
                hi[i] = max(hi[i], w[i])
    return lo, hi


def setup_camera(lo, hi, margin=0.13):
    """Front camera, long lens, framed per FRAMING with a little air."""
    top = hi.z + margin
    bottom = lo.z + FRAME_BOTTOM * (hi.z - lo.z) - margin
    span = top - bottom
    center_z = (top + bottom) * 0.5

    cam_data = bpy.data.cameras.new("AvatarCam")
    cam_data.type = "PERSP"
    cam_data.lens = 85.0                # long lens keeps facial proportions honest
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0

    half_fov = math.atan((cam_data.sensor_height * 0.5) / cam_data.lens)
    dist = (span * 0.5) / math.tan(half_fov)

    cam = bpy.data.objects.new("AvatarCam", cam_data)
    cam.location = (0.0, -dist, center_z)
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def _area_light(name, loc, energy, size, target=Vector((0.0, 0.0, 1.2))):
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = energy
    data.size = size
    obj = bpy.data.objects.new(name, data)
    obj.location = loc
    direction = target - Vector(loc)
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(obj)
    return obj


def setup_lighting():
    # Three-point studio setup. The rim light matters more than usual here:
    # the frames are composited over live camera video, so the character needs
    # a bright edge to separate from whatever is behind it.
    # Kept deliberately dim. The textures are already bright, and the Standard
    # view transform clips hard -- overlighting blows the face to flat white.
    _area_light("Key",  (2.2, -3.0, 2.6), energy=180.0, size=2.0,
                target=Vector((0.0, 0.0, 1.45)))
    _area_light("Fill", (-2.8, -2.4, 1.5), energy=70.0, size=3.0,
                target=Vector((0.0, 0.0, 1.10)))
    _area_light("Rim",  (-1.6, 2.8, 2.5), energy=150.0, size=1.5,
                target=Vector((0.0, 0.0, 1.55)))

    world = bpy.data.worlds.new("AvatarWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.16, 0.17, 0.20, 1.0)   # cool ambient
    bg.inputs[1].default_value = 0.22
    bpy.context.scene.world = world


def setup_render():
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = RENDER_W
    scene.render.resolution_y = RENDER_H
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS

    # Alpha, not a background: these frames get alpha-composited onto the
    # OAK-D colour frame at runtime.
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 20

    # AgX/Filmic desaturate skin badly at this size; keep the textures honest.
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    except TypeError:
        pass

    for attr, value in (("taa_render_samples", 32), ("use_shadows", True)):
        if hasattr(scene.eevee, attr):
            setattr(scene.eevee, attr, value)

    scene.render.use_motion_blur = False


# ======================================================================
# Rig helpers
# ======================================================================

IDLE_BONES = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
              "LeftShoulder", "RightShoulder",
              "LeftArm", "RightArm", "LeftForeArm", "RightForeArm",
              "LeftEye", "RightEye"]

# Hips is the only bone that translates, for the vertical breathing bob.
LOC_BONES = ["Hips"]


def prepare_bones(arm):
    """Euler rotation is far easier to drive analytically than quaternions."""
    for name in IDLE_BONES:
        pb = arm.pose.bones.get(name)
        if pb is not None:
            pb.rotation_mode = "XYZ"


def morph_meshes():
    out = []
    for name in MORPH_MESHES:
        o = bpy.data.objects.get(name)
        if o is not None and o.type == "MESH" and o.data.shape_keys:
            out.append(o)
    if not out:
        raise RuntimeError("no meshes with shape keys found")
    return out


# Offsets from the GLB's wide A-pose rest, in degrees, for the left side; the
# right side mirrors z. Brings the arms in and adds elbow bend so the character
# reads as standing rather than as a raw export.
ARM_REST = {"Arm": (0.0, 0.0, -9.0), "ForeArm": (6.0, 0.0, -12.0)}


def relax_arms(arm):
    """Apply the arm rest pose. idle_pose() re-applies it with sway on top."""
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        for bone, (x, y, z) in ARM_REST.items():
            pb = arm.pose.bones.get("%s%s" % (side, bone))
            if pb is not None:
                pb.rotation_euler = (math.radians(x), math.radians(y * sign),
                                     math.radians(z * sign))


# ======================================================================
# Idle body motion
#
# Every component completes a whole number of cycles over IDLE_SECONDS, so
# frame N-1 steps into frame 0 with exactly the same delta as every other
# frame -- the loop closes with no visible seam.
# ======================================================================

def idle_pose(arm, t, loop_s):
    """
    Breathing, a slow weight shift, and head/eye drift.

    Amplitudes are set so the motion survives the trip to the final overlay.
    The frames get downsampled to ~180 px wide and then composited into a
    corner of the camera view, so a rotation that looks convincing in the
    Blender viewport can land at well under a pixel on screen. These angles
    are large enough to read at overlay size and still small enough to look
    like standing still rather than swaying.
    """
    p = TAU * (t / loop_s)          # one cycle per loop

    breath = math.sin(p)            # 1 cycle  -> ~15 breaths/min
    sway = math.sin(p)
    drift = math.sin(2.0 * p)       # 2 cycles
    drift3 = math.sin(3.0 * p)      # 3 cycles, breaks up the regularity

    def rot(name, x=0.0, y=0.0, z=0.0):
        pb = arm.pose.bones.get(name)
        if pb is not None:
            pb.rotation_euler = (math.radians(x), math.radians(y),
                                 math.radians(z))

    # Chest rises and the spine straightens on the inhale.
    rot("Spine",  x=-1.10 * breath, z=0.80 * sway)
    rot("Spine1", x=-1.50 * breath, z=0.70 * sway)
    rot("Spine2", x=-1.70 * breath, y=1.00 * drift, z=0.60 * sway)

    # Hips carry the weight shift, plus a small vertical bob on the breath.
    rot("Hips", x=0.60 * breath, y=-1.40 * drift, z=-1.10 * sway)
    hips = arm.pose.bones.get("Hips")
    if hips is not None:
        hips.location = (0.0, 0.006 * breath, 0.0)   # bone-local Y == up

    # Head counter-rotates against the torso. Without this the whole body
    # rocks as one rigid piece, which is most of what made the old avatar
    # look inanimate.
    rot("Neck", x=0.90 * breath, y=-1.20 * drift, z=-0.90 * sway)
    rot("Head", x=-1.30 * breath + 0.70 * drift3, y=3.20 * drift,
        z=-1.90 * sway)

    # Shoulders lift with the breath.
    rot("LeftShoulder", z=-1.8 * breath)
    rot("RightShoulder", z=1.8 * breath)

    # Arms hold the relaxed rest pose, with a little sway on top -- a
    # dead-still arm reads as a mannequin.
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        ax, ay, az = ARM_REST["Arm"]
        rot("%sArm" % side, x=ax + 1.1 * drift, y=ay * sign,
            z=az * sign + 0.6 * sway * sign)
        fx, fy, fz = ARM_REST["ForeArm"]
        rot("%sForeArm" % side, x=fx + 0.9 * drift3, y=fy * sign, z=fz * sign)

    # Eyes drift slightly independently of the head, so the gaze does not feel
    # welded to the skull.
    rot("LeftEye", x=1.4 * drift3, y=2.2 * drift)
    rot("RightEye", x=1.4 * drift3, y=2.2 * drift)


# ======================================================================
# Squat
#
# The legs are driven by IK rather than by posing the joints directly: the
# feet have to stay planted on the floor while the hips travel 26 cm down, and
# solving that as forward kinematics means hand-deriving thigh and shin angles
# per frame against each bone's rest orientation. With IK, the animation is
# just "move the hips" and Blender solves the knees.
#
# The rig cooperates -- its knees carry a 4.8 degree forward pre-bend, so the
# solver already knows which way they hinge and needs no pole target.
# ======================================================================

def setup_leg_ik(arm):
    """Pin each foot to the floor with a 2-bone IK chain, knees poled forward."""
    bpy.context.view_layer.objects.active = arm

    # Body-forward in world space; the character faces -Y before the yaw.
    forward = (arm.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0))).normalized()

    for side in ("Left", "Right"):
        leg = arm.pose.bones.get("%sLeg" % side)
        foot = arm.pose.bones.get("%sFoot" % side)
        if leg is None or foot is None:
            raise RuntimeError("leg chain missing for side %r" % side)

        # One empty serves as both the IK goal and the foot's orientation
        # reference. Placing it at the ankle with the foot's rest orientation
        # means the foot keeps pointing the way it does in the rest pose.
        ankle_world = arm.matrix_world @ leg.tail
        rest_rot = (arm.matrix_world @ foot.bone.matrix_local).to_quaternion()

        target = bpy.data.objects.new("IK_%s_foot" % side.lower(), None)
        target.empty_display_size = 0.08
        target.location = ankle_world
        target.rotation_mode = "QUATERNION"
        target.rotation_quaternion = rest_rot
        bpy.context.scene.collection.objects.link(target)

        pole = bpy.data.objects.new("POLE_%s_knee" % side.lower(), None)
        pole.empty_display_size = 0.08
        pole.location = ((arm.matrix_world @ leg.head)
                         + forward * SQUAT_KNEE_POLE_DIST_M)
        bpy.context.scene.collection.objects.link(pole)

        ik = leg.constraints.new("IK")
        ik.target = target
        ik.chain_count = 2          # Leg + UpLeg; stops at the hip
        ik.pole_target = pole
        ik.pole_angle = math.radians(SQUAT_KNEE_POLE_DEG)

        # Without this the foot inherits the shin's tilt and the heel lifts as
        # the knee comes forward.
        cr = foot.constraints.new("COPY_ROTATION")
        cr.target = target
        cr.target_space = "WORLD"
        cr.owner_space = "WORLD"

    bpy.context.view_layer.update()


def squat_depth(t: float) -> float:
    """
    Normalised hip drop, 0 at the top and 1 at the bottom.

    Raised cosine on each phase, so velocity is zero at the top, at the bottom
    and at the loop boundary. That gives the smooth reversals a real squat has
    and makes the one-rep clip loop without a visible hitch.
    """
    t = t % SQUAT_REP_S
    if t < SQUAT_DOWN_S:
        return (1.0 - math.cos(math.pi * (t / SQUAT_DOWN_S))) * 0.5
    return (1.0 + math.cos(math.pi * ((t - SQUAT_DOWN_S) / SQUAT_UP_S))) * 0.5


def squat_pose(arm, t):
    """Pose the body for time t within the squat cycle. Legs follow via IK."""
    d = squat_depth(t)

    def rot(name, x=0.0, y=0.0, z=0.0):
        pb = arm.pose.bones.get(name)
        if pb is not None:
            pb.rotation_euler = (math.radians(x), math.radians(y),
                                 math.radians(z))

    # Hips drop and travel back. The model faces -Y, so +Y is backwards.
    hips = arm.pose.bones.get("Hips")
    if hips is not None:
        # Hips bone points up, so its local Y is world Z and local Z is
        # world -Y; drop goes down local Y, setback along local Z.
        hips.location = (0.0,
                         -SQUAT_DEPTH_M * d,
                         -SQUAT_HIP_SETBACK_M * d)
    rot("Hips", x=SQUAT_TORSO_LEAN_DEG * 0.25 * d)

    # Torso folds forward over the hips, spread down the spine so the back
    # curves rather than hinging at one joint.
    rot("Spine",  x=SQUAT_TORSO_LEAN_DEG * 0.30 * d)
    rot("Spine1", x=SQUAT_TORSO_LEAN_DEG * 0.25 * d)
    rot("Spine2", x=SQUAT_TORSO_LEAN_DEG * 0.20 * d)

    # Head counter-rotates to keep the gaze level and forward, which is both
    # correct form and keeps the face readable in the overlay.
    rot("Neck", x=-SQUAT_TORSO_LEAN_DEG * 0.35 * d)
    rot("Head", x=-SQUAT_TORSO_LEAN_DEG * 0.45 * d)

    # Arms swing forward to counterbalance, and straighten as they come up.
    # Forward is the bone's local Z; local X would abduct them sideways.
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        ax, ay, az = ARM_REST["Arm"]
        rot("%sArm" % side,
            x=ax,
            y=ay * sign,
            z=(az + SQUAT_ARM_RAISE_DEG * d) * sign)
        fx, fy, fz = ARM_REST["ForeArm"]
        rot("%sForeArm" % side,
            x=fx * (1.0 - 0.5 * d),
            y=fy * sign,
            z=(fz * (1.0 - 0.45 * d) + 7.0 * d) * sign)

    # Shoulders round forward slightly at the bottom.
    rot("LeftShoulder", z=-3.0 * d)
    rot("RightShoulder", z=3.0 * d)

    # Eyes stay level with the horizon as the head pitches.
    rot("LeftEye", x=SQUAT_TORSO_LEAN_DEG * 0.15 * d)
    rot("RightEye", x=SQUAT_TORSO_LEAN_DEG * 0.15 * d)


def keyframe_idle_bones(arm, frame):
    for name in IDLE_BONES:
        pb = arm.pose.bones.get(name)
        if pb is not None:
            pb.keyframe_insert("rotation_euler", frame=frame)
    for name in LOC_BONES:
        pb = arm.pose.bones.get(name)
        if pb is not None:
            pb.keyframe_insert("location", frame=frame)


# ======================================================================
# Blinks
# ======================================================================

BLINK_SHAPE = [0.0, 0.55, 1.0, 0.85, 0.35, 0.05]   # ~0.25 s at 24 fps


def blink_track(n_frames, blink_frames):
    """Per-frame eyesClosed weight for blinks starting at the given frames."""
    track = [0.0] * n_frames
    for start in blink_frames:
        for i, v in enumerate(BLINK_SHAPE):
            f = start + i
            if 0 <= f < n_frames:
                track[f] = max(track[f], v)
    return track


def plan_blinks(n_frames, loop=False):
    """
    Roughly one blink every 3-4 s. For the idle loop the blink is kept clear
    of both ends so it never straddles the wrap point.
    """
    if n_frames <= len(BLINK_SHAPE) + 4:
        return []
    if loop:
        return [n_frames // 3]

    spacing = int(FPS * 3.2)
    out = []
    f = int(FPS * 0.6)
    while f < n_frames - len(BLINK_SHAPE):
        out.append(f)
        f += spacing
    return out


# ======================================================================
# Visemes
# ======================================================================

def cue_at(cues, t):
    for c in cues:
        if float(c["start"]) <= t < float(c["end"]):
            return str(c["value"])
    return "X"


def viseme_tracks(cues, n_frames):
    """
    Turn Rhubarb's step-function cues into a smooth per-frame weight track for
    each Oculus viseme.

    Rhubarb switches mouth shape instantaneously; real lips do not, and they
    also anticipate the next shape. Smoothing the tracks gives both the ramp
    and a cheap approximation of co-articulation.
    """
    tracks = {v: [0.0] * n_frames for v in VISEMES}

    for f in range(n_frames):
        weights = RHUBARB_TO_VISEME.get(cue_at(cues, f / float(FPS)), {})
        for name, w in weights.items():
            if name in tracks:
                tracks[name][f] = w

    # Two passes of a [1 2 1] kernel -> ~5 frame (0.2 s) transitions.
    for name, track in tracks.items():
        for _ in range(2):
            smoothed = []
            for i in range(n_frames):
                a = track[max(0, i - 1)]
                b = track[i]
                c = track[min(n_frames - 1, i + 1)]
                smoothed.append((a + 2.0 * b + c) * 0.25)
            track = smoothed
        tracks[name] = track

    # Drop tracks that never fire so we do not keyframe 15 curves per mesh.
    return {k: v for k, v in tracks.items() if max(v) > 1e-4}


def set_key(meshes, key_name, value, frame):
    for o in meshes:
        kb = o.data.shape_keys.key_blocks.get(key_name)
        if kb is not None:
            kb.value = value
            kb.keyframe_insert("value", frame=frame)


# ======================================================================
# Clip building
# ======================================================================

def clear_animation(arm, meshes):
    """
    Drop the previous clip's animation *and* its final pose.

    Clearing animation_data leaves every bone and shape key sitting at whatever
    value the last clip left it at. Anything the next clip does not explicitly
    drive then silently inherits that value -- which is how the squat clips
    ended up keyframing a frozen mid-breath shoulder position and holding the
    0.22 mouthSmile baked for the greeting line.
    """
    if arm.animation_data:
        arm.animation_data_clear()
    for o in meshes:
        if o.data.shape_keys and o.data.shape_keys.animation_data:
            o.data.shape_keys.animation_data_clear()

    for name in IDLE_BONES:
        pb = arm.pose.bones.get(name)
        if pb is not None:
            pb.rotation_euler = (0.0, 0.0, 0.0)
    for name in LOC_BONES:
        pb = arm.pose.bones.get(name)
        if pb is not None:
            pb.location = (0.0, 0.0, 0.0)

    for o in meshes:
        if not o.data.shape_keys:
            continue
        for kb in o.data.shape_keys.key_blocks:
            if kb.name != "Basis":
                kb.value = 0.0


def build_clip(arm, meshes, n_frames, cues=None, loop=False, smile=0.0):
    """Animate frames 1..n_frames. Body idle always runs, visemes if cues given."""
    clear_animation(arm, meshes)
    relax_arms(arm)

    blinks = blink_track(n_frames, plan_blinks(n_frames, loop=loop))
    vis = viseme_tracks(cues, n_frames) if cues else {}

    # Speech gets a slow settling nod on top of the idle motion.
    speaking = cues is not None

    for i in range(n_frames):
        frame = i + 1
        t = i / float(FPS)

        idle_pose(arm, t, IDLE_SECONDS)

        if speaking:
            # Small downward emphasis at the start of the line, easing out.
            emphasis = math.exp(-t * 1.8) * math.sin(TAU * t * 1.1)
            head = arm.pose.bones.get("Head")
            if head is not None:
                e = head.rotation_euler
                head.rotation_euler = (e.x + math.radians(1.6 * emphasis),
                                       e.y, e.z + math.radians(0.9 * emphasis))

        keyframe_idle_bones(arm, frame)

        set_key(meshes, KEY_EYES_CLOSED, blinks[i], frame)
        if smile > 0.0:
            set_key(meshes, KEY_SMILE, smile, frame)

        for name, track in vis.items():
            set_key(meshes, name, track[i], frame)

    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = n_frames


def build_squat_clip(arm, meshes, n_reps, cues=None):
    """
    Animate n_reps of the squat cycle.

    The body motion is identical whether or not the avatar is speaking, and
    always starts at the top of a rep, so the renderer can cut from the silent
    squat loop into a speaking one at any rep boundary with no visible seam --
    the participant's rhythm never breaks mid-rep.
    """
    n_frames = int(n_reps) * SQUAT_REP_FRAMES
    clear_animation(arm, meshes)

    # One blink per rep, placed near the top where the eyes are visible.
    blink_starts = [r * SQUAT_REP_FRAMES + 4 for r in range(int(n_reps))]
    blinks = blink_track(n_frames, blink_starts)
    vis = viseme_tracks(cues, n_frames) if cues else {}

    for i in range(n_frames):
        frame = i + 1
        t = i / float(FPS)

        squat_pose(arm, t)
        keyframe_idle_bones(arm, frame)

        set_key(meshes, KEY_EYES_CLOSED, blinks[i], frame)
        for name, track in vis.items():
            set_key(meshes, name, track[i], frame)

    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = n_frames
    return n_frames


def render_clip(name, n_frames):
    out_dir = os.path.join(FRAMES_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    for stale in os.listdir(out_dir):
        if stale.endswith(".png"):
            os.remove(os.path.join(out_dir, stale))

    scene = bpy.context.scene
    scene.render.filepath = os.path.join(out_dir, "f_")
    print("[bake] rendering %-46s %3d frames" % (name, n_frames))
    bpy.ops.render.render(animation=True)
    return out_dir


# ======================================================================
# Entry point
# ======================================================================

def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", action="store_true",
                    help="render one framing/lighting test frame and exit")
    ap.add_argument("--squat-preview", action="store_true",
                    help="render the squat at top/quarter/mid/bottom and exit")
    ap.add_argument("--only", default=None,
                    help="bake only this clip name (idle, or a phrase slug)")
    args = ap.parse_args(argv)

    reset_scene()
    arm = import_character()
    prepare_bones(arm)
    meshes = morph_meshes()

    # Turn the body before anything measures it, so the camera frames the
    # rotated silhouette and the IK targets land on the rotated feet.
    arm.rotation_mode = "XYZ"
    arm.rotation_euler = (0.0, 0.0, math.radians(BODY_YAW_DEG))

    relax_arms(arm)
    bpy.context.view_layer.update()

    lo, hi = character_bounds()
    print("[bake] character bounds z=[%.3f, %.3f] height=%.3f"
          % (lo.z, hi.z, hi.z - lo.z))
    print("[bake] framing=%s  render=%dx%d  fps=%d"
          % (FRAMING, RENDER_W, RENDER_H, FPS))

    setup_camera(lo, hi)
    setup_lighting()
    setup_render()

    # Feet are pinned for every clip, not just the squat -- it also keeps them
    # planted through the idle breathing bob.
    setup_leg_ik(arm)

    if args.squat_preview:
        os.makedirs(FRAMES_DIR, exist_ok=True)
        build_squat_clip(arm, meshes, 1)
        for tag, frac in (("top", 0.0), ("quarter", 0.25),
                          ("bottom", 0.5), ("rising", 0.75)):
            f = int(round(frac * SQUAT_REP_FRAMES)) + 1
            bpy.context.scene.frame_set(min(f, SQUAT_REP_FRAMES))
            out = os.path.join(FRAMES_DIR, "_squat_%s.png" % tag)
            bpy.context.scene.render.filepath = out
            bpy.ops.render.render(write_still=True)
            print("[bake] wrote %s (frame %d, depth %.2f)"
                  % (out, f, squat_depth(frac * SQUAT_REP_S)))
        return

    if args.still:
        os.makedirs(FRAMES_DIR, exist_ok=True)
        out = os.path.join(FRAMES_DIR, "_still.png")
        build_clip(arm, meshes, 1, cues=None, loop=True)
        bpy.context.scene.frame_set(1)
        bpy.context.scene.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("[bake] wrote %s" % out)
        return

    os.makedirs(FRAMES_DIR, exist_ok=True)
    manifest = {"fps": FPS, "width": RENDER_W, "height": RENDER_H, "clips": {}}

    # --- idle loop -------------------------------------------------
    if args.only in (None, "idle"):
        n_idle = int(round(IDLE_SECONDS * FPS))
        build_clip(arm, meshes, n_idle, cues=None, loop=True)
        render_clip("idle", n_idle)
    else:
        n_idle = int(round(IDLE_SECONDS * FPS))
    manifest["clips"]["idle"] = {"frames": n_idle, "loop": True, "wav": None,
                                 "text": None}

    # --- one clip per spoken line ----------------------------------
    with open(os.path.join(AUDIO_DIR, "index.json"), "r", encoding="utf-8") as f:
        phrases = json.load(f)

    for info in phrases:
        slug = info["slug"]
        n = int(math.ceil((info["duration"] + CLIP_TAIL_SECONDS) * FPS))
        # The opening cue is a greeting; the alerts are not.
        smile = 0.22 if slug.startswith("get_set") else 0.0

        if args.only in (None, slug):
            build_clip(arm, meshes, n, cues=info["cues"], smile=smile)
            render_clip(slug, n)

        manifest["clips"][slug] = {
            "frames": n,
            "loop": False,
            "wav": os.path.relpath(info["wav"], os.path.dirname(FRAMES_DIR)),
            "text": info["text"],
            "duration": info["duration"],
        }

    # --- squat loop ------------------------------------------------
    if args.only in (None, "squat"):
        build_squat_clip(arm, meshes, 1)
        render_clip("squat", SQUAT_REP_FRAMES)
    manifest["clips"]["squat"] = {
        "frames": SQUAT_REP_FRAMES,
        "loop": True,
        "wav": None,
        "text": None,
        "squat": True,
        "reps": 1,
    }

    # --- squatting while speaking ----------------------------------
    #
    # Each clip is rounded up to a whole number of reps so it can only ever be
    # entered and left at the top of a rep.
    by_text = {p["text"]: p for p in phrases}
    for text in SQUAT_PHRASES:
        info = by_text.get(text)
        if info is None:
            continue
        slug = "squat__" + info["slug"]
        reps = max(1, int(math.ceil(info["duration"] / SQUAT_REP_S)))
        n = reps * SQUAT_REP_FRAMES

        if args.only in (None, slug):
            build_squat_clip(arm, meshes, reps, cues=info["cues"])
            render_clip(slug, n)

        manifest["clips"][slug] = {
            "frames": n,
            "loop": False,
            "wav": os.path.relpath(info["wav"], os.path.dirname(FRAMES_DIR)),
            "text": info["text"],
            "duration": info["duration"],
            "squat": True,
            "reps": reps,
        }

    manifest["squat"] = {
        "rep_frames": SQUAT_REP_FRAMES,
        "rep_seconds": SQUAT_REP_S,
        "down_seconds": SQUAT_DOWN_S,
        "up_seconds": SQUAT_UP_S,
        "depth_m": SQUAT_DEPTH_M,
    }

    with open(os.path.join(FRAMES_DIR, "clips.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("[bake] done")


if __name__ == "__main__":
    main()
