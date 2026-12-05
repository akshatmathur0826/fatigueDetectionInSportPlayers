# common.py
#
# Shared configuration for the avatar bake pipeline.
#
# Stdlib only -- this module is imported both by the host Python and by
# Blender's bundled Python, which does not have the project's venv.

import os
import re

# ------------------------------------------------------------------
# Paths (all relative to oak-template/)
# ------------------------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ASSETS_DIR = os.path.join(ROOT, "avatar_assets")
GLB_PATH = os.path.join(ASSETS_DIR, "cha_male_v3.glb")

BUILD_DIR = os.path.join(ROOT, "avatar3d")
AUDIO_DIR = os.path.join(BUILD_DIR, "audio")
FRAMES_DIR = os.path.join(BUILD_DIR, "frames")
PACK_DIR = os.path.join(BUILD_DIR, "pack")

FRAMES_NPY = os.path.join(PACK_DIR, "frames.npy")
MANIFEST_JSON = os.path.join(PACK_DIR, "manifest.json")

RHUBARB_BIN = os.path.join(ROOT, "Rhubarb-Lip-Sync-1.14.0-macOS", "rhubarb")

# ------------------------------------------------------------------
# Render settings
# ------------------------------------------------------------------

FPS = 24

# Camera framing.
#
#   "full"  whole body, feet to head
#   "mid"   hips up
#   "head"  head and shoulders
#
# This is the main quality trade-off. Full body shows the idle posture and
# breathing, but in a corner overlay the head lands around 30 px tall, so the
# lip-sync is accurate yet hard to actually see. The tighter crops give that
# up in exchange for a readable face. Changing this is a re-bake, not a code
# change: python3 avatar_bake/build.py
FRAMING = "full"

# bottom: where the frame starts, as a fraction of body height from the feet.
# size:   render resolution. "full" is rendered at 405x720 so the avatar can be
#         composited at the full height of a 720p capture frame without ever
#         being upscaled.
_FRAMINGS = {
    "full": {"bottom": 0.00, "size": (405, 720)},
    "mid":  {"bottom": 0.46, "size": (400, 560)},
    "head": {"bottom": 0.72, "size": (480, 540)},
}

if FRAMING not in _FRAMINGS:
    raise ValueError("FRAMING must be one of %s" % sorted(_FRAMINGS))

FRAME_BOTTOM = _FRAMINGS[FRAMING]["bottom"]
RENDER_W, RENDER_H = _FRAMINGS[FRAMING]["size"]

# The runtime pack is downsampled to the size actually composited into the
# capture frame. This has to stay at or above the largest overlay the app will
# ask for (AVATAR_SCALE in main.py) or the frames get upscaled and go soft.
# AVATAR_SCALE is 1.0 -- full capture height -- so the pack keeps the render
# resolution 1:1.
PACK_SCALE = 1.0

# Length of the seamless idle loop. 4.0 s at 24 fps == 96 frames, and one
# full breath cycle, so the loop closes exactly.
IDLE_SECONDS = 4.0

# -------------------- Squat demonstration --------------------
#
# The avatar sets the pace and the participant follows it. This exists because
# self-paced sets in the earlier shoulder-press runs drifted too fast or too
# slow between participants, which made the fatigue curves hard to compare.
#
# 1.5 s down + 1.5 s up == 3.0 s per rep == 20 reps/min.
SQUAT_DOWN_S = 1.5
SQUAT_UP_S = 1.5
SQUAT_REP_S = SQUAT_DOWN_S + SQUAT_UP_S
SQUAT_REP_FRAMES = int(round(SQUAT_REP_S * FPS))

# Bottom-of-rep geometry. Measured on this rig, these put the thigh 8 degrees
# off horizontal -- a parallel squat, the standard depth prescription.
#
# Depth alone does not get you there. The hips have to travel back as they
# drop, or the movement becomes knee-dominant: with only a small setback the
# knee shoots 26 cm forward and the shin ends up at 43 degrees, which is poor
# form to ask participants to copy.
SQUAT_DEPTH_M = 0.46
SQUAT_HIP_SETBACK_M = 0.26
SQUAT_TORSO_LEAN_DEG = 36.0

# Knee pole target, degrees.
#
# The rig's own 4.8 degree knee pre-bend is enough to keep a shallow squat
# hinging the right way, but past ~0.30 m of hip drop the two-bone solver flips
# to the other branch and the knees bend backwards. A pole target pins the
# solution. 90 degrees sits in the middle of the range that keeps the knee
# forward (viable from about +45 to +150), so it has margin on both sides.
SQUAT_KNEE_POLE_DEG = 90.0
SQUAT_KNEE_POLE_DIST_M = 0.6

# Arms swing forward as a counterbalance, as in an unloaded bodyweight squat.
# This is a rotation about the arm bone's local Z -- local X is abduction and
# swings the arms out sideways into a T-pose instead.
SQUAT_ARM_RAISE_DEG = 62.0

# Character yaw, degrees, applied to every clip.
#
# Straight-on is the worst possible angle for demonstrating a squat: the thigh
# travels toward the camera, so it foreshortens to almost nothing and a full
# parallel squat reads as "the person got shorter". Turning the body to a
# three-quarter view exposes the hip hinge and knee bend while still keeping
# the face readable for the lip-sync.
BODY_YAW_DEG = 32.0

# Tail of neutral animation appended after speech ends, so the mouth settles
# back to rest instead of cutting straight to the idle loop.
CLIP_TAIL_SECONDS = 0.35

# ------------------------------------------------------------------
# Voice
# ------------------------------------------------------------------

TTS_VOICE = "en-US-AndrewNeural"
TTS_RATE = "+0%"

# ------------------------------------------------------------------
# Spoken lines
#
# These must match the strings passed to AvatarRenderer.speak_async() in
# main.py. Anything spoken at runtime that is not in this list has no baked
# lip-sync, so the renderer plays the audio over the idle loop and warns.
# ------------------------------------------------------------------

PHRASES = [
    "Get set. Focus up..",
    "Fatigue increasing. Try to maintain balance.",
    "High fatigue detected.",
    "Extreme fatigue detected.",
]


# Lines delivered while squatting. The opening cue is spoken standing, before
# the set begins; the fatigue alerts all land mid-set, so the avatar has to
# keep squatting while it says them.
SQUAT_PHRASES = PHRASES[1:]


def slugify(text: str) -> str:
    """Stable filesystem-safe id for a spoken line."""
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:48] or "clip"


# ------------------------------------------------------------------
# Viseme mapping
#
# Rhubarb emits 9 mouth classes (X, A-H). The Ready Player Me head carries
# the 15 Oculus visemes. The old sprite renderer collapsed Rhubarb's 9 into
# 6 PNGs; here each class maps to a weighted blend of Oculus targets, so no
# lip-sync information is thrown away.
#
# Rhubarb class reference:
#   X  rest / silence
#   A  closed lips            P, B, M
#   B  slightly open, teeth   K, S, T, EE
#   C  open                   EH, AE
#   D  wide open              AA
#   E  rounded                AO, ER
#   F  puckered               UW, OW, W
#   G  teeth on lower lip     F, V
#   H  tongue up              L
# ------------------------------------------------------------------

RHUBARB_TO_VISEME = {
    "X": {"viseme_sil": 1.00},
    "A": {"viseme_PP": 1.00},
    "B": {"viseme_SS": 0.70, "viseme_I": 0.45},
    "C": {"viseme_E": 1.00},
    "D": {"viseme_aa": 1.00},
    "E": {"viseme_O": 0.80, "viseme_RR": 0.30},
    "F": {"viseme_U": 1.00},
    "G": {"viseme_FF": 1.00},
    "H": {"viseme_nn": 0.80, "viseme_TH": 0.30},
}

# Every Oculus viseme present on the model, in glTF target order.
VISEMES = [
    "viseme_sil", "viseme_PP", "viseme_FF", "viseme_TH", "viseme_DD",
    "viseme_kk", "viseme_CH", "viseme_SS", "viseme_nn", "viseme_RR",
    "viseme_aa", "viseme_E", "viseme_I", "viseme_O", "viseme_U",
]

# Non-viseme shape keys the model also carries.
KEY_EYES_CLOSED = "eyesClosed"
KEY_SMILE = "mouthSmile"

# Meshes that carry the 17 shape keys.
MORPH_MESHES = ["Head", "Teeth", "EyeLeft", "EyeRight"]
