"""
Side-view lower-body measurement.

Knee flexion, hip flexion and trunk angle are all sagittal-plane quantities,
and the side camera is the only one that views that plane face-on. The front
OAK sees it edge-on: as the participant descends, the thigh rotates to point at
the camera, its length leaves the image and moves into the depth axis, and
depth is the noisiest thing the OAK measures (about +/- 4 cm of stereo error at
2.5 m). Measured with identical landmark noise given to both cameras, the front
view carries roughly 4-8 degrees of error on the knee angle across a squat
while the side view carries under 3.

That gap matters more than it looks, because the depth signal is the *minimum*
knee angle over a rep, and the minimum of a noisy signal is biased low. At
front-view noise the measured bottom sits about 2 degrees deeper than reality
with a 2.1 degree rep-to-rep spread; at side-view noise the bias is negligible
and the spread is 0.85. SquatTracker calls a 10% depth loss fully fatigued --
about 9.5 degrees -- so the front camera spends a quarter of that budget on
noise before the participant has done anything.

What this module deliberately does NOT do:

  valgus       knees tracking inward is a frontal-plane measure; the side
               camera cannot see it, and it stays on the front view
  asymmetry    the side view occludes the far leg, so only one leg is ever
               measurable here
  rep counting rep segmentation stays on the front view so both cameras share
               one rep clock; a dropped side frame must cost a measurement,
               never a rep

Everything here is 2D image geometry. There is no depth and none is needed --
an angle between two segments lying in a plane parallel to the sensor is
recovered exactly from the projection. The cost is that the participant has to
stand roughly square to the camera. That requirement is mild: at 30 degrees off
square the side view still beats the front view, so a floor mark is enough.
"""

import numpy as np

# MediaPipe pose landmark indices.
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

SIDE_IDS = {
    "left":  {"shoulder": L_SHOULDER, "hip": L_HIP, "knee": L_KNEE, "ankle": L_ANKLE},
    "right": {"shoulder": R_SHOULDER, "hip": R_HIP, "knee": R_KNEE, "ankle": R_ANKLE},
}

# Below this, a landmark is treated as absent rather than used. The same floor
# `_side_y` in lower_body_module applies, so the two side-view measures agree
# about what counts as visible. trunk_flex_module applies no floor at all,
# which is why it will happily report a confident angle for a participant who
# is half out of frame.
VIS_MIN = 0.5


def _px(lm_side, idx, sx, sy):
    """
    One landmark in pixel-like coordinates, or None if not visible enough.

    MediaPipe normalises x by image width and y by image height, so on a
    non-square frame the raw normalised pair is anisotropically scaled and any
    angle taken from it is wrong. On the iPhone's 16:9 frame that distortion
    runs to 8-16 degrees through the middle of a squat (measured), which is
    larger than every effect this module exists to measure. Multiplying back by
    (w, h) undoes it exactly.
    """
    if lm_side is None:
        return None
    try:
        p = lm_side[idx]
    except (IndexError, TypeError):
        return None
    if float(getattr(p, "visibility", 1.0)) < VIS_MIN:
        return None
    return np.array([float(p.x) * sx, float(p.y) * sy], dtype=np.float64)


def _vis(lm_side, idx):
    if lm_side is None:
        return 0.0
    try:
        return float(getattr(lm_side[idx], "visibility", 1.0))
    except (IndexError, TypeError):
        return 0.0


def angle_2d(a, b, c):
    """Angle at b, in degrees, between segments b->a and b->c."""
    if a is None or b is None or c is None:
        return None
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    cosv = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosv)))


def knee_flexion_angle_2d(lm_side, side, sx, sy):
    """Thigh-to-shank angle at the knee. 180 is a straight leg."""
    ids = SIDE_IDS[side]
    hip = _px(lm_side, ids["hip"], sx, sy)
    knee = _px(lm_side, ids["knee"], sx, sy)
    ankle = _px(lm_side, ids["ankle"], sx, sy)
    return angle_2d(hip, knee, ankle)


def hip_flexion_angle_2d(lm_side, side, sx, sy):
    """Torso-to-thigh angle at the hip. Closes as the torso folds forward."""
    ids = SIDE_IDS[side]
    sh = _px(lm_side, ids["shoulder"], sx, sy)
    hip = _px(lm_side, ids["hip"], sx, sy)
    knee = _px(lm_side, ids["knee"], sx, sy)
    return angle_2d(sh, hip, knee)


def trunk_vertical_angle_2d(lm_side, side, sx, sy):
    """
    Trunk lean from image vertical, in degrees. 0 is upright.

    Unlike the trunk-shin angle the front view uses, this needs a true vertical
    -- which the side camera supplies only if it is level. Mount it level.
    """
    ids = SIDE_IDS[side]
    sh = _px(lm_side, ids["shoulder"], sx, sy)
    hip = _px(lm_side, ids["hip"], sx, sy)
    if sh is None or hip is None:
        return None
    v = sh - hip
    if np.linalg.norm(v) < 1e-9:
        return None
    # Image y grows downward, so "up" is -y.
    return angle_2d(sh, hip, hip + np.array([0.0, -np.linalg.norm(v)]))


class SideLowerBody:
    """
    Sagittal-plane lower-body measurement from the side camera.

    Supplies angles and an angular velocity. It holds no rep state and counts
    nothing -- SquatTracker owns the rep clock, and this exists to give it a
    cleaner knee angle than the front view can.
    """

    # Smoothing on the knee angle before differentiating. Matches
    # SquatTracker's default so the two see comparably smoothed signals.
    EMA_ALPHA = 0.35

    # A dropped frame must not be read as a huge angular velocity, and a long
    # gap must not be extrapolated across. Velocity is reported per second, so
    # nothing here is keyed to frame rate.
    MAX_DT_S = 0.5

    # The far leg is occluded, so the near leg is chosen by visibility. Only
    # switch when the other leg is clearly better for a sustained stretch --
    # flipping legs mid-rep would put a step change into the angle that looks
    # exactly like a movement fault.
    SWITCH_MARGIN = 0.15
    VIS_EMA_ALPHA = 0.1

    def __init__(self, ema_alpha=None, frame_wh=(1920, 1080)):
        self.EMA_ALPHA = float(ema_alpha or self.EMA_ALPHA)
        self.frame_wh = frame_wh

        self.near_side = None
        # None until the first observation seeds it. Starting these at 0.0 and
        # letting them climb costs roughly seven frames -- most of a second at
        # the rate the side pose model actually runs -- before any angle is
        # reported, and it pays that cost again after every dropout.
        self._vis_ema = {"left": None, "right": None}

        self.knee_ema = None
        self._prev_knee = None
        self._prev_time = None
        self.knee_vel = 0.0

    # ------------------------------------------------------------------

    def _limb_visibility(self, lm_side, side):
        ids = SIDE_IDS[side]
        return float(np.mean([_vis(lm_side, ids[k])
                              for k in ("hip", "knee", "ankle")]))

    def _pick_near_side(self, lm_side):
        """
        Track which leg faces the camera, with hysteresis.

        Returns None while neither leg is visible enough to measure, so a
        participant who has walked out of frame yields no angle rather than an
        angle built from extrapolated landmarks.
        """
        for s in ("left", "right"):
            v = self._limb_visibility(lm_side, s)
            prev = self._vis_ema[s]
            self._vis_ema[s] = v if prev is None else (
                self.VIS_EMA_ALPHA * v + (1.0 - self.VIS_EMA_ALPHA) * prev)

        best = max(self._vis_ema, key=lambda k: self._vis_ema[k])
        if self._vis_ema[best] < VIS_MIN:
            return None
        if self.near_side is None:
            self.near_side = best
        elif (best != self.near_side
              and self._vis_ema[best] - self._vis_ema[self.near_side]
              > self.SWITCH_MARGIN):
            self.near_side = best
        return self.near_side

    def update(self, lm_side, now, frame_wh=None):
        """
        `lm_side` is the side camera's image-space pose landmarks and `now` a
        wall-clock timestamp in seconds. `frame_wh` is the side frame's
        (width, height); pass the real one, because the aspect correction in
        `_px` depends on it.

        Every value is None when it could not be measured. None is not zero:
        zero would assert a straight leg, which is a measurement not made.
        """
        if frame_wh is not None:
            self.frame_wh = frame_wh
        sx, sy = float(self.frame_wh[0]), float(self.frame_wh[1])

        side = self._pick_near_side(lm_side) if lm_side is not None else None
        if side is None:
            self._prev_time = now
            return self._result(None, None, None, None)

        knee = knee_flexion_angle_2d(lm_side, side, sx, sy)
        hip = hip_flexion_angle_2d(lm_side, side, sx, sy)
        trunk = trunk_vertical_angle_2d(lm_side, side, sx, sy)

        if knee is None:
            self._prev_time = now
            return self._result(side, None, hip, trunk)

        if self.knee_ema is None:
            self.knee_ema = knee
        else:
            self.knee_ema = (self.EMA_ALPHA * knee
                             + (1.0 - self.EMA_ALPHA) * self.knee_ema)

        if self._prev_time is not None and self._prev_knee is not None:
            dt = now - self._prev_time
            if 1e-3 < dt <= self.MAX_DT_S:
                self.knee_vel = (self.knee_ema - self._prev_knee) / dt
        self._prev_knee = self.knee_ema
        self._prev_time = now

        return self._result(side, knee, hip, trunk)

    def _result(self, side, knee, hip, trunk):
        return {
            "near_side": side,
            "knee_angle": knee,
            "knee_angle_smoothed": self.knee_ema if knee is not None else None,
            # Positive while the knee extends, so it is positive on the ascent.
            "knee_vel_deg_s": self.knee_vel if knee is not None else None,
            "hip_angle": hip,
            "trunk_vertical_deg": trunk,
            "valid": knee is not None,
        }
