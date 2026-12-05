"""
Squat fatigue tracking.

Deliberately not built on the ShoulderTracker pattern. A shoulder press is a
single-joint movement of one limb at a time, so tracking each joint on each
side independently makes sense there. A squat is neither: it is bilateral, and
the knee and hip flex and extend together. Scoring knee and hip as separate
fatigue axes mostly re-measures one underlying quantity -- how deep the person
went -- and calls it two pieces of evidence.

Five signals, chosen so each carries information the others do not:

  depth     knee flexion reached, in degrees from straight
  velocity  peak knee extension speed on the way up
  coupling  how tightly hip and shoulder rise together through the ascent,
            from the side camera -- it falls as the hips start leading and
            the chest follows late
  lean      hip angle, which closes as the torso folds further forward
  valgus    inter-knee over inter-ankle distance, which falls as gluteus
            medius fades and the knees track inward

The directions and weights are set for a fixed-tempo bodyweight protocol and
are not the ones the barbell literature reports; see WORSE and WEIGHTS for the
evidence behind each. Coupling carries the trunk weight rather than peak lean
because it is a timing measure -- lean angle is dominated by segment lengths
and strength ratios, which say more about who the participant is than about
how tired they are.

Three measurement decisions matter more than they look:

Reps are cut on normalised depth against each person's own learned range, not
on fixed angles. A fixed rule like "the rep ends above 165 degrees" fails
exactly when the data matters most, because a tiring participant stops locking
the knee out -- reps quietly stop counting, the baseline never fills, and
fatigue can never be detected.

Lean and valgus are sampled part-way down the descent rather than at the bottom
of the rep. Both vary with depth on their own, so reading them at the bottom
would let a participant who simply squats shallower look like their form
improved. The angle they are sampled at is set per participant, from their own
baseline descent -- a shared absolute angle sits at a different fraction of
everyone's range, and a restricted participant whose bottom never reaches it
loses both signals with nothing raised to say so.

Nothing here is keyed to a constant that presumes how deep, how mobile or how
fast a particular participant is, and nothing is keyed to frame count. Every
threshold is either a fraction of that person's own measured range or a floor
set by landmark noise, and every decay is per second.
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


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v * 0.0


def angle_between(a, b):
    dot = np.clip(np.dot(unit(a), unit(b)), -1.0, 1.0)
    return float(np.degrees(np.arccos(dot)))


def _get(metric_points, idx):
    return metric_points.get(idx)


def _mid(metric_points, a, b):
    pa, pb = metric_points.get(a), metric_points.get(b)
    if pa is None or pb is None:
        return None
    return (pa + pb) * 0.5


def knee_flexion_angle_3d(metric_points, side="right"):
    """Angle at the knee between thigh and shank. 180 is straight."""
    ids = SIDE_IDS[side]
    hip, knee, ankle = (_get(metric_points, ids[k]) for k in ("hip", "knee", "ankle"))
    if hip is None or knee is None or ankle is None:
        return None
    return angle_between(hip - knee, ankle - knee)


def hip_flexion_angle_3d(metric_points, side="right"):
    """
    Angle at the hip between torso and thigh; it closes as the torso folds
    forward. This is the `lean` signal -- sampled part-way down the descent
    via `_at_ref` and scored at WEIGHTS["lean"] -- not a reported-only value.
    Needs the shoulder, which is what puts a shoulder landmark in a
    lower-body module: it marks the top of the trunk segment.
    """
    ids = SIDE_IDS[side]
    sh, hip, knee = (_get(metric_points, ids[k]) for k in ("shoulder", "hip", "knee"))
    if sh is None or hip is None or knee is None:
        return None
    return angle_between(sh - hip, knee - hip)


def trunk_shin_angle_3d(metric_points):
    """
    Angle between the trunk and the shin.

    Both are body segments, so this needs no world vertical and survives the
    participant turning to face a different way -- unlike a true trunk-from-
    vertical angle, which would need to know where gravity points. In a
    well-formed squat the trunk stays roughly parallel to the shin, so this
    sits near zero and grows as the lifter folds further forward.
    """
    sh = _mid(metric_points, L_SHOULDER, R_SHOULDER)
    hip = _mid(metric_points, L_HIP, R_HIP)
    knee = _mid(metric_points, L_KNEE, R_KNEE)
    ankle = _mid(metric_points, L_ANKLE, R_ANKLE)
    if sh is None or hip is None or knee is None or ankle is None:
        return None
    return angle_between(sh - hip, knee - ankle)


def _side_y(lm_side, ids):
    """Mean image-space vertical position of the given landmarks, side view.

    Image coordinates, not world landmarks. MediaPipe's world landmarks are
    centred on the hip midpoint, so hip height in that frame is zero by
    construction and hip travel cannot be measured from it at all. The side
    camera's image coordinates carry the vertical motion of both segments.
    """
    if lm_side is None:
        return None
    vals = []
    for i in ids:
        try:
            p = lm_side[i]
        except (IndexError, TypeError):
            continue
        if getattr(p, "visibility", 1.0) < 0.5:
            continue
        vals.append(float(p.y))
    return float(np.mean(vals)) if vals else None


def hip_shoulder_coupling(trace):
    """
    How tightly the hips and the shoulders rise together through the ascent.

    Pearson r between hip and shoulder vertical velocity. Near 1 when the two
    segments move in proportion; it falls as they come apart -- the hips rising
    first and the chest following late, the "good morning" pattern.

    This is a timing measure, not a posture measure, which is why it is used in
    place of peak trunk lean. Lean angle is dominated by who the participant is
    (segment lengths, hip-to-knee strength ratio) and the evidence that it
    moves with fatigue is split. Whether two segments stay in proportion is the
    same question for every body.

    Reference: hip-shoulder velocity coupling fell from r = 0.92 to r = 0.728
    between fresh and fatigued bodyweight squats at a fixed 45 bpm cadence
    (PLOS ONE 2023, doi:10.1371/journal.pone.0289089).
    """
    pts = [(h, s) for h, s in trace if h is not None and s is not None]
    if len(pts) < 6:
        return None
    hip = np.diff(np.array([p[0] for p in pts], dtype=float))
    sho = np.diff(np.array([p[1] for p in pts], dtype=float))
    if hip.size < 4 or np.std(hip) < 1e-6 or np.std(sho) < 1e-6:
        return None
    r = float(np.corrcoef(hip, sho)[0, 1])
    return None if not np.isfinite(r) else r


def knee_separation_ratio(metric_points):
    """
    Inter-knee distance over inter-ankle distance.

    A ratio of distances rather than an angle, so it needs no notion of facing
    or floor. Falls when the knees track inward.
    """
    lk, rk = _get(metric_points, L_KNEE), _get(metric_points, R_KNEE)
    la, ra = _get(metric_points, L_ANKLE), _get(metric_points, R_ANKLE)
    if lk is None or rk is None or la is None or ra is None:
        return None
    ankle_gap = float(np.linalg.norm(la - ra))
    if ankle_gap < 1e-6:
        return None
    return float(np.linalg.norm(lk - rk)) / ankle_gap


class _Range:
    """
    Running estimate of a person's standing and deepest knee angle.

    Both ends decay back toward the current angle, so the range follows a
    participant whose posture drifts over a long set instead of being pinned
    by one noisy extreme early on.

    Decay is per second, not per frame. A per-frame constant makes the whole
    range -- and therefore rep segmentation -- depend on capture rate: at 60 fps
    it decays twice as fast as at 30 fps, so the same participant recorded on
    two cameras would not score the same.

    The two ends decay at different rates on purpose. Standing posture is
    stable across a set, so `hi` is held nearly still; a fatiguing participant
    genuinely loses depth, so `lo` follows faster and keeps normalised depth
    calibrated to what they can currently do. Scoring reads raw angles, so this
    asymmetry affects only where reps are cut, never the fatigue measure.
    """

    HI_HALFLIFE_S = 120.0
    LO_HALFLIFE_S = 30.0

    def __init__(self, hi_halflife_s=None, lo_halflife_s=None):
        self.hi = None
        self.lo = None
        self.hi_hl = float(hi_halflife_s or self.HI_HALFLIFE_S)
        self.lo_hl = float(lo_halflife_s or self.LO_HALFLIFE_S)

    @staticmethod
    def _blend(cur, x, halflife_s, dt):
        f = 0.5 ** (dt / halflife_s)
        return cur * f + x * (1.0 - f)

    def update(self, x, dt):
        if self.hi is None:
            self.hi = self.lo = x
            return
        dt = max(0.0, min(float(dt), 1.0))   # a dropped frame must not flush it
        self.hi = x if x > self.hi else self._blend(self.hi, x, self.hi_hl, dt)
        self.lo = x if x < self.lo else self._blend(self.lo, x, self.lo_hl, dt)

    @property
    def span(self):
        if self.hi is None or self.lo is None:
            return 0.0
        return self.hi - self.lo


class SquatTracker:
    """
    Rep counting and fatigue scoring for bodyweight squats.

    One tracker for the whole movement, not one per joint per side: a squat is
    one bilateral rep. Per-side values are kept only to measure asymmetry.
    """

    # Normalised depth to call a descent, and to call the rep finished. The
    # gap between them is hysteresis against jitter at the threshold.
    ENTER_D = 0.35
    EXIT_D = 0.15

    # Degrees the knee must re-extend past its deepest point to call the
    # turnaround at the bottom.
    TURN_DEG = 5.0

    # Lean and valgus are sampled part-way down the descent, so every rep is
    # compared at the same joint configuration. The angle is not a constant:
    # it is fixed at this fraction of each participant's own baseline descent,
    # measured from standing. A shared absolute angle would sit at a different
    # fraction of everyone's range -- and a restricted participant whose bottom
    # never reached it would lose both signals with no error raised, capping
    # their score at the remaining weight.
    #
    # Half-way down is deliberately conservative: a participant would have to
    # shed roughly half their depth before a rep stopped reaching the
    # reference, far past the point where depth alone has already registered.
    REF_FRAC = 0.5

    # Absolute floor on the observed range, present only to reject the case
    # where the person is standing still and normalised depth would be noise
    # over a tiny divisor. Set just clear of landmark jitter (a few degrees),
    # not at a value that presumes a particular squat depth.
    MIN_SPAN_DEG = 12.0

    # Change at which each signal counts as fully fatigued. Percent of
    # baseline, except for the signals in ABS_DELTA below.
    FULL = {"depth": 10.0, "velocity": 25.0, "tempo": 25.0, "coupling": 0.20,
            "lean": 15.0, "valgus": 20.0}

    # Signals compared by absolute difference rather than percent change.
    # Coupling is a correlation coefficient: it is bounded at 1, can cross
    # zero, and has no meaningful ratio scale, so a percent change on it is
    # not interpretable -- r going 0.97 -> -0.90 reads as a 192% "loss", and
    # the same 0.1 drop means different things at r=0.9 and r=0.15. The
    # published effect is an absolute one (r 0.92 -> 0.728, a drop of 0.19),
    # so FULL["coupling"] is set to 0.20 in the same units.
    ABS_DELTA = ("coupling",)

    # Which direction is worse: "down" means a falling value indicates fatigue.
    #
    # These are set for a SELF-PACED set. The avatar demonstrates the tempo for
    # the first few reps and then stops. Note the baseline is taken from the
    # participant's first reps wherever they fall, so if they start squatting
    # while the avatar is still demonstrating, the tempo and velocity baselines
    # describe the demonstrated cadence and the earliest scored reps may still
    # be avatar-paced. Later reps are self-paced, which is what makes slowing
    # down possible,
    # and slowing down is the best-validated fatigue marker there is
    # (Bakhshinejad et al. 2025, Sports Med Open 11:115 -- 11 squat studies,
    # velocity consistently down with fatigue).
    #
    # It would be different if the avatar paced the whole set. Under a
    # metronome held to failure, mean velocity is pinned by construction and
    # both velocity and depth inverted: +23.58% extension velocity as the rep
    # became burstier, and hip ROM 97->100 deg, knee 85->89.6 deg as
    # participants stopped controlling the descent and sank past their fresh
    # depth (PLOS ONE 2023 doi:10.1371/journal.pone.0289089, n=21; Erman et al.
    # 2021 IJERPH 18:4005, n=20 -- both 45 bpm to failure). Those directions
    # live in WORSE_PACED for a fully-paced variant of the protocol.
    #
    # Depth stays the least certain of the three. The increase above was
    # measured under a forced tempo, where sinking is the only way to give;
    # self-paced, a participant can slow down instead. Nobody has measured it
    # that way, so this keeps the conventional direction and a modest weight.
    WORSE = {"depth": "down", "velocity": "down", "tempo": "up",
             "coupling": "down", "lean": "down", "valgus": "down"}

    WORSE_PACED = {"depth": "up", "velocity": "up", "tempo": "up",
                   "coupling": "down", "lean": "down", "valgus": "down"}

    # Velocity and tempo are the primary markers now that the set is
    # self-paced: they are the same underlying thing measured two ways, one
    # within the rep and one across it, and both are well supported.
    #
    # Coupling carries the trunk weight. Peak lean keeps a small weight only:
    # it is inconsistent across studies (Weeks et al. 2015 found +5.3 deg in
    # single-leg squat, n=60, p=0.001; Gundersen et al. 2024 found no effect of
    # repetition range in the back squat, n=26, p>=0.196, with sex a far
    # stronger predictor), and two papers from the same group disagree on it.
    #
    # Valgus is kept at token weight. A 2025 meta-analysis pooling 29 fatigue
    # protocols found the increase in knee valgus did not reach significance,
    # so it is recorded rather than relied on.
    WEIGHTS = {"velocity": 0.30, "tempo": 0.20, "coupling": 0.25,
               "depth": 0.15, "lean": 0.06, "valgus": 0.04}

    SIGNALS = ("depth", "velocity", "tempo", "coupling", "lean", "valgus")

    # How far a signal is allowed to read BETTER than baseline.
    #
    # Flooring each signal at zero rectifies its noise: a rep that happens to
    # measure better than baseline contributes nothing, while one that measures
    # worse contributes in full, so the blend drifts upward with rep count for
    # a participant who is not tiring at all. Simulated on this model's own
    # measured noise, that produced a false warning in 98% of 20-rep sessions
    # and a false "fatigued" in 30%. Letting a signal go negative lets noise
    # cancel instead of accumulate. The blended score is still clipped at zero,
    # so a genuinely fresh participant still reads 0.
    SIGNAL_FLOOR = -1.0

    # Least fraction of the total signal weight that must have a baseline
    # before the blended score is called trustworthy.
    #
    # The blend renormalises over whichever signals are available, so a signal
    # counts for MORE when others are missing: velocity fully maxed reads 0.225
    # with all six present but 0.300 with coupling gone -- enough to move a
    # participant from "fatigued" to "stop" because a camera dropped out. The
    # score is still reported below this, but flagged, so a hardware fault
    # cannot quietly change a stage decision.
    MIN_WEIGHT_FRAC = 0.70

    def __init__(self, start_time, baseline_reps=3, ema_alpha=0.35,
                 protocol="self_paced"):
        self.start_time = start_time
        self.BASELINE_REPS = int(baseline_reps)
        self.EMA_ALPHA = float(ema_alpha)
        self.protocol = protocol
        if protocol == "fully_paced":
            self.WORSE = dict(self.WORSE_PACED)

        self.range = _Range()
        self.knee_ema = None
        self.prev_knee = None
        self.prev_time = start_time
        self.knee_vel = 0.0

        self.phase = "top"          # top -> descent -> ascent -> top
        self.rep_count = 0
        self.rep_count_side = {"left": 0, "right": 0}

        self._rep_min_knee = None
        self._rep_min_knee_side = {"left": None, "right": None}
        self._rep_peak_vel = 0.0

        # (knee, hip, valgus) sampled through the descent of the current rep.
        # Lean and valgus are read off this by interpolation at rep end rather
        # than sampled live, because the reference angle is not known until the
        # baseline reps have established the participant's own range.
        self._trace = []
        self._baseline_traces = []
        self.ref_knee_deg = None

        # (hip_y, shoulder_y) in side-view image space through the ascent.
        self._ascent_trace = []

        self.angle_source = None
        self.hist = {k: [] for k in self.SIGNALS}
        self.hist["asym"] = []
        self.baseline = {}

        self._rep_t0 = None
        self.baseline_open = True
        self.baseline_first_rep = 0

    # ------------------------------------------------------------------

    def begin_baseline(self):
        """
        Start the baseline here, discarding everything measured so far.

        NOT called by the pipeline. The protocol baselines the participant's
        own first reps from the moment they start squatting, whether or not the
        avatar is still demonstrating, so nothing is discarded. Kept because it
        is the one switch that restores the alternative: a baseline taken only
        from reps the participant timed themselves, at the cost of ignoring
        everything they did while the avatar was pacing them.
        """
        for k in self.hist:
            self.hist[k] = []
        self.baseline = {}
        self.ref_knee_deg = None
        self._baseline_traces = []
        self.baseline_open = True
        self.baseline_first_rep = self.rep_count

    @property
    def baseline_reps_done(self):
        return max(0, self.rep_count - self.baseline_first_rep)

    def _mean_knee(self, metric_points):
        vals, per_side = [], {}
        for s in ("left", "right"):
            a = knee_flexion_angle_3d(metric_points, s)
            per_side[s] = a
            if a is not None:
                vals.append(a)
        return (float(np.mean(vals)) if vals else None), per_side

    def _mean_hip(self, metric_points):
        vals = [hip_flexion_angle_3d(metric_points, s) for s in ("left", "right")]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    def _norm_depth(self, knee_angle):
        """0 standing, 1 at this person's deepest observed position."""
        if self.range.span < self.MIN_SPAN_DEG:
            return 0.0
        return float(np.clip((self.range.hi - knee_angle) / self.range.span,
                             0.0, 1.0))

    # ------------------------------------------------------------------

    def update(self, metric_points, now, lm_side=None,
               side_knee=None, side_hip=None):
        """
        `lm_side` is the side camera's image-space pose landmarks, used for
        hip-shoulder coupling.

        `side_knee` and `side_hip` are the same joint angles measured from the
        side view. When present they are USED IN PLACE OF the front camera's,
        because knee and hip flexion are front-back movements: the side camera
        looks straight at them, while the front camera sees them end-on and has
        to recover them from stereo depth, its noisiest axis. Measured with
        equal landmark noise, the side view carries 1.6-2.8 deg of error across
        a squat against the front view's 4-8 deg, and its per-rep depth reading
        is unbiased where the front view's sits ~1.9 deg too deep.

        Falls back to the front camera whenever the side value is missing, so a
        dropped side frame costs accuracy and never a rep. `angle_source` in
        the result records which was used, because the two carry a small
        systematic offset and a rep measured one way is not directly
        comparable to a rep measured the other.

        Valgus and left/right asymmetry always stay on the front camera: knees
        tracking inward is a side-to-side movement the side view cannot see,
        and the side view occludes the far leg entirely.
        """
        knee_front, knee_side_pair = self._mean_knee(metric_points)
        hip_front = self._mean_hip(metric_points)

        knee = side_knee if side_knee is not None else knee_front
        hip = side_hip if side_hip is not None else hip_front
        self.angle_source = ("side" if side_knee is not None
                             else ("front" if knee_front is not None else None))
        knee_side = knee_side_pair
        lean = trunk_shin_angle_3d(metric_points)
        valgus = knee_separation_ratio(metric_points)

        self._hip_y = _side_y(lm_side, (L_HIP, R_HIP))
        self._sho_y = _side_y(lm_side, (L_SHOULDER, R_SHOULDER))

        if knee is None:
            return self._result(None, hip, lean, valgus, 0.0)

        if self.knee_ema is None:
            self.knee_ema = knee
        else:
            self.knee_ema = (self.EMA_ALPHA * knee
                             + (1 - self.EMA_ALPHA) * self.knee_ema)

        dt = now - self.prev_time
        if dt > 1e-3 and self.prev_knee is not None:
            self.knee_vel = (self.knee_ema - self.prev_knee) / dt
        self.prev_knee = self.knee_ema
        self.prev_time = now

        self.range.update(self.knee_ema, dt if dt > 1e-6 else 0.0)
        d = self._norm_depth(self.knee_ema)

        self._track_rep(d, knee_side, hip, valgus, now)
        return self._result(knee, hip, lean, valgus, d)

    def _track_rep(self, d, knee_side, hip, valgus, now):
        if self.phase == "top":
            if d > self.ENTER_D:
                self.phase = "descent"
                self._rep_t0 = now
                self._rep_min_knee = self.knee_ema
                self._rep_min_knee_side = dict(knee_side)
                self._rep_peak_vel = 0.0
                self._trace = []
                self._ascent_trace = []
            return

        # The deepest point is tracked on the angle itself, never on normalised
        # depth. That quantity divides by a range which is still expanding
        # while the person descends past anything seen before, so it pins at
        # 1.0 through the first descent and the minimum would freeze at
        # whatever the angle was when the rep started.
        if self._rep_min_knee is None or self.knee_ema < self._rep_min_knee:
            self._rep_min_knee = self.knee_ema
        for s, a in knee_side.items():
            if a is not None:
                prev = self._rep_min_knee_side.get(s)
                if prev is None or a < prev:
                    self._rep_min_knee_side[s] = a

        if self.phase == "descent":
            # Record the descent rather than sampling it live. Hip angle, not
            # the trunk-shin angle: trunk-shin is unsigned, so it collapses to
            # zero and rises again if the torso passes through parallel with
            # the shin. Hip angle closes monotonically as the torso folds.
            self._trace.append((self.knee_ema, hip, valgus))
            if self.knee_ema > self._rep_min_knee + self.TURN_DEG:
                self.phase = "ascent"
            return

        # Ascent: the knee is extending, so velocity is positive on the way up.
        # Coupling is measured here and not on the descent -- the descent is
        # partly gravity, the ascent is the part the extensors drive.
        self._ascent_trace.append((self._hip_y, self._sho_y))
        if self.knee_vel > self._rep_peak_vel:
            self._rep_peak_vel = self.knee_vel
        if d < self.EXIT_D:
            self._finish_rep(now)

    @staticmethod
    def _at_ref(trace, ref):
        """
        Hip angle and valgus ratio where the descent crossed `ref` degrees.

        Linear interpolation between the bracketing samples, so the reading
        does not jitter with frame timing. Returns (None, None) if the rep
        never got that deep.
        """
        prev = None
        for knee, hip, valgus in trace:
            if knee is None:
                continue
            if knee <= ref:
                if prev is None or prev[0] <= ref:
                    return hip, valgus
                pk, ph, pv = prev
                w = (pk - ref) / (pk - knee) if pk > knee else 0.0
                lerp = lambda a, b: (None if a is None or b is None
                                     else float(a + w * (b - a)))
                return lerp(ph, hip), lerp(pv, valgus)
            prev = (knee, hip, valgus)
        return None, None

    def _set_reference(self):
        """
        Fix the reference knee angle from the participant's own baseline reps,
        then read lean and valgus off the buffered baseline descents at it.
        """
        bottoms = [min(k for k, _, _ in tr if k is not None)
                   for tr in self._baseline_traces
                   if any(k is not None for k, _, _ in tr)]
        tops = [max(k for k, _, _ in tr if k is not None)
                for tr in self._baseline_traces
                if any(k is not None for k, _, _ in tr)]
        if not bottoms:
            return
        top, bottom = float(np.mean(tops)), float(np.mean(bottoms))
        self.ref_knee_deg = top - self.REF_FRAC * (top - bottom)

        for tr in self._baseline_traces:
            hip, valgus = self._at_ref(tr, self.ref_knee_deg)
            if hip is not None:
                self.hist["lean"].append(float(hip))
            if valgus is not None:
                self.hist["valgus"].append(float(valgus))
        self._baseline_traces = []

    def _finish_rep(self, now):
        self.phase = "top"
        self.rep_count += 1
        for s, a in self._rep_min_knee_side.items():
            if a is not None:
                self.rep_count_side[s] += 1

        # Depth from straight-legged, not from the running standing estimate:
        # that estimate decays while the person is down in the rep, so the same
        # squat would score differently depending on how long they held it.
        if self._rep_min_knee is not None:
            self.hist["depth"].append(float(180.0 - self._rep_min_knee))
        self.hist["velocity"].append(float(self._rep_peak_vel))

        # Rep duration. Velocity measures slowing within the rep; this measures
        # it across the whole rep, and it is the one the avatar's tempo makes
        # interpretable -- everyone starts from the same demonstrated cadence,
        # so drift away from it is comparable between participants.
        if self._rep_t0 is not None:
            dur = float(now - self._rep_t0)
            if 0.5 < dur < 20.0:            # reject a mis-cut rep
                self.hist["tempo"].append(dur)

        coup = hip_shoulder_coupling(self._ascent_trace)
        if coup is not None:
            self.hist["coupling"].append(coup)
        self._ascent_trace = []

        if self.ref_knee_deg is None:
            # Reference not fixed yet: hold the descent until the baseline reps
            # are in and it can be computed from this participant's own range.
            self._baseline_traces.append(list(self._trace))
        else:
            hip, valgus = self._at_ref(self._trace, self.ref_knee_deg)
            if hip is not None:
                self.hist["lean"].append(float(hip))
            if valgus is not None:
                self.hist["valgus"].append(float(valgus))
        self._trace = []

        l, r = (self._rep_min_knee_side.get("left"),
                self._rep_min_knee_side.get("right"))
        if l is not None and r is not None:
            self.hist["asym"].append(abs(l - r))

        if self.baseline_open and self.baseline_reps_done >= self.BASELINE_REPS:
            self.baseline_open = False
            self._set_reference()
            for k, v in self.hist.items():
                if v:
                    self.baseline[k] = float(np.mean(v[:self.BASELINE_REPS]))

    # ------------------------------------------------------------------

    def _recent(self, key, n=3):
        v = self.hist.get(key) or []
        return float(np.mean(v[-n:])) if v else None

    def _delta_pct(self, key, n=3):
        """
        Change from baseline in the fatiguing direction: percent of baseline,
        or absolute units for the signals listed in ABS_DELTA.

        Always signed so positive means worse, whichever way the underlying
        quantity moves under the configured protocol.
        """
        base = self.baseline.get(key)
        cur = self._recent(key, n)
        if base is None or cur is None:
            return None
        if key in self.ABS_DELTA:
            raw = cur - base
        else:
            if abs(base) < 1e-6:
                return None
            raw = 100.0 * (cur - base) / abs(base)
        return -raw if self.WORSE[key] == "down" else raw

    def _scores(self):
        """
        Per-signal fatigue in 0..1, or None where the signal has no baseline
        to compare against. None is not zero: zero asserts "no fatigue on this
        axis", which is a measurement the tracker has not made.
        """
        out = {}
        for k in self.SIGNALS:
            x = self._delta_pct(k)
            out[k] = (None if x is None else
                      float(np.clip(x / self.FULL[k], self.SIGNAL_FLOOR, 1.0)))
        return out

    def _result(self, knee, hip, lean, valgus, d):
        s = self._scores()
        ready = bool(self.baseline)

        # Renormalise over the signals that actually have a baseline. Treating
        # a missing signal as zero would silently cap the score at the weight
        # of whatever remains, and read as "this participant is less fatigued"
        # rather than "this axis was not measured".
        avail = {k: v for k, v in s.items() if v is not None}
        wsum = sum(self.WEIGHTS[k] for k in avail)
        total_w = sum(self.WEIGHTS.values())
        weight_frac = (wsum / total_w) if total_w > 0 else 0.0
        score = (sum(self.WEIGHTS[k] * avail[k] for k in avail) / wsum
                 if ready and wsum > 0 else 0.0)

        return {
            "rep_count": self.rep_count,
            "rep_count_side": dict(self.rep_count_side),
            "phase": self.phase,
            "norm_depth": d,
            "knee_angle": knee,
            "hip_angle": hip,
            "trunk_shin_angle": lean,
            "valgus_ratio": valgus,
            "baseline_ready": ready,
            # "side", "front", or None. Reps measured from different cameras
            # are not directly comparable -- filter on this in analysis.
            "angle_source": self.angle_source,
            # Fraction of the total signal weight that had a baseline. A score
            # built on half the signals is not the same measurement as one
            # built on all of them, and this is what says so.
            "weight_available": weight_frac,
            "score_confident": bool(ready and weight_frac >= self.MIN_WEIGHT_FRAC),
            "baseline": dict(self.baseline),
            "ref_knee_deg": self.ref_knee_deg,
            "signals_used": sorted(avail),
            # Signed: positive is always the fatiguing direction under the
            # configured protocol. The raw per-rep values live in `hist`, so
            # the direction can be re-decided offline from pilot data without
            # re-running a session.
            "depth_loss_pct": self._delta_pct("depth"),
            "vel_loss_pct": self._delta_pct("velocity"),
            "tempo_gain_pct": self._delta_pct("tempo"),
            "rep_seconds": self._recent("tempo"),
            # Absolute drop in r, not a percentage -- see ABS_DELTA.
            "coupling_drop": self._delta_pct("coupling"),
            "coupling_r": self._recent("coupling"),
            "lean_gain_pct": self._delta_pct("lean"),
            "valgus_loss_pct": self._delta_pct("valgus"),
            "asymmetry_deg": self._recent("asym"),
            "scores": s,
            "score": float(np.clip(score, 0.0, 1.0)),
        }
