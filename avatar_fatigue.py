# avatar_fatigue.py
#
# Playback for the fatigue-driven avatar, composited into the OpenCV window.
#
#   avatar = FatigueAvatar(root=ROOT)
#   bgra = avatar.frame(fatigue_pct=63.0, phase=0.42, state="squat")
#
# The frames come from avatar_bake/bake_fatigue_grid.py: the whole rep rendered
# at every 2% of fatigue. This module picks the nearest level and the right
# frame within the rep, so no 3D work, no skinning and no shading happens in
# the capture process.
#
# WHY NEAREST AND NOT INTERPOLATED
#
# Blending two rendered fatigue levels produces a double image -- the head sits
# in different places in the two frames. Snapping to the nearest level has no
# such artefact, and at 2% steps the silhouette moves 0.4 px on average, which
# is below what anyone can see. Fatigue also moves slowly, so crossings are
# infrequent.
#
# TEMPO IS NOT A FUNCTION OF FATIGUE.
#
# `phase` is supplied by the caller from the pacing clock. Fatigue selects
# which directory to read from and nothing else, so it cannot alter rep timing
# even in principle.

from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict

import cv2
import numpy as np

try:
    import simpleaudio as sa
except Exception:            # audio is optional; the avatar still renders
    sa = None


class FatigueGridMissing(RuntimeError):
    pass


# Decoding is ~2 ms. The cache holds a little over one rep at one level, which
# is the access pattern in practice: the same level replayed for many seconds.
CACHE_FRAMES = 96


class FatigueAvatar:
    def __init__(self, root: str, cache_frames: int = CACHE_FRAMES):
        self.dir = os.path.join(root, "avatar3d", "fatigue")
        meta_path = os.path.join(self.dir, "grid.json")
        if not os.path.exists(meta_path):
            raise FatigueGridMissing(
                "no fatigue grid at %s -- run:\n"
                "    blender -b --factory-startup --python "
                "avatar_bake/bake_fatigue_grid.py" % self.dir)
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.width = int(self.meta["width"])
        self.height = int(self.meta["height"])
        self.fps = float(self.meta["fps"])
        self._clips = self.meta["clips"]
        self._levels = {k: np.asarray(v["levels"], dtype=np.float32)
                        for k, v in self._clips.items()}
        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        # Units tripwire. Callers hold fatigue as a 0..1 fraction; this class
        # takes 0..100. Passing the fraction snaps every frame to level 0 and
        # the avatar silently stays fresh all session, which looks exactly like
        # a working avatar on a participant who is not tiring. Nothing can tell
        # 0.45 from 45 in a single call, so this watches the run of values.
        self._tiny_calls = 0
        self._warned_units = False
        self._cache_max = int(cache_frames)
        self._lock = threading.Lock()

    def levels(self, state: str) -> list:
        return list(self._clips[state]["levels"])

    def seconds(self, state: str) -> float:
        return float(self._clips[state]["seconds"])

    def _nearest_level(self, state: str, pct: float) -> int:
        lv = self._levels[state]
        return int(lv[int(np.argmin(np.abs(lv - float(pct))))])

    def _load(self, state: str, level: int, index: int):
        key = (state, level, index)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        path = os.path.join(self.dir, state, "f%03d" % level, "%03d.webp" % index)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.shape[2] == 3:                      # no alpha -> fully opaque
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        with self._lock:
            self._cache[key] = img
            while len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
        return img

    def frame(self, fatigue_pct: float, phase: float,
              state: str = "squat"):
        """
        One BGRA frame.

        fatigue_pct  0-100, snapped to the nearest baked level
        phase        0-1 through the clip, from the caller's clock
        state        'squat' or 'idle'
        """
        if state not in self._clips:
            state = "squat"
        if 0.0 < float(fatigue_pct) <= 1.0:
            self._tiny_calls += 1
            if self._tiny_calls > 300 and not self._warned_units:
                self._warned_units = True
                print("[warn] FatigueAvatar has seen 300 fatigue values in a "
                      "row between 0 and 1. It expects PERCENT (0-100); a "
                      "0-1 fraction pins the avatar at the fresh posture.")
        else:
            self._tiny_calls = 0

        n = int(self._clips[state]["frames"])
        index = int(float(phase) % 1.0 * n) % n
        level = self._nearest_level(state, fatigue_pct)
        return self._load(state, level, index)


# ----------------------------------------------------------------------
# Breathing
# ----------------------------------------------------------------------
#
# One breath per rep, synthesised per rep so it tracks fatigue continuously
# instead of stepping between recorded samples.
#
# Rate is locked to the rep -- lungs empty at the top, full at the bottom, the
# same phase the frames were baked with. Fatigue makes the breath louder,
# deeper and rougher, never faster. An audible rhythm that differed from the
# rep would pull the participant's pace off the metronome; here there is no
# second rhythm to drift towards.

SAMPLE_RATE = 22050

# Breathing is a fatigue cue, not ambience: silent while the participant is
# fresh, fading in once they are working. Below the onset there is no sound at
# all, so its arrival is itself information.
#
# The onset and the point it reaches full volume are handed in by the caller,
# which ties them to the study's own stage thresholds. Fixed percentages were
# tried first and were wrong: a fatigue score that in practice tops out around
# 40% never reaches an onset set at 30% for long, so the cue that was supposed
# to mark fatigue barely appeared. Anchoring to the thresholds means one set of
# numbers moves the prompts, the bar, the breathing and the aura together.
BREATH_ONSET_PCT = 30.0      # fallback only; main.py passes the real values
BREATH_FULL_PCT = 100.0
BREATH_START_GAIN = 0.10     # at the onset, just audible
BREATH_FULL_GAIN = 0.55


def _band(noise: np.ndarray, rate: int, centre: float, width: float):
    """Bandpass in the frequency domain -- no scipy, and exact."""
    spec = np.fft.rfft(noise)
    freq = np.fft.rfftfreq(noise.size, 1.0 / rate)
    shaped = spec * np.exp(-0.5 * ((freq - centre) / width) ** 2)
    return np.fft.irfft(shaped, n=noise.size)


class BreathSynth:
    """Plays one breath per rep, scaled by fatigue."""

    def __init__(self, rep_seconds: float, rate: int = SAMPLE_RATE,
                 onset_pct: float = BREATH_ONSET_PCT,
                 full_pct: float = BREATH_FULL_PCT):
        self.rate = int(rate)
        self.rep_seconds = float(rep_seconds)
        self.onset_pct = float(onset_pct)
        self.full_pct = max(float(full_pct), float(onset_pct) + 1e-6)
        self.enabled = sa is not None
        self._play = None
        n = int(self.rate * self.rep_seconds)
        rng = np.random.default_rng(7)           # fixed: every session alike
        noise = rng.standard_normal(n)
        # Two fixed bands mixed per sample, which gives a breath that changes
        # colour through the cycle without needing a time-varying filter.
        self._body = _band(noise, self.rate, 500.0, 320.0)
        self._turb = _band(noise, self.rate, 2200.0, 900.0)
        for a in (self._body, self._turb):
            a /= max(1e-9, np.abs(a).max())
        self._t = np.arange(n) / float(self.rate)

    def audible(self, fatigue_pct: float) -> bool:
        return float(fatigue_pct) >= self.onset_pct

    def buffer(self, fatigue_pct: float) -> np.ndarray:
        # Re-scaled to start at the onset rather than at zero, so the breath
        # arrives quietly and grows, instead of appearing at full volume the
        # instant the threshold is crossed.
        pct = float(fatigue_pct)
        f = (pct - self.onset_pct) / (self.full_pct - self.onset_pct)
        f = min(1.0, max(0.0, f))
        # Sound follows airflow, which is how fast the chest is moving -- the
        # derivative of the baked breath, not the breath itself. Gating on
        # position instead would put the loudest moment at the top of the
        # inhale, where a real breath is silent.
        # sin, not cos. The frames are baked with chest volume = -cos, so
        # airflow -- its derivative -- is sin: zero at the top and bottom where
        # the chest reverses, peaking mid-descent and mid-ascent. Using cos
        # here puts the loudest moment exactly where a real breath is silent.
        flow = np.sin(2.0 * np.pi * self._t / self.rep_seconds)
        inhaling = flow > 0
        level = (BREATH_START_GAIN + (BREATH_FULL_GAIN - BREATH_START_GAIN) * f) \
            * flow * flow
        level = level * np.where(inhaling, 1.0, 1.0 + 0.5 * f)
        mix = self._body * (1.0 - 0.25 * f) + self._turb * (0.10 + 0.55 * f)
        sig = mix * level
        peak = np.abs(sig).max()
        if peak > 0.99:                          # never clip the output
            sig = sig * (0.99 / peak)
        return (sig * 32767.0).astype(np.int16)

    def play_rep(self, fatigue_pct: float) -> None:
        """Start this rep's breath, replacing any still sounding."""
        if not self.enabled or not self.audible(fatigue_pct):
            return
        try:
            if self._play is not None and self._play.is_playing():
                self._play.stop()
            buf = self.buffer(fatigue_pct)
            self._play = sa.play_buffer(buf, 1, 2, self.rate)
        except Exception:
            self.enabled = False                 # a dead audio device is not fatal

    def stop(self) -> None:
        if self._play is not None:
            try:
                self._play.stop()
            except Exception:
                pass
            self._play = None


# ----------------------------------------------------------------------
# Pacing bell
# ----------------------------------------------------------------------
#
# Sounds the avatar's tempo during the demonstration reps so the participant
# can lock onto it by ear as well as by eye. Two distinct tones -- a higher one
# at the top of the rep, a lower one at the bottom -- so both halves of the
# movement are cued, not just the start.
#
# It stops when the demonstration does. After that the avatar follows the
# participant, and a bell still ticking at the old tempo would be telling them
# to ignore their own body.

BELL_TOP_HZ = 880.0
BELL_BOTTOM_HZ = 587.0
BELL_SECONDS = 0.18
BELL_GAIN = 0.35


def _bell(freq: float, rate: int, seconds: float, gain: float) -> np.ndarray:
    """A struck tone: two partials under a fast exponential decay."""
    t = np.arange(int(rate * seconds)) / float(rate)
    env = np.exp(-t * 22.0)
    sig = (np.sin(2 * np.pi * freq * t)
           + 0.35 * np.sin(2 * np.pi * freq * 2.76 * t))   # inharmonic, bell-like
    sig = sig * env
    sig = sig / max(1e-9, np.abs(sig).max()) * gain
    return (sig * 32767.0).astype(np.int16)


class PacingBell:
    """Audible metronome locked to the avatar's rep clock."""

    def __init__(self, rate: int = SAMPLE_RATE, gain: float = BELL_GAIN):
        self.rate = int(rate)
        self.enabled = sa is not None
        self._top = _bell(BELL_TOP_HZ, self.rate, BELL_SECONDS, gain)
        self._bottom = _bell(BELL_BOTTOM_HZ, self.rate, BELL_SECONDS, gain * 0.75)
        self._play = None

    def _hit(self, buf) -> None:
        if not self.enabled:
            return
        try:
            self._play = sa.play_buffer(buf, 1, 2, self.rate)
        except Exception:
            self.enabled = False

    def top(self) -> None:
        self._hit(self._top)

    def bottom(self) -> None:
        self._hit(self._bottom)


# ----------------------------------------------------------------------
# Mirroring the participant
# ----------------------------------------------------------------------
#
# Once the demonstration ends the avatar stops leading and starts copying. The
# frame is chosen from the participant's own squat depth, so the avatar is not
# merely matching their tempo -- it is at the same point in the movement they
# are. Slowing down, pausing at the bottom and taking longer between reps all
# come through without being modelled, because they are not simulated at all.

def phase_from_depth(norm_depth: float, going_down: bool,
                     down_fraction: float = 0.5) -> float:
    """
    Map the participant's squat depth to a position in the avatar's rep.

    norm_depth    0 standing, 1 at their deepest
    going_down    True on the descent, False on the ascent
    down_fraction how much of the baked rep is the descent (1.5 s of 3.0 s)

    The baked rep eases in and out with a raised cosine, so depth is not
    linear in time. Inverting that with arccos puts the avatar at the same
    depth as the participant rather than merely at the same fraction of the
    way through -- otherwise the two bodies would agree at the top and bottom
    and visibly disagree everywhere between.
    """
    d = min(1.0, max(0.0, float(norm_depth)))
    frac = float(np.arccos(1.0 - 2.0 * d) / np.pi)     # 0 at top, 1 at bottom
    if going_down:
        return frac * down_fraction
    return down_fraction + (1.0 - frac) * (1.0 - down_fraction)


# ----------------------------------------------------------------------
# Fatigue aura
# ----------------------------------------------------------------------
#
# A soft glow around the avatar's outline, growing with fatigue. Built from
# the frame's own alpha channel at composite time, so it needs no re-render --
# dilate the silhouette, blur it, tint it, and lay it under the body.
#
# A NOTE ON USING THIS IN THE STUDY
#
# The aura is not a bodily cue. It is a coloured indicator attached to a body,
# which is much closer to the energy bar than to posture or breathing. If the
# avatar condition carries an aura, both conditions contain a gauge and the
# comparison is no longer "a body versus a meter". Kept here because it was
# asked for, and off by default for that reason.

AURA_ONSET_PCT = 60.0        # fallback only; main.py passes the real values
AURA_FULL_PCT = 100.0
AURA_MAX_ALPHA = 0.55
AURA_COLOR_BGR = (40, 70, 255)     # warm red; BGR, not RGB
AURA_SPREAD_PX = 26


def aura_alpha(bgra: np.ndarray, fatigue_pct: float,
               spread: int = AURA_SPREAD_PX,
               onset_pct: float = AURA_ONSET_PCT,
               full_pct: float = AURA_FULL_PCT) -> np.ndarray | None:
    """
    Soft glow mask for one avatar frame, or None below the onset.

    Returned as a float mask in 0..1, the caller's to tint and composite.
    """
    pct = float(fatigue_pct)
    if pct < float(onset_pct) or bgra.shape[2] < 4:
        return None
    t = (pct - float(onset_pct)) / max(1e-6, float(full_pct) - float(onset_pct))
    t = min(1.0, max(0.0, t))

    a = bgra[:, :, 3]
    k = max(3, int(spread) | 1)                       # odd kernel for blur
    grown = cv2.dilate(a, np.ones((k // 3 * 2 + 1,) * 2, np.uint8))
    glow = cv2.GaussianBlur(grown, (k, k), 0).astype(np.float32) / 255.0
    # Subtract the body itself so the glow reads as a halo rather than as a
    # wash over the character.
    glow = np.clip(glow - a.astype(np.float32) / 255.0, 0.0, 1.0)
    return glow * (AURA_MAX_ALPHA * t)
