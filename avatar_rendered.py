# avatar_rendered.py
#
# Playback renderer for the baked 3D avatar.
#
# The character is a Ready Player Me model (avatar_assets/cha_male_v3.glb) with
# a Mixamo skeleton and the 15 Oculus visemes. Blender renders it offline --
# see avatar_bake/ -- into a seamless idle loop plus one lip-synced clip per
# spoken line, packed into a single memory-mapped BGRA array.
#
# So at runtime this class does no 3D work, no TTS and no lip-sync analysis:
# it picks a frame index off a wall clock and hands back a view into the
# memmap. That keeps the OAK-D capture loop free of any avatar cost.
#
# Rebuild the assets after changing the spoken lines:
#
#     python3 avatar_bake/build.py
#
# Public API is unchanged from the old sprite renderer: speak(), speak_async(),
# get_frame(), and .audio.

import json
import os
import subprocess
import threading
import time
from typing import Dict, Optional

import cv2
import numpy as np
import simpleaudio as sa


class AvatarNotBakedError(RuntimeError):
    pass


class AvatarRenderer:
    def __init__(
        self,
        root: str,
        fps: int = 24,
        crossfade_frames: int = 4,
        allow_unbaked_speech: bool = True,
        **_legacy,
    ):
        """
        `fps` is accepted for call-site compatibility but the baked frame rate
        wins -- playing the frames at any other rate would desync the lips from
        the audio. Unknown keyword arguments from the old sprite renderer
        (avatar_dir, tween_s, tts_voice, ...) are accepted and ignored.
        """
        self.root = root
        self.pack_dir = os.path.join(root, "avatar3d", "pack")
        self.build_dir = os.path.join(root, "avatar3d")
        self.allow_unbaked_speech = allow_unbaked_speech
        self.crossfade_frames = max(0, int(crossfade_frames))

        manifest_path = os.path.join(self.pack_dir, "manifest.json")
        frames_path = os.path.join(self.pack_dir, "frames.npy")
        if not (os.path.exists(manifest_path) and os.path.exists(frames_path)):
            raise AvatarNotBakedError(
                "baked avatar not found in %s -- run: python3 avatar_bake/build.py"
                % self.pack_dir
            )

        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        self.fps = float(self.manifest["fps"])
        self.width = int(self.manifest["width"])
        self.height = int(self.manifest["height"])

        # Read-only view; the OS pages clips in on demand.
        self.frames = np.load(frames_path, mmap_mode="r")

        self.clips: Dict[str, dict] = self.manifest["clips"]
        if "idle" not in self.clips:
            raise AvatarNotBakedError("manifest has no idle clip")
        self.idle = self.clips["idle"]

        # Spoken line -> clip, so speak() can match on the exact text main.py
        # passes in. A line can be baked twice, standing and squatting, under
        # the same text, so the two are kept in separate tables rather than
        # letting one silently overwrite the other.
        self._by_text = {}
        self._squat_by_text = {}
        for name, c in self.clips.items():
            text = c.get("text")
            if not text:
                continue
            if c.get("squat"):
                self._squat_by_text[text] = name
            else:
                self._by_text[text] = name

        # Decode every line's audio up front. Speaking then costs nothing but
        # a .play(), so an alert can be fired straight from the capture loop
        # without a disk read landing between two frames.
        self._waves: Dict[str, sa.WaveObject] = {}
        for name, clip in self.clips.items():
            rel = clip.get("wav")
            if not rel:
                continue
            path = os.path.join(self.build_dir, rel)
            if os.path.exists(path):
                self._waves[name] = sa.WaveObject.from_wave_file(path)

        # simpleaudio's play() holds the GIL while it opens the output device,
        # so the first one stalls every thread for ~85 ms; later ones cost
        # ~14 ms. Burn that first open here, during the avatar's lazy init,
        # rather than on the capture loop when the first alert fires.
        try:
            sa.WaveObject(b"\x00\x00" * 256, 1, 2, 22050).play()
        except Exception:
            pass

        self.audio: Optional[sa.PlayObject] = None
        self._lock = threading.Lock()          # guards playback state
        self._speak_lock = threading.Lock()    # serialises stop/start
        self._speak_thread: Optional[threading.Thread] = None
        self._warned = set()

        # Active speech clip, guarded by _lock.
        self._clip: Optional[dict] = None
        self._clip_start = 0.0

        self._t0 = time.time()

        # ---- squat pacing ----
        self.squat = self.clips.get("squat")
        squat_meta = self.manifest.get("squat", {})
        self.rep_frames = int(squat_meta.get("rep_frames", 0) or 0)
        self.rep_seconds = float(squat_meta.get("rep_seconds", 0.0) or 0.0)
        self.down_seconds = float(squat_meta.get("down_seconds", 0.0) or 0.0)

        # "stand" plays the idle loop; "squat" paces the exercise.
        self.mode = "stand"
        self._squat_t0 = 0.0
        self._reps_done = 0
        # An alert raised mid-rep waits here until the next rep boundary.
        self._pending: Optional[str] = None

    # ------------------------------------------------------------------
    # Frame lookup
    # ------------------------------------------------------------------

    def _idle_frame(self, now: float) -> np.ndarray:
        """The background animation: idle standing, or the squat loop."""
        if self.mode == "squat" and self.squat is not None:
            n = self.squat["count"]
            i = int((now - self._squat_t0) * self.fps) % n
            return self.frames[self.squat["start"] + i]

        n = self.idle["count"]
        i = int((now - self._t0) * self.fps) % n
        return self.frames[self.idle["start"] + i]

    # ------------------------------------------------------------------
    # Squat pacing
    # ------------------------------------------------------------------

    def start_squats(self) -> None:
        """Begin pacing the exercise. Rep 1 starts at the top of the next frame."""
        if self.squat is None:
            print("[avatar] no baked squat clip -- staying in standing mode")
            return
        if self.mode != "squat":
            self.mode = "squat"
            self._squat_t0 = time.time()
            self._reps_done = 0

    def stop_squats(self) -> None:
        """
        Stop demonstrating and stand. Called once the participant has seen
        enough reps to have the tempo; they then continue on their own, which
        is the part of the set where slowing down is allowed to show.
        """
        if self.mode == "squat":
            self._reps_done = self.rep_count      # freeze the count where it is
        self.mode = "stand"
        self._pending = None

    def _squat_elapsed(self) -> float:
        return time.time() - self._squat_t0

    @property
    def rep_count(self) -> int:
        """Reps the avatar has completed since start_squats()."""
        if self.mode != "squat" or self.rep_seconds <= 0.0:
            return self._reps_done
        return self._reps_done + int(self._squat_elapsed() / self.rep_seconds)

    @property
    def rep_phase(self) -> float:
        """Position within the current rep, 0.0 at the top to 1.0 at the end."""
        if self.mode != "squat" or self.rep_seconds <= 0.0:
            return 0.0
        return (self._squat_elapsed() % self.rep_seconds) / self.rep_seconds

    @property
    def going_down(self) -> bool:
        if self.mode != "squat" or self.rep_seconds <= 0.0:
            return False
        return (self._squat_elapsed() % self.rep_seconds) < self.down_seconds

    def _blend(self, a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        t = float(np.clip(t, 0.0, 1.0))
        # Cosine ease; a linear ramp reads as a visible slide at these lengths.
        t = (1.0 - np.cos(t * np.pi)) * 0.5
        return cv2.addWeighted(a, 1.0 - t, b, t, 0.0)

    def get_frame(self) -> np.ndarray:
        """Current BGRA frame. Never blocks and never returns None."""
        now = time.time()

        with self._lock:
            clip = self._clip
            start = self._clip_start

        if clip is None:
            return self._idle_frame(now)

        i = int((now - start) * self.fps)
        n = clip["count"]

        if i >= n:
            with self._lock:
                if self._clip is clip:
                    self._clip = None
            return self._idle_frame(now)

        if i < 0:
            return self._idle_frame(now)

        frame = self.frames[clip["start"] + i]

        # A squat cue shares the squat loop's body animation and is entered on
        # a rep boundary, so it is already frame-continuous with what came
        # before. Blending it would cross-dissolve two near-identical poses and
        # read as a ghost.
        cf = 0 if clip.get("squat") else self.crossfade_frames
        if cf:
            # A standing clip and the idle loop sit at different points in the
            # breath cycle, so cutting between them pops. Ease across both seams.
            if i < cf:
                return self._blend(self._idle_frame(now), frame, (i + 1) / cf)
            if i >= n - cf:
                return self._blend(frame, self._idle_frame(now),
                                   (i - (n - cf) + 1) / cf)
        return frame

    # ------------------------------------------------------------------
    # Speech
    # ------------------------------------------------------------------

    @staticmethod
    def _norm(text: str) -> str:
        return " ".join(text.lower().split()).strip(" .")

    def _resolve(self, text: str) -> Optional[str]:
        """
        Clip for a line, preferring the squatting version while the avatar is
        pacing the exercise so it keeps squatting through the cue instead of
        standing up to deliver it.
        """
        tables = ([self._squat_by_text, self._by_text] if self.mode == "squat"
                  else [self._by_text, self._squat_by_text])
        for table in tables:
            if text in table:
                return table[text]
        key = self._norm(text)
        for table in tables:
            for spoken, name in table.items():
                if self._norm(spoken) == key:
                    return name
        return None

    def speak(self, text: str) -> None:
        """Play a baked line. Blocks only long enough to start the audio."""
        name = self._resolve(text)

        if name is None:
            self._speak_unbaked(text)
            return

        clip = self.clips[name]

        # A squatting cue is baked as a whole number of reps starting at the
        # top of one, so it can only be entered on a rep boundary. Waiting for
        # the next one keeps the participant's rhythm unbroken -- cutting in
        # mid-rep would jump the avatar's body to a different squat phase.
        # This runs on the speech thread, so the wait costs the capture loop
        # nothing.
        if clip.get("squat") and self.mode == "squat":
            wait = self._time_to_next_rep()
            if wait > 0.0:
                time.sleep(wait)

        with self._speak_lock:
            if self.audio is not None and self.audio.is_playing():
                self.audio.stop()

            wave = self._waves.get(name)

            # Opening the audio device costs ~85 ms the first time and ~12 ms
            # after. Straddle the call rather than timing from either side, so
            # the frame clock does not start a couple of frames out of step
            # with the audio it is supposed to match.
            before = time.time()
            play = wave.play() if wave is not None else None
            started = (before + time.time()) * 0.5

            with self._lock:
                self.audio = play
                self._clip = clip
                self._clip_start = started

    def _time_to_next_rep(self) -> float:
        """Seconds until the top of the next rep, 0 if not pacing squats."""
        if self.mode != "squat" or self.rep_seconds <= 0.0:
            return 0.0
        into = self._squat_elapsed() % self.rep_seconds
        return self.rep_seconds - into

    def _speak_unbaked(self, text: str) -> None:
        """
        Fallback for a line that was never baked: the alert still has to be
        heard, so synthesize it now and play it over the idle loop. There are
        no visemes for it, so the mouth will not move -- add the line to
        PHRASES in avatar_bake/common.py and re-bake to fix that.
        """
        if text not in self._warned:
            self._warned.add(text)
            print("[avatar] no baked lip-sync for %r -- playing audio only. "
                  "Add it to PHRASES in avatar_bake/common.py and re-run "
                  "avatar_bake/build.py" % text)

        if not self.allow_unbaked_speech:
            return

        try:
            tmp = os.path.join(self.build_dir, "runtime")
            os.makedirs(tmp, exist_ok=True)
            mp3 = os.path.join(tmp, "live.mp3")
            wav = os.path.join(tmp, "live.wav")
            subprocess.check_call(
                ["edge-tts", "--voice", "en-US-AndrewNeural",
                 "--text", text, "--write-media", mp3],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.check_call(
                ["afconvert", mp3, wav, "-f", "WAVE", "-d", "LEI16"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            if self.audio is not None and self.audio.is_playing():
                self.audio.stop()
            with self._lock:
                self.audio = sa.WaveObject.from_wave_file(wav).play()
        except Exception as e:
            print("[avatar] live TTS failed:", e)

    def speak_async(self, text: str) -> None:
        """
        Fire-and-forget.

        Baked lines are never dropped: opening the audio device blocks for tens
        of milliseconds, which has no business happening on the capture loop,
        and an escalating fatigue alert should cut over the previous one rather
        than queue behind it. _speak_lock keeps concurrent calls in order.

        An unbaked line has to shell out to edge-tts, so it is dropped if one
        is already in flight, to avoid piling up subprocesses.
        """
        if self._resolve(text) is None:
            if self._speak_thread is not None and self._speak_thread.is_alive():
                return

        self._speak_thread = threading.Thread(
            target=self.speak, args=(text,), daemon=True)
        self._speak_thread.start()

    def is_speaking(self) -> bool:
        with self._lock:
            return self._clip is not None
