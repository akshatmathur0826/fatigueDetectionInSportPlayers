# avatar_rendered.py

import os
import json
import time
import subprocess
from typing import Dict, List, Optional
import threading
import cv2
import simpleaudio as sa
import numpy as np


class AvatarRenderer:
    def __init__(
        self,
        root: str,
        avatar_dir: str = "avatar",
        work_dir: str = "tmp_avatar",
        tts_voice: str = "Samantha",
        tts_rate: int = 180,
        fps: int = 30,
        tween_s: float = 0.10,
    ):
        self.root = root
        self.avatar_dir = os.path.join(root, avatar_dir)
        self.work_dir = os.path.join(root, work_dir)
        self.fps = fps
        self.tween_s = tween_s
        self.tts_voice = tts_voice
        self.tts_rate = tts_rate

        self.rhubarb_bin = os.path.join(
            root, "Rhubarb-Lip-Sync-1.14.0-macOS", "rhubarb"
        )

        self.wav_path = os.path.join(self.work_dir, "tts.wav")
        self.aiff_path = os.path.join(self.work_dir, "tts.aiff")
        self.cues_path = os.path.join(self.work_dir, "cues.json")

        # Rhubarb emits X,A..H (uppercase)
        self.rhubarb_map: Dict[str, str] = {
            "X": "x",
            "A": "a",
            "B": "m",  # m/b/p
            "C": "e",
            "D": "a",
            "E": "e",
            "F": "f",
            "G": "o",
            "H": "o",
        }

        self.frames: Dict[str, np.ndarray] = {}
        self.cues: List[dict] = []
        self.audio: Optional[sa.PlayObject] = None
        self.start_t = 0.0

        self.current = "x"
        self.prev = "x"
        self.transitioning = False
        self.transition_t = 0.0

        self._load_frames()
        self.idle_frame = self.frames["x"].copy()
        self._speak_lock = threading.Lock()
        self._speak_thread: Optional[threading.Thread] = None
    # ----------------------------------------------------

    def _load_frames(self) -> None:
        keys = ["x", "a", "e", "o", "f", "m"]

        base_path = os.path.join(self.avatar_dir, "x.png")
        base = cv2.imread(base_path, cv2.IMREAD_UNCHANGED)
        if base is None:
            raise RuntimeError(f"Missing/Unreadable avatar frame: {base_path}")

        # Ensure BGRA
        if base.ndim == 2:
            base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGRA)
        elif base.shape[2] == 3:
            base = cv2.cvtColor(base, cv2.COLOR_BGR2BGRA)

        h, w = base.shape[:2]

        for k in keys:
            p = os.path.join(self.avatar_dir, f"{k}.png")
            img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise RuntimeError(f"Missing/Unreadable avatar frame: {p}")

            # Ensure BGRA
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
            elif img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

            self.frames[k] = img

    def speak(self, text: str) -> None:
        os.makedirs(self.work_dir, exist_ok=True)

        # TTS -> AIFF
        subprocess.check_call([
            "say",
            "-v", self.tts_voice,
            "-r", str(self.tts_rate),
            "-o", self.aiff_path,
            text
        ])

        # AIFF -> WAV
        subprocess.check_call([
            "afconvert",
            self.aiff_path,
            self.wav_path,
            "-f", "WAVE",
            "-d", "LEI16"
        ])

        # Rhubarb -> cues.json
        subprocess.call(["chmod", "+x", self.rhubarb_bin])
        subprocess.check_call([
            self.rhubarb_bin,
            "-f", "json",
            "-o", self.cues_path,
            self.wav_path
        ])

        with open(self.cues_path, "r", encoding="utf-8") as f:
            self.cues = json.load(f).get("mouthCues", [])

        # Play audio
        self.audio = sa.WaveObject.from_wave_file(self.wav_path).play()
        self.start_t = time.time()

        # Reset animation state
        self.current = "x"
        self.prev = "x"
        self.transitioning = False
        self.transition_t = 0.0

    # ----------------------------------------------------

    def _shape_at(self, t: float) -> str:
        for c in self.cues:
            if float(c["start"]) <= t < float(c["end"]):
                return str(c["value"])
        return "X"

    # ----------------------------------------------------

    def get_frame(self) -> np.ndarray:
        # -------------------------------------------------
        # 1) IDLE STATE — always return a frame
        # -------------------------------------------------
        if not self.audio or not self.audio.is_playing():
            self.current = "x"
            self.prev = "x"
            self.transitioning = False
            return self.frames["x"].copy()

        # -------------------------------------------------
        # 2) SPEAKING STATE — lip sync active
        # -------------------------------------------------
        t = time.time() - self.start_t
        rh = self._shape_at(t)
        desired = self.rhubarb_map.get(rh, "x")

        if desired != self.current:
            self.prev = self.current
            self.current = desired
            self.transitioning = True
            self.transition_t = t

        if self.transitioning:
            alpha = (t - self.transition_t) / self.tween_s
            if alpha >= 1.0:
                alpha = 1.0
                self.transitioning = False

            return cv2.addWeighted(
                self.frames[self.prev],
                1.0 - alpha,
                self.frames[self.current],
                alpha,
                0.0
            )

        return self.frames[self.current].copy()
    
    
    def speak_async(self, text: str) -> None:
        # Prevent overlapping speeches
        if self._speak_thread and self._speak_thread.is_alive():
            return

        def _run():
            with self._speak_lock:
                self.speak(text)   # your existing blocking speak()

        self._speak_thread = threading.Thread(target=_run, daemon=True)
        self._speak_thread.start()