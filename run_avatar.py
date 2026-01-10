import os
import json
import time
import subprocess
from typing import Dict, List

import cv2
import simpleaudio as sa

# ============================================================
# PATHS
# ============================================================

ROOT = os.path.dirname(os.path.abspath(__file__))

RHUBARB_BIN = os.path.join(ROOT, "Rhubarb-Lip-Sync-1.14.0-macOS", "rhubarb")
AVATAR_DIR = os.path.join(ROOT, "avatar")
WORK_DIR = os.path.join(ROOT, "tmp_avatar")

AIFF_PATH = os.path.join(WORK_DIR, "tts.aiff")
WAV_PATH = os.path.join(WORK_DIR, "tts.wav")
CUES_PATH = os.path.join(WORK_DIR, "cues.json")

# ============================================================
# TTS
# ============================================================

TTS_VOICE = "Samantha"
TTS_RATE_WPM = 180

# ============================================================
# VIDEO OUTPUT
# ============================================================

SAVE_VIDEO = True
VIDEO_PATH = os.path.join(ROOT, "avatar_debug.mp4")
VIDEO_FPS = 30

# ============================================================
# ANIMATION
# ============================================================

DISPLAY_FPS = 30
TWEEN_S = 0.10   # crossfade duration (0.08–0.12 is good)

# ============================================================
# RHUBARB → SPRITE MAP
# ============================================================

RHUBARB_TO_FRAME: Dict[str, str] = {
    "X": "x",   # neutral
    "A": "a",
    "B": "m",   # m/b/p
    "C": "e",
    "D": "a",
    "E": "e",
    "F": "f",
    "G": "o",
    "H": "o",
}

# ============================================================
# HELPERS
# ============================================================

def ensure_exists(path: str, what: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{what} not found: {path}")


def tts_to_wav(text: str) -> None:
    os.makedirs(WORK_DIR, exist_ok=True)

    subprocess.check_call([
        "say",
        "-v", TTS_VOICE,
        "-r", str(TTS_RATE_WPM),
        "-o", AIFF_PATH,
        text
    ])
    ensure_exists(AIFF_PATH, "TTS AIFF output")

    subprocess.check_call([
        "afconvert",
        AIFF_PATH,
        WAV_PATH,
        "-f", "WAVE",
        "-d", "LEI16"
    ])
    ensure_exists(WAV_PATH, "TTS WAV output")


def run_rhubarb() -> None:
    ensure_exists(RHUBARB_BIN, "Rhubarb binary")
    ensure_exists(WAV_PATH, "WAV input")

    subprocess.call(["chmod", "+x", RHUBARB_BIN])
    subprocess.check_call([
        RHUBARB_BIN,
        "-f", "json",
        "-o", CUES_PATH,
        WAV_PATH
    ])
    ensure_exists(CUES_PATH, "Rhubarb output cues.json")


def load_cues() -> List[dict]:
    with open(CUES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    cues = data.get("mouthCues", [])
    if not cues:
        raise RuntimeError("No mouthCues found in cues.json")
    return cues


def rhubarb_shape_at_time(cues: List[dict], t: float) -> str:
    for c in cues:
        if float(c["start"]) <= t < float(c["end"]):
            return str(c["value"])
    return "X"


def read_frame(key: str):
    path = os.path.join(AVATAR_DIR, f"{key}.png")
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Missing image: {path}")
    return img


def play_wav() -> sa.PlayObject:
    wave = sa.WaveObject.from_wave_file(WAV_PATH)
    return wave.play()

# ============================================================
# MAIN
# ============================================================

def speak_with_avatar(text: str) -> None:
    # Check sprite assets
    for k in ["x", "a", "e", "o", "f", "m"]:
        ensure_exists(os.path.join(AVATAR_DIR, f"{k}.png"), f"Avatar frame {k}.png")

    # Audio + visemes
    tts_to_wav(text)
    run_rhubarb()
    cues = load_cues()

    # Load sprite frames
    frames = {k: read_frame(k) for k in ["x", "a", "e", "o", "f", "m"]}

    h, w = frames["x"].shape[:2]

    # Video writer
    video_writer = None
    if SAVE_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(VIDEO_PATH, fourcc, VIDEO_FPS, (w, h))

    # Audio start
    play_obj = play_wav()
    t0 = time.time()

    # Animation state
    current_key = "x"
    prev_key = "x"
    transitioning = False
    transition_start_t = 0.0

    frame_dt = 1.0 / DISPLAY_FPS
    next_tick = time.time()

    while play_obj.is_playing():
        now = time.time()
        if now < next_tick:
            time.sleep(next_tick - now)
        next_tick += frame_dt

        t = time.time() - t0

        rh = rhubarb_shape_at_time(cues, t)
        desired_key = RHUBARB_TO_FRAME.get(rh, "x")

        if desired_key != current_key:
            prev_key = current_key
            current_key = desired_key
            transitioning = True
            transition_start_t = t

        # FULL-FRAME RENDER
        if transitioning:
            alpha = (t - transition_start_t) / TWEEN_S
            if alpha >= 1.0:
                alpha = 1.0
                transitioning = False

            out = cv2.addWeighted(
                frames[prev_key],
                1.0 - alpha,
                frames[current_key],
                alpha,
                0
            )
        else:
            out = frames[current_key]

        # Optional debug text
        cv2.putText(
            out,
            f"rhubarb={rh} shown={current_key}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2
        )

        if SAVE_VIDEO and video_writer is not None:
            video_writer.write(out)

        cv2.imshow("Avatar (OpenCV)", out)
        if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
            play_obj.stop()
            break

    if SAVE_VIDEO and video_writer is not None:
        video_writer.release()
        print(f"[INFO] Video saved to {VIDEO_PATH}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    speak_with_avatar("Extreme fatigue. Take rest immediately.")
