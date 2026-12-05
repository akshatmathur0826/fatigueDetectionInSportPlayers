# prepare_audio.py
#
# Step 1 of the bake: turn each spoken line into a PCM wav plus Rhubarb
# mouth cues. Runs on the host Python (needs edge-tts on PATH).
#
# This is the same edge-tts -> afconvert -> rhubarb chain the old renderer ran
# at runtime, moved offline so it happens once instead of on every alert.

import json
import os
import subprocess
import sys
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    AUDIO_DIR, PHRASES, RHUBARB_BIN, TTS_RATE, TTS_VOICE, slugify,
)


def wav_duration(path: str) -> float:
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def prepare_one(text: str, force: bool = False) -> dict:
    slug = slugify(text)
    mp3 = os.path.join(AUDIO_DIR, f"{slug}.mp3")
    wav = os.path.join(AUDIO_DIR, f"{slug}.wav")
    cues = os.path.join(AUDIO_DIR, f"{slug}.cues.json")

    if force or not os.path.exists(wav):
        print(f"  [tts]     {slug}")
        subprocess.check_call([
            "edge-tts",
            "--voice", TTS_VOICE,
            "--rate", TTS_RATE,
            "--text", text,
            "--write-media", mp3,
        ])
        # Rhubarb and simpleaudio both need plain PCM 16-bit.
        subprocess.check_call([
            "afconvert", mp3, wav, "-f", "WAVE", "-d", "LEI16",
        ])

    if force or not os.path.exists(cues):
        print(f"  [rhubarb] {slug}")
        subprocess.call(["chmod", "+x", RHUBARB_BIN])
        # Handing Rhubarb the known transcript switches it to the PocketSphinx
        # recognizer, which aligns phonemes far more accurately than guessing
        # them from the waveform alone.
        dialog = os.path.join(AUDIO_DIR, f"{slug}.txt")
        with open(dialog, "w", encoding="utf-8") as f:
            f.write(text)
        subprocess.check_call([
            RHUBARB_BIN, "-f", "json", "-o", cues, "--quiet",
            "--dialogFile", dialog,
            "--extendedShapes", "GHX",
            wav,
        ])

    with open(cues, "r", encoding="utf-8") as f:
        mouth_cues = json.load(f).get("mouthCues", [])

    return {
        "text": text,
        "slug": slug,
        "wav": wav,
        "cues": mouth_cues,
        "duration": wav_duration(wav),
    }


def main(force: bool = False) -> list:
    os.makedirs(AUDIO_DIR, exist_ok=True)
    out = []
    print(f"[audio] preparing {len(PHRASES)} phrase(s)")
    for text in PHRASES:
        info = prepare_one(text, force=force)
        print(f"          {info['slug']}  {info['duration']:.2f}s  "
              f"{len(info['cues'])} cues")
        out.append(info)

    index = os.path.join(AUDIO_DIR, "index.json")
    with open(index, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[audio] wrote {index}")
    return out


if __name__ == "__main__":
    main(force="--force" in sys.argv)
