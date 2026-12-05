Augmented Athlete: Real-Time Fatigue Detection and Embodied Avatar Coaching in Strength Training



Hardware Required

OAK-D Pro Wide (USB version)

USB 3.0 port

Python 3.9 – 3.11

Clone Repository
git clone https://github.com/akshatmathur0826/fatigueDetectionInSportPlayers.git


Install Python Dependencies


```pip install opencv-python
pip install mediapipe
pip install numpy
pip install pandas
pip install scikit-learn
pip install matplotlib
pip install depthai
```
Install Rhubarb Lip Sync

Rhubarb is not a Python package. It must be installed separately.

macOS

Using Homebrew:

brew install rhubarb-lip-sync

Or download binary from:
https://github.com/DanielSWolf/rhubarb-lip-sync/releases

Extract and add the executable to your PATH.

Windows

Download from:
https://github.com/DanielSWolf/rhubarb-lip-sync/releases

Extract the zip file

Add the extracted folder to your System PATH

python main.py

## Cameras

The front view defaults to the OAK-D. To run without it:

    python3 main.py --camera laptop --no-side

| Flag | Default | Meaning |
|---|---|---|
| `--camera {oak,laptop}` | `oak` | Front camera source |
| `--front-index N` | `0` | Webcam index, `--camera laptop` only |
| `--side-index N` | `1` | Webcam index for the side view |
| `--no-side` | off | Skip the side camera entirely |

`--camera oak` is unchanged and still the default, so switching back is just
dropping the flag.

A missing side camera is no longer fatal — it warns and continues, losing only
trunk flexion/extension, which is measured from the side view. `depthai` is
imported lazily, so the laptop path also works on a machine without it
installed.

### Accuracy caveat

The OAK-D supplies real depth; a webcam does not. On the laptop path, metric
joint positions come from MediaPipe's `pose_world_landmarks` — a monocular
estimate in metres, centred on the hips rather than the camera. Both use the
same axis convention and differ by a translation, so joint **angles** (all the
fatigue trackers actually consume) are equivalent, and the per-joint Kalman
depth filter is skipped because those landmarks arrive already smoothed.

Absolute distance from the camera is not recoverable this way. Treat laptop
runs as a development and demo mode: **numbers from the two modes are not
directly comparable and should not be pooled in results.**

## Exercise mode

    python3 main.py --exercise squat      # avatar paces squats
    python3 main.py                       # shoulder press (default, unchanged)

### Squat pacing

The avatar demonstrates the movement for the first `--demo-reps` reps (default
5), then stands down and the participant carries on alone. Earlier
shoulder-press sessions drifted because participants picked their own speed
from a standing start; showing the tempo first fixes that without pacing the
whole set.

**The set has to be self-paced to be measurable.** Slowing down is the
best-validated fatigue marker there is, and a metronome running to failure pins
mean velocity by construction — there is no room left to slow down. Pacing the
whole set also inverts two signals: under a forced tempo, fatigued participants
go *deeper* and *burstier* rather than shallower and slower (PLOS ONE 2023 n=21;
Erman et al. 2021 n=20, both 45 bpm to failure).
`SquatTracker(protocol="fully_paced")` holds those directions if you ever run
that variant.

**The baseline is taken after the avatar stops**, not from the demo reps. The
demo reps are paced and the scored reps are not, so a baseline built from them
would make the first free rep look like a change when all that happened is the
pacing went away. `begin_baseline()` restarts the reference at the handover;
the demo still does its job, because the participant has learned the tempo and
starts near it.

| | |
|---|---|
| Cadence | 1.5 s down + 1.5 s up = **3.0 s/rep, 20 reps/min** |
| Depth | thigh **8° off horizontal** at the bottom — a parallel squat |
| Form | hips travel back 0.27 m, knees stay forward of the ankle, feet planted |

On screen the participant gets a **DOWN/UP** cue, a progress bar through the
current rep, and `Rep N | you M` comparing the avatar's count to their own.

The avatar keeps squatting while it delivers a fatigue cue. Each spoken clip is
baked as a whole number of reps starting at the top of one, and an alert raised
mid-rep waits for the next rep boundary, so the rhythm the participant is
following never breaks.

Tuning lives in `avatar_bake/common.py` (`SQUAT_DOWN_S`, `SQUAT_UP_S`,
`SQUAT_DEPTH_M`, `SQUAT_HIP_SETBACK_M`). Changing any of them needs a re-bake.

### Fatigue weighting

`--exercise` selects how `raw_F` is computed, because the two exercises load
different joints:

| Mode | Formula |
|---|---|
| `shoulder` | `0.65*(0.7*shoulder + 0.3*elbow) + 0.35*trunk` — unchanged, so earlier runs stay comparable |
| `squat` | `0.75*squat_score + 0.25*trunk` |

Squats put almost no load through the shoulder or elbow, so on the original
formula `F` stays pinned near zero and **no fatigue prompt ever fires**.

## Squat tracking (`lower_body_module.py`)

`SquatTracker` is deliberately **not** built on the `ShoulderTracker` pattern.
A shoulder press is one joint on one limb at a time; a squat is bilateral, and
the knee and hip flex together. Scoring knee and hip as separate axes mostly
re-measures one thing — how deep the person went — and counts it twice.

Five signals, chosen so each adds information the others do not:

| Signal | Measure | Direction with fatigue | Weight |
|---|---|---|---|
| **velocity** | peak knee extension speed on the ascent | down | 0.30 |
| **coupling** | hip↔shoulder rise correlation, ascent, side view | down | 0.25 |
| **tempo** | seconds per rep | up | 0.20 |
| **depth** | knee flexion reached, degrees from straight | down | 0.15 |
| **lean** | hip angle, which closes as the torso folds forward | down | 0.06 |
| **valgus** | inter-knee ÷ inter-ankle distance | down | 0.04 |

Baseline is the first 3 reps **after the avatar stops**.

Velocity and tempo carry the most weight — the same slowing measured within the
rep and across it, and the best-supported marker in the literature
([Bakhshinejad et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12521083/),
11 squat studies, velocity consistently down). Tempo is only interpretable
because of the demo: everyone starts from the same demonstrated cadence, so
drift away from it is comparable between participants.

Depth keeps the conventional direction but a modest weight. The one measurement
of it in bodyweight squats found depth *increasing* with fatigue, but that was
under a forced tempo where sinking is the only way to give — self-paced, a
participant can slow down instead. Nobody has measured that case.

### Why coupling replaces peak trunk lean

The trunk measure is **hip↔shoulder timing**, not lean angle. Fresh, the hips
and chest rise in proportion through the ascent; fatigued, the hips lead and
the chest follows late. Measured as Pearson *r* between hip and shoulder
vertical velocity over the ascent, from the side camera's **image**
coordinates — MediaPipe's world landmarks are hip-centred, so hip height is
zero by construction there and hip travel cannot be recovered from them.

Peak lean was demoted to 0.10 because the evidence for it is split:
[Weeks et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4590784/) found
+5.3° in single-leg squat (n=60, p=0.001), but
[Gundersen et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11036245/)
found no effect of repetition range in the back squat (n=26, p≥0.196), with
**sex** a far stronger predictor. Lean angle is dominated by segment lengths
and hip-to-knee strength ratio — it says more about who the participant is than
how tired they are. Coupling is a timing measure, so it asks the same question
of every body.

The published effect is r 0.92 → 0.728 (PLOS ONE 2023). Coupling is therefore
scored on **absolute** change in *r*, not percent: *r* is bounded at 1, can
cross zero, and has no ratio scale, so a percentage on it is not interpretable.

Valgus is kept at token weight. A 2025 meta-analysis pooling 29 fatigue
protocols found the increase in knee valgus did not reach significance, so it
is recorded rather than relied on.

Rep segmentation stays on the front camera, so both views share one rep clock;
a dropped side frame costs the coupling signal for that rep and nothing else.
With `--no-side` the weights renormalise over the remaining four.

### Everything is relative to the participant

The measurement is within-subject: each participant is their own control. The
first `baseline_reps` (3) completed reps set the reference for all four
signals, the reference is then frozen, and every later rep is a percent change
from it. There is no normative "good squat" anywhere in the module, so a deep
squatter and a restricted one both start at zero — it measures change, not
quality.

That only holds if no absolute constant leaks back in, and three did. All three
are fixed:

**Reps are cut on normalised depth against each person's learned range**, not
fixed angles. A rule like "the rep ends above 165°" fails exactly when the data
matters most — a tiring participant stops locking out, so reps quietly stop
counting, the baseline never fills, and fatigue can never be detected. Verified
against simulated participants who top out at 158° and 150°: both count every
rep, where fixed thresholds count zero.

**Lean and valgus are sampled half-way down each participant's own baseline
descent** (`REF_FRAC = 0.5`), not at a shared angle and not at the bottom.
Reading them at the bottom lets someone who simply squats shallower look like
their form improved; reading them at a shared angle sits at a different
fraction of everyone's range, and a restricted participant whose bottom never
reaches it loses both signals silently. The descent is buffered and the value
interpolated at rep end, because the reference is not known until the baseline
reps have run.

**The range decays per second, not per frame.** A per-frame constant makes rep
segmentation depend on capture rate — at 60 fps it decays twice as fast as at
30 fps, so the same participant on two cameras would not score the same.
Verified stable from 15 to 90 fps.

If a signal has no baseline, its score is `None` and the **weights renormalise
over what is available** rather than treating it as zero — zero asserts "no
fatigue on this axis", which is a measurement that was not made.

Lean is scored on hip angle rather than trunk-vs-shin: the latter is unsigned,
so it collapses to zero and rises again if the torso passes through parallel
with the shin.

Four ROM profiles on an identical fatigue trajectory, before and after:

| participant | reps | before | after |
|---|---|---|---|
| deep (bottom 80→108°) | 12/12 | 1.000 | 1.000 |
| moderate (110→132°) | 12/12 | 0.964 | 0.987 |
| shallow (128→145°) | 11/12 | 0.700 *(capped)* | 0.937 |
| stiff (138→152°) | 2/12 | 0.000 *(no baseline)* | 0.860 |

On baseline size, a sweep at 4° per-rep variability gave score sd 0.110 / 0.078
/ 0.077 / 0.077 / 0.079 for n = 1 / 2 / 3 / 5 / 8. Past n=2 the noise stops
falling — the residual is in the 3-rep *current* window, not the baseline — and
past n=5 the mean drifts down because the baseline starts absorbing real
fatigue. **n=3 is the compromise, and sd ≈ 0.08 is the measurement floor.**

### Squat logging

`squat_rep_count`, `squat_depth_loss_pct`, `squat_vel_loss_pct`,
`squat_rep_seconds`, `squat_tempo_gain_pct`,
`squat_coupling_r`, `squat_coupling_drop`, `squat_lean_loss_pct`,
`squat_valgus_loss_pct`, `squat_asymmetry_deg`,
`squat_score`, plus `avatar_rep_count`, `avatar_rep_phase` and
`pace_error_reps` (positive = participant behind the avatar's tempo). All four
components are logged separately, so the weighting can be re-derived offline
without re-running a session.

## Avatar

The coaching avatar is a Ready Player Me character (`avatar_assets/cha_male_v3.glb`)
with a Mixamo skeleton and 17 shape keys: the 15 Oculus visemes plus `eyesClosed`
and `mouthSmile`.

It is **pre-rendered**. Blender bakes a seamless idle loop and one lip-synced
clip per spoken line into RGBA frames; at runtime `AvatarRenderer` just picks a
frame off a wall clock, so the capture loop pays no 3D, TTS or lip-sync cost
(`get_frame()` measures ~0.003 ms).

### Previewing

    python3 run_avatar.py             # idle loop; press 1-4 to speak a line
    python3 run_avatar.py "some text" # speak one line and exit

### Rebuilding

Needs `blender` (`brew install --cask blender`) and `edge-tts` on PATH.

    python3 avatar_bake/build.py

Three stages, each runnable on its own:

| Stage | Script | Output |
|---|---|---|
| 1 | `avatar_bake/prepare_audio.py` | `avatar3d/audio/` — wav + Rhubarb cues per line |
| 2 | `avatar_bake/bake_blender.py` | `avatar3d/frames/` — RGBA PNG sequences |
| 3 | `avatar_bake/pack_frames.py` | `avatar3d/pack/` — memmapped array + manifest |

A full bake is about 2 minutes for ~340 frames. Useful flags:

    blender -b --factory-startup --python avatar_bake/bake_blender.py -- --still
    blender -b --factory-startup --python avatar_bake/bake_blender.py -- --only idle

`--still` renders one frame for checking framing and lighting without baking
every clip.

### Changing what it says

Spoken lines live in `PHRASES` in `avatar_bake/common.py` and **must match the
strings passed to `speak_async()` in `main.py`**. A line that is not baked still
plays — the renderer falls back to live edge-tts over the idle loop — but its
mouth will not move, and it logs a warning saying so.

### Framing

`FRAMING` in `avatar_bake/common.py` selects `"full"`, `"mid"` or `"head"`.

This is the main quality trade-off. Full body shows posture and breathing, but
in the corner overlay the head is only around 30 px tall, so the lip-sync is
accurate yet hard to see. `"mid"` and `"head"` trade the body for a readable
face. Switching is a re-bake, not a code change.

### Overlay size

`AVATAR_SCALE` in `main.py` sets the overlay height as a fraction of the capture
frame. It is `1.0` — full height, anchored to the right edge, so on a 1280x720
feed the avatar is 405x720 and fills the right side of the view.

The render is a 9:16 portrait, so at full height it covers roughly the right
third of the width. That is as wide as it goes without distorting the aspect or
cropping the body; a wider presence would need `FRAMING = "mid"` or `"head"`,
which crop the body and so fill more width per unit of height.

`AVATAR_SCALE` is capped at the baked pack height when used, so raising it past
what the pack holds does nothing — the overlay just stops growing. To go higher,
raise the `"full"` render size in `_FRAMINGS` and `PACK_SCALE` in
`avatar_bake/common.py` together, then re-run `python3 avatar_bake/build.py`.
Changing only `PACK_SCALE` needs just `pack_frames.py`, which reuses the
rendered PNGs and takes seconds; changing the render size needs the full Blender
bake.

### Generated files

`avatar3d/` is generated. `avatar3d/pack/` and `avatar3d/audio/*.wav` are the
runtime assets; the PNG sequences under `avatar3d/frames/` are intermediates and
are gitignored (they are also the highest-resolution source if you need stills
for a paper).
