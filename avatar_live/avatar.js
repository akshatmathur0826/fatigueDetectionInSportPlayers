// avatar.js
//
// Live renderer for the fatigue avatar.
//
// The character and four baked clips come from avatar_bake/export_live_glb.py.
// Two clips per state -- one posed at zero fatigue, one at full fatigue -- and
// this file weights between them. Blending skeletons yields a real intermediate
// pose, which is why the fatigue sweep lives here rather than in a pixel bake:
// cross-fading rendered frames at neighbouring fatigue levels puts two heads on
// screen at once.
//
// TEMPO IS NOT A FUNCTION OF FATIGUE.
//
// Clip time is set from a wall clock in setClipTime(), and the only thing
// fatigue touches is a blend weight. Both variants of a clip are the same
// length frame for frame, so there is no path from the fatigue value to a
// duration -- not by convention, but because the code to do it is absent.
// The fixed 3.0 s/rep pace the study rests on therefore holds by construction,
// and holds even if this page renders at 12 fps.

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

// Report any failure back to the server. A page that dies silently looks
// identical to one that is merely slow, and this runs unattended during
// sessions.
for (const [ev, pick] of [['error', (e) => e.message],
                          ['unhandledrejection', (e) => String(e.reason)]]) {
  window.addEventListener(ev, (e) => {
    try {
      fetch('/debug?msg=' + encodeURIComponent('JSERROR ' + pick(e)));
    } catch (_) { /* nothing useful left to do */ }
  });
}

const qs = new URLSearchParams(location.search);
const clean = qs.has('clean');            // participant-facing: hide the panel
const still = qs.has('still');            // render one frame and stop
const fixedTime = qs.has('t') ? parseFloat(qs.get('t')) : null;

const meta = await (await fetch('./scene.json')).json();
const W = meta.width, H = meta.height;

// ---------------------------------------------------------------- renderer
const canvas = document.getElementById('view');
const stage = document.getElementById('stage');
const camImg = document.getElementById('cam');
const renderer = new THREE.WebGLRenderer({
  canvas, antialias: true, alpha: true, preserveDrawingBuffer: true,
});
renderer.setPixelRatio(1);                // 1:1 with the bake, for comparison
renderer.setSize(W, H, false);
renderer.setClearAlpha(0);
if (still) renderer.setClearColor(0xff00ff, 1);   // see verify_against_bake.py
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;   // Blender used the Standard view

const scene = new THREE.Scene();

// Camera framing is computed by the exporter with the same arithmetic as
// setup_camera() in bake_blender.py, so the two renders can be compared.
const cam = new THREE.PerspectiveCamera(meta.camera.yfov_deg, W / H, 0.1, 100);
cam.position.set(0, meta.camera.height, meta.camera.distance);
cam.lookAt(0, meta.camera.height, 0);

// Three-point studio lighting, mirroring setup_lighting(). Blender's watts do
// not convert to three.js intensities, so these are matched by eye; the rig
// port is verified on the silhouette, which lighting cannot affect.
function areaLight(color, intensity, w, h, pos, target) {
  const l = new THREE.RectAreaLight(color, intensity, w, h);
  l.position.set(pos[0], pos[1], pos[2]);
  l.lookAt(target[0], target[1], target[2]);
  scene.add(l);
  return l;
}
areaLight(0xffffff, 22, 2.0, 2.0, [2.2, 2.6, 3.0], [0, 1.45, 0]);   // key
areaLight(0xffffff, 8, 3.0, 3.0, [-2.8, 1.5, 2.4], [0, 1.10, 0]);   // fill
areaLight(0xffffff, 16, 1.5, 1.5, [-1.6, 2.5, -2.8], [0, 1.55, 0]); // rim
scene.add(new THREE.AmbientLight(0x2a2c33, 1.4));                   // world

// The camera feed, as motion JPEG. Only attached once the stream actually
// delivers a frame: connecting the <img> unconditionally would leave a broken
// image behind the avatar whenever the app is not running.
if (!still) {
  camImg.addEventListener('load', () => {
    camImg.classList.add('live');
    stage.classList.add('with-cam');
  }, { once: true });
  camImg.addEventListener('error', () => {
    camImg.classList.remove('live');
    stage.classList.remove('with-cam');
  });
  camImg.src = '/camera.mjpg';
}

// ---------------------------------------------------------------- model
const gltf = await new GLTFLoader().loadAsync('./' + meta.glb);
const root = gltf.scene;
scene.add(root);

const clips = Object.fromEntries(gltf.animations.map((c) => [c.name, c]));
const mixer = new THREE.AnimationMixer(root);

// Every state is a pair: the same movement posed fresh and posed spent.
const states = {};
for (const [name, def] of Object.entries(meta.clips)) {
  const fresh = mixer.clipAction(clips[def.fresh]);
  const spent = mixer.clipAction(clips[def.spent]);
  for (const a of [fresh, spent]) {
    a.play();
    a.setLoop(THREE.LoopRepeat, Infinity);
    a.enabled = true;
    a.setEffectiveWeight(0);
  }
  states[name] = { fresh, spent, seconds: def.seconds,
                   breathPhase: def.breath_phase || 0 };
}

// Meshes carrying the eyelid shape key. Driven directly from fatigue rather
// than baked into the clips, so it stays a continuous dial.
const eyelidTargets = [];
root.traverse((o) => {
  const idx = o.morphTargetDictionary?.[meta.eyelid_shape_key];
  if (idx !== undefined) eyelidTargets.push({ mesh: o, idx });
});

// Bounding box of the posed character, reported for verify_against_bake.py.
// Chrome's --dump-dom can read the title, which is the least fragile channel
// out of a headless page.
if (qs.has('debug')) {
  const box = new THREE.Box3().setFromObject(root);
  const msg = 'BOX ' + [box.min.x, box.min.y, box.min.z,
                        box.max.x, box.max.y, box.max.z]
    .map((v) => v.toFixed(4)).join(' ')
    + ' | cam ' + [cam.position.x, cam.position.y, cam.position.z]
      .map((v) => v.toFixed(4)).join(' ') + ' fov ' + cam.fov.toFixed(3)
    + ' | canvas ' + JSON.stringify(canvas.getBoundingClientRect())
    + ' | window ' + window.innerWidth + 'x' + window.innerHeight
    + ' dpr ' + window.devicePixelRatio;
  document.title = msg;
  fetch('/debug?msg=' + encodeURIComponent(msg));

}


// ---------------------------------------------------------------- breathing
//
// Synthesised rather than sampled: rate, depth and harshness all have to move
// continuously with fatigue, and a looped recording cannot do that without
// audible seams.
//
// RATE IS LOCKED TO THE CLIP, NOT TO FATIGUE.
//
// The baked clips carry one breath per rep -- lungs empty at the top, full at
// the bottom, so the avatar inhales through the descent and exhales through
// the ascent. The phase comes from scene.json rather than being assumed here,
// so the sound cannot drift out of step with the chest if the bake changes.
// Locking rate to the rep also removes an entrainment risk: an audible rhythm
// that differed from the rep would pull the participant's pace off the
// metronome, and here there is no second rhythm to pull towards.
//
// Fatigue makes the breath louder, deeper and rougher. It never makes it
// faster.

const BREATH_BASE_GAIN = 0.14;    // quiet but clearly present at zero fatigue
const BREATH_FULL_GAIN = 0.55;    // clearly audible effort at full fatigue

const breath = {
  ctx: null, noise: null, body: null, turb: null,
  bodyGain: null, turbGain: null, out: null, ready: false, failed: false,

  init() {
    if (this.ctx || this.failed || qs.has('mute')) return;
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) { this.failed = true; return; }
    // Audio must never be able to take the avatar down with it. A machine with
    // no output device, or a policy that refuses the context, has to end up
    // with a silent avatar rather than a blank screen.
    try {
      this.ctx = new Ctx();
    } catch (e) {
      this.failed = true;
      return;
    }

    try {
    // Two seconds of white noise, looped. Breath is filtered noise; the
    // filters below do the shaping.
    const n = this.ctx.sampleRate * 2;
    const buf = this.ctx.createBuffer(1, n, this.ctx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < n; i++) d[i] = Math.random() * 2 - 1;
    this.noise = this.ctx.createBufferSource();
    this.noise.buffer = buf;
    this.noise.loop = true;

    // Low band is the body of the breath; the high band is the turbulence
    // that makes hard breathing sound hard rather than merely loud.
    this.body = this.ctx.createBiquadFilter();
    this.body.type = 'bandpass';
    this.body.frequency.value = 500;
    this.body.Q.value = 0.8;

    this.turb = this.ctx.createBiquadFilter();
    this.turb.type = 'bandpass';
    this.turb.frequency.value = 2200;
    this.turb.Q.value = 1.6;

    this.bodyGain = this.ctx.createGain();
    this.turbGain = this.ctx.createGain();
    this.out = this.ctx.createGain();
    this.bodyGain.gain.value = 0;
    this.turbGain.gain.value = 0;
    this.out.gain.value = 0.7;   // headroom: body + turbulence sum

    this.noise.connect(this.body).connect(this.bodyGain).connect(this.out);
    this.noise.connect(this.turb).connect(this.turbGain).connect(this.out);
    this.out.connect(this.ctx.destination);
    this.noise.start();
    this.ready = true;
    } catch (e) {
      this.failed = true;
      this.ready = false;
    }
  },

  // `t` is clip time and `phase` comes from the bake, so the airflow curve
  // lines up with the chest movement that was actually rendered.
  update(t, seconds, fatiguePct, phase = 0) {
    if (!this.ready) return null;
    const f = Math.min(1, Math.max(0, fatiguePct / 100));

    // Sound comes from airflow, and airflow is how fast the chest is moving --
    // the derivative of the baked sin() breath, not the breath itself. Gating
    // on position instead puts the loudest moment at the top of the inhale,
    // where the chest is momentarily still and a real breath is silent.
    const flow = Math.cos(2 * Math.PI * (t - phase) / seconds);
    const inhaling = flow > 0;
    const amp = Math.abs(flow);

    const level = (BREATH_BASE_GAIN + (BREATH_FULL_GAIN - BREATH_BASE_GAIN) * f)
                  * amp * amp;      // squared: sharper onset, less mush

    // Exhale carries more than inhale under effort, and increasingly so.
    const push = inhaling ? 1.0 : 1.0 + 0.5 * f;
    const now = this.ctx.currentTime;
    this.bodyGain.gain.setTargetAtTime(level * push, now, 0.02);
    this.turbGain.gain.setTargetAtTime(level * push * (0.10 + 0.55 * f), now, 0.02);
    this.body.frequency.setTargetAtTime(inhaling ? 620 : 380, now, 0.05);
    this.body.Q.setTargetAtTime(0.8 + 0.9 * f, now, 0.05);
    return { level: level * push, inhaling };
  },

  resume() {
    if (this.ctx && this.ctx.state === 'suspended') this.ctx.resume();
  },

  get blocked() {
    return !!(this.ctx && this.ctx.state === 'suspended');
  },
};

// ---------------------------------------------------------------- state
let fatigue = 0;          // 0..100, the value the study reports
let stateName = 'squat';  // which clip pair is active
let startedAt = performance.now() / 1000;

// Largest phase error tolerated before the clip is re-anchored. One frame at
// 24 fps. Correcting smaller errors than this would chase network jitter and
// show up as micro-stutter in the movement.
const PHASE_SLIP_S = 1 / 24;

// Re-anchor the clip clock so that `p` (0-1 through the rep) is true right
// now. The page keeps advancing on its own clock between updates -- this only
// corrects the origin -- so the movement stays smooth at any message rate.
function syncPhase(p) {
  const st = states[stateName];
  const want = p * st.seconds;
  const have = (performance.now() / 1000 - startedAt) % st.seconds;
  let drift = want - have;
  if (drift > st.seconds / 2) drift -= st.seconds;
  if (drift < -st.seconds / 2) drift += st.seconds;
  if (Math.abs(drift) > PHASE_SLIP_S) startedAt -= drift;
}

function setClipTime(now) {
  // Wall clock, not accumulated render deltas: a dropped frame must not stretch
  // the rep. Both variants are advanced to the identical time so the blend is
  // between two poses of the same instant.
  for (const [name, st] of Object.entries(states)) {
    const active = name === stateName;
    const w = Math.min(1, Math.max(0, fatigue / 100));
    st.fresh.setEffectiveWeight(active ? 1 - w : 0);
    st.spent.setEffectiveWeight(active ? w : 0);
    const t = fixedTime !== null ? fixedTime : (now - startedAt) % st.seconds;
    st.fresh.time = t;
    st.spent.time = t;
  }
  const lid = meta.eyelid_close_at_full_fatigue * Math.min(1, fatigue / 100);
  for (const { mesh, idx } of eyelidTargets) mesh.morphTargetInfluences[idx] = lid;

  const st = states[stateName];
  const bt = fixedTime !== null ? fixedTime : (now - startedAt) % st.seconds;
  const r = breath.update(bt, st.seconds, fatigue, st.breathPhase);
  if (audioLine && !still) {
    const state = breath.failed ? 'unavailable'
                : !breath.ctx ? 'not started'
                : breath.ctx.state;
    audioLine.textContent = 'audio ' + state
      + (r ? '  ' + (r.inhaling ? 'in' : 'ex') + '  level '
             + r.level.toFixed(3) : '  level -');
  }
}

function frame() {
  const now = performance.now() / 1000;
  setClipTime(now);
  mixer.update(0);          // weights and times are set above; advance nothing
  renderer.render(scene, cam);
  if (!still) requestAnimationFrame(frame);
}

// ---------------------------------------------------------------- inputs
const panel = document.getElementById('panel');
const slider = document.getElementById('fatigue');
const fval = document.getElementById('fval');
const sval = document.getElementById('sval');
const status = document.getElementById('status');
const audioLine = document.getElementById('audio');
const gate = document.getElementById('gate');
if (clean || still) panel.classList.add('hidden');
if (still) gate.classList.add('hidden');   // screenshots must not see it
// Screenshots are compared against Blender's RGBA output, so the page must not
// paint a background behind the character.
if (still) {
  document.body.style.background = '#ff00ff';
  // Headless Chrome refuses to make a window narrower than 500 px, so the
  // centred canvas lands 47.5 px in and every screenshot comparison is off by
  // that much. Pinning it to the corner makes the top-left of the image the
  // top-left of the render, whatever width Chrome decides to give us.
  document.body.style.display = 'block';
  canvas.style.position = 'fixed';
  canvas.style.left = '0';
  canvas.style.top = '0';
}

function setFatigue(v) {
  fatigue = Math.min(100, Math.max(0, v));
  slider.value = String(fatigue);
  fval.textContent = fatigue.toFixed(0);
}
function setState(s) {
  if (states[s]) { stateName = s; sval.textContent = s; }
}
slider.addEventListener('input', () => setFatigue(parseFloat(slider.value)));

// Browsers refuse to start audio without a user gesture, so the participant
// screen needs one click before the breathing is audible. The panel says so
// until it happens.
if (!still) {
  breath.init();
  const wake = () => {
    breath.resume();
    // Only clear the gate once audio is genuinely running, not merely on the
    // click -- resume() can be refused, and a cleared gate would then be a
    // silent lie about the condition the participant is in.
    if (!breath.ctx || breath.ctx.state === 'running' || breath.failed) {
      gate.classList.add('hidden');
    }
  };
  for (const ev of ['click', 'keydown', 'touchstart']) {
    window.addEventListener(ev, wake, { once: false });
  }
  // If the browser never blocked us, do not make anyone click for nothing.
  setTimeout(() => {
    if (breath.failed || (breath.ctx && breath.ctx.state === 'running')) {
      gate.classList.add('hidden');
    }
  }, 300);
  setInterval(() => {
    if (breath.ctx && breath.ctx.state === 'running') gate.classList.add('hidden');
  }, 400);
}

if (qs.has('f')) setFatigue(parseFloat(qs.get('f')));
if (qs.has('state')) setState(qs.get('state'));

// Live values from the capture app. Server-sent events rather than a socket:
// the traffic is one-way and this needs no dependency beyond the standard
// library on the Python side.
if (!still) {
  const es = new EventSource('/events');
  es.onopen = () => { status.textContent = 'connected'; };
  setInterval(() => {
    if (breath.blocked) status.textContent = 'click anywhere to enable breathing';
  }, 500);
  es.onerror = () => { status.textContent = 'no app connected (slider is live)'; };
  es.onmessage = (e) => {
    const d = JSON.parse(e.data);
    if (typeof d.fatigue === 'number') setFatigue(d.fatigue);
    if (d.state) setState(d.state);
    if (typeof d.phase === 'number') syncPhase(d.phase);
    if (qs.has('debug')) {
      fetch('/debug?msg=' + encodeURIComponent(
        'RECV fatigue=' + fatigue.toFixed(1) + ' state=' + stateName));
    }
  };
}

// One render pass to settle skinning before anything screenshots the canvas.
setClipTime(performance.now() / 1000);
mixer.update(0);
renderer.render(scene, cam);
window.avatarReady = true;
frame();

// Breath envelope sampled across one rep at both extremes, so the audio can be
// checked without a speaker. Placed last: everything it touches is defined by
// the time this runs.
if (qs.has('debug')) {
  breath.init();
  const rep = states.squat.seconds;
  for (const pct of [0, 100]) {
    const rows = [];
    for (let i = 0; i <= 8; i++) {
      const r = breath.update(rep * i / 8, rep, pct, states.squat.breathPhase);
      rows.push(r ? (r.inhaling ? 'in ' : 'ex ') + r.level.toFixed(3) : 'off');
    }
    fetch('/debug?msg=' + encodeURIComponent('BREATH f=' + pct + ' | ' + rows.join('  ')));
  }
}
