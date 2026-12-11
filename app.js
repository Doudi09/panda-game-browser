import {
  FilesetResolver,
  HandLandmarker
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

// ======================================================================
// 1. CONFIG  (same values as the Python / Gradio version)
// ======================================================================
const MODEL_URL = "./models/gesture/model.json";
const LABEL_MAP_URL = "./models/class_map.json";
const HAND_TASK_URL = "./models/hand_landmarker.task";

const JUMP_LABELS = new Set(["open"]);
const DUCK_LABELS = new Set(["fist"]);
const ENABLE_DUCK = DUCK_LABELS.size > 0;

const GESTURE_NAMES = {
  fist: "FIST",
  index: "INDEX FINGER",
  open: "OPEN PALM",
  peace: "PEACE",
  thumsup: "THUMBS UP"
};
const pretty = (l) => GESTURE_NAMES[l] ?? String(l).toUpperCase();
const JUMP_TXT = [...JUMP_LABELS].sort().map(pretty).join(" / ");
const DUCK_TXT = [...DUCK_LABELS].sort().map(pretty).join(" / ");

const MIN_CONF = 0.60;        // ignore predictions below this confidence
const SMOOTH_WINDOW = 3;      // majority vote (display + duck)
const INFERENCE_INTERVAL_MS = 100;

// Python does cv2.flip(frame, 1) BEFORE MediaPipe, so the classifier was
// trained on mirrored landmarks. The browser video is NOT flipped, so we
// mirror the x coordinate (x -> 1 - x) to get the exact same features.
const FLIP_X = true;

// ======================================================================
// 2. GAME CONSTANTS  (same as Python)
// ======================================================================
const W = 720, H = 360;
const GROUND_Y = 290;
const PLAYER_X = 100, PLAYER_W = 56;
const STAND_H = 70, DUCK_H = 44;

const JUMP_HEIGHT = 120;
const JUMP_DURATION = 0.9;
const START_SPEED = 140.0, MAX_SPEED = 260.0, ACCEL = 1.0;

const MAX_LIVES = 5;
const JUMP_BUFFER = 0.35;
const DUCK_BUFFER = 0.25;
const GRACE_PERIOD = 1.5;
const INVULN_TIME = 1.5;

// ======================================================================
// DOM
// ======================================================================
const canvas = document.querySelector("#game");
canvas.width = W;
canvas.height = H;
const ctx = canvas.getContext("2d");
const video = document.querySelector("#webcam");
const statusEl = document.querySelector("#status");
const gestureEl = document.querySelector("#gesture");
const scoreEl = document.querySelector("#score");
const startButton = document.querySelector("#startCamera");
const restartButton = document.querySelector("#restart");

const STATS = { frames: 0, err: "" };

let handLandmarker, classifier;
let indexToLabel = {};
let cameraStream;
let cameraReady = false;
let inferenceBusy = false;
let lastInferenceAt = 0;
let lastVideoTime = -1;
let lastTimestamp = 0;

function setStatus(m) { statusEl.textContent = m; }

// ======================================================================
// 3. MODELS + GESTURE RECOGNITION
// ======================================================================
async function loadModels() {
  setStatus("Loading TensorFlow.js classifier...");
  await tf.ready();
  classifier = await tf.loadLayersModel(MODEL_URL);

  const response = await fetch(LABEL_MAP_URL);
  if (!response.ok) throw new Error("Could not load class_map.json");
  indexToLabel = await response.json();

  setStatus("Loading MediaPipe hand model...");
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: HAND_TASK_URL },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.6,
    minTrackingConfidence: 0.5
  });

  setStatus("Models loaded. Enable your camera to play.");
}

function extractFeatures(landmarks) {
  const v = [];
  for (const p of landmarks) v.push(FLIP_X ? 1 - p.x : p.x, p.y, p.z);
  return v;
}

async function classifyHand(landmarks) {
  const features = extractFeatures(landmarks);
  if (features.length !== 63) return { label: null, conf: 0 };

  const input = tf.tensor2d([features], [1, 63]);
  let output;
  try {
    output = classifier.predict(input);
    const probs = await output.data();
    let best = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
    return {
      label: indexToLabel[String(best)] ?? indexToLabel[best] ?? null,
      conf: probs[best] ?? 0
    };
  } finally {
    input.dispose();
    if (output && typeof output.dispose === "function") output.dispose();
  }
}

// Same logic as Python on_frame()
function onGesture(label, conf) {
  const now = performance.now() / 1000;
  const good = label !== null && conf >= MIN_CONF;

  g.recent.push(good ? label : null);
  if (g.recent.length > SMOOTH_WINDOW) g.recent.shift();

  // majority vote, ties -> first inserted (like Counter.most_common)
  const counts = new Map();
  for (const r of g.recent) counts.set(r, (counts.get(r) || 0) + 1);
  let stable = null, bestN = 0;
  for (const [k, n] of counts) if (n > bestN) { stable = k; bestN = n; }
  g.stable = g.recent.length ? stable : null;

  g.label = label;
  g.conf = conf;
  g.lastFrame = now;

  // JUMP reacts instantly on the first detected frame (no voting)
  if (good && JUMP_LABELS.has(label)) g.jumpUntil = now + JUMP_BUFFER;
  // DUCK uses the smoothed label
  if (ENABLE_DUCK && g.stable !== null && DUCK_LABELS.has(g.stable)) {
    g.duckUntil = now + DUCK_BUFFER;
  }

  gestureEl.textContent = label
    ? `Gesture: ${pretty(label)} (${(conf * 100).toFixed(0)}%) · Active: ${g.stable ? pretty(g.stable) : "—"}`
    : "Gesture: no hand detected";
}

// ======================================================================
// 4. GAME STATE + LOGIC  (direct port)
// ======================================================================
const rnd = (a, b) => a + Math.random() * (b - a);
const randint = (a, b) => a + Math.floor(Math.random() * (b - a + 1));
const choice = (arr) => arr[Math.floor(Math.random() * arr.length)];
const R = Math.round;

function newClouds() {
  return Array.from({ length: 4 }, () => [rnd(0, W), rnd(30, 120), rnd(0.8, 1.5), rnd(6, 16)]);
}

function newGame() {
  return {
    mode: "ready", // ready | playing | dead
    clock: 0, t: 0, lastReal: null, deadAt: 0,
    score: 0,
    best: Number(safeGet("pandaBest") || 0),
    stars: 0, lives: MAX_LIVES, invuln: 0,
    speed: START_SPEED, scroll: 0,
    jumpT0: null, ducking: false,
    obstacles: [], coins: [], particles: [],
    clouds: newClouds(),
    nextGap: 600,
    recent: [], label: null, conf: 0, stable: null,
    lastFrame: 0, jumpUntil: 0, duckUntil: 0
  };
}

function safeGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
function safeSet(k, v) { try { localStorage.setItem(k, v); } catch { /* ignore */ } }

const g = newGame();

function resetRun() {
  Object.assign(g, {
    mode: "playing", clock: 0, score: 0, stars: 0, lives: MAX_LIVES,
    invuln: 0, speed: START_SPEED, jumpT0: null, ducking: false,
    obstacles: [], coins: [], particles: [], nextGap: 600
  });
}

function emit(x, y, n, colors, spread = 120, up = 140, r = 4, life = 0.6) {
  for (let i = 0; i < n; i++) {
    g.particles.push({
      x, y,
      vx: rnd(-spread, spread),
      vy: -rnd(20, up),
      life: life * rnd(0.6, 1.0),
      max: life,
      r: r * rnd(0.6, 1.2),
      col: choice(colors)
    });
  }
}

function updateParticles(dt) {
  for (const p of g.particles) {
    p.x += p.vx * dt;
    p.y += p.vy * dt;
    p.vy += 400 * dt;
    p.life -= dt;
  }
  g.particles = g.particles.filter((p) => p.life > 0);
}

function jumpOffset() {
  if (g.jumpT0 === null) return 0;
  const u = (g.clock - g.jumpT0) / JUMP_DURATION;
  if (u >= 1) { g.jumpT0 = null; return 0; }
  return 4 * JUMP_HEIGHT * u * (1 - u);
}

function obstacleRect(o) {
  if (o.kind === "bamboo") return [o.x, GROUND_Y - o.h, o.x + o.w, GROUND_Y];
  return [o.x, o.y - 12, o.x + o.w, o.y + 12];
}

function spawn() {
  const useBee = ENABLE_DUCK && g.clock > 8 && Math.random() < 0.30;
  if (useBee) {
    g.obstacles.push({ kind: "bee", x: W + 10, w: 34, y: GROUND_Y - 66 });
  } else {
    const w = choice([14, 28, 42]);
    const h = randint(40, 60);
    g.obstacles.push({ kind: "bamboo", x: W + 10, w, h });
    if (Math.random() < 0.55) {
      const cx = W + 10 + w / 2;
      for (const [dx, dy] of [[-34, 0], [0, -14], [34, 0]]) {
        g.coins.push({ x: cx + dx, y: GROUND_Y - 108 + dy });
      }
    }
  }
  g.nextGap = g.speed * rnd(2.5, 3.5);
}

const DUST = [[230, 210, 180], [210, 190, 160]];

function update(wantJump, wantDuck, dt, now) {
  if (g.mode === "ready") { if (wantJump) resetRun(); return; }
  if (g.mode === "dead") {
    if (wantJump && now - g.deadAt > 1.5) resetRun();
    return;
  }

  g.clock += dt;
  g.speed = Math.min(MAX_SPEED, g.speed + ACCEL * dt);
  g.score += dt * 10;
  g.scroll += g.speed * dt;
  g.invuln = Math.max(0, g.invuln - dt);

  const pcx = PLAYER_X + PLAYER_W / 2;

  // jump / duck input
  if (wantJump && g.jumpT0 === null) {
    g.jumpT0 = g.clock;
    emit(pcx, GROUND_Y, 8, DUST, 70, 50, 4, 0.4);
  }
  g.ducking = !!(wantDuck && g.jumpT0 === null);

  // move world
  for (const o of g.obstacles) o.x -= g.speed * dt;
  for (const c of g.coins) c.x -= g.speed * dt;
  g.obstacles = g.obstacles.filter((o) => o.x + o.w > -20);
  g.coins = g.coins.filter((c) => c.x > -20);

  const lastX = g.obstacles.reduce((m, o) => Math.max(m, o.x), -1e9);
  if (W - lastX >= g.nextGap) spawn();

  // player box
  const wasAir = g.jumpT0 !== null;
  const off = jumpOffset();
  if (wasAir && g.jumpT0 === null) emit(pcx, GROUND_Y, 8, DUST, 80, 40, 4, 0.4);
  const ph = g.ducking ? DUCK_H : STAND_H;
  const px1 = PLAYER_X + 12, px2 = PLAYER_X + PLAYER_W - 10;
  const py2 = GROUND_Y - off - 2;
  const py1 = GROUND_Y - off - ph + 4;

  // collect stars
  const pcy = (py1 + py2) / 2;
  const kept = [];
  for (const c of g.coins) {
    if (Math.abs(c.x - pcx) < 26 && Math.abs(c.y - pcy) < 32) {
      g.score += 50;
      g.stars += 1;
      emit(c.x, c.y, 12, [[255, 220, 60], [255, 255, 160], [255, 180, 60]], 140, 120, 4, 0.6);
    } else kept.push(c);
  }
  g.coins = kept;

  // collisions (forgiving hitboxes)
  if (g.clock > GRACE_PERIOD && g.invuln <= 0) {
    for (let i = 0; i < g.obstacles.length; i++) {
      const o = g.obstacles[i];
      let [ox1, oy1, ox2, oy2] = obstacleRect(o);
      ox1 += 8; oy1 += 8; ox2 -= 8; oy2 -= 3;
      if (px2 > ox1 && px1 < ox2 && py2 > oy1 && py1 < oy2) {
        g.lives -= 1;
        g.invuln = INVULN_TIME;
        g.obstacles.splice(i, 1);
        emit(pcx, (py1 + py2) / 2, 16,
          [[255, 90, 90], [255, 200, 80], [255, 255, 255]], 160, 140, 5, 0.6);
        if (g.lives <= 0) {
          g.mode = "dead";
          g.deadAt = now;
          g.best = Math.max(g.best, Math.floor(g.score));
          safeSet("pandaBest", String(g.best));
        }
        break;
      }
    }
  }
}

// ======================================================================
// 5. DRAWING HELPERS (all colours are RGB, same as OpenCV version)
// ======================================================================
const rgb = (c, a = 1) => (a === 1 ? `rgb(${c[0]},${c[1]},${c[2]})` : `rgba(${c[0]},${c[1]},${c[2]},${a})`);
const INK = [40, 40, 55];
const WHITE = [255, 255, 255];
const BLACK = [35, 35, 45];

function circle(x, y, r, col) {
  ctx.fillStyle = rgb(col);
  ctx.beginPath();
  ctx.arc(R(x), R(y), Math.max(0, r), 0, Math.PI * 2);
  ctx.fill();
}

function line(x1, y1, x2, y2, col, w) {
  ctx.strokeStyle = rgb(col);
  ctx.lineWidth = w;
  ctx.lineCap = "butt";
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function poly(pts, fill, stroke = null, sw = 1) {
  ctx.beginPath();
  pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  ctx.closePath();
  if (fill) { ctx.fillStyle = rgb(fill); ctx.fill(); }
  if (stroke) { ctx.strokeStyle = rgb(stroke); ctx.lineWidth = sw; ctx.lineJoin = "round"; ctx.stroke(); }
}

function ell(c, ax, fill, ang = 0, lineCol = INK, th = 2) {
  const cx = R(c[0]), cy = R(c[1]);
  const rx = Math.max(1, R(ax[0])), ry = Math.max(1, R(ax[1]));
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, (ang * Math.PI) / 180, 0, Math.PI * 2);
  ctx.fillStyle = rgb(fill);
  ctx.fill();
  if (lineCol) {
    ctx.strokeStyle = rgb(lineCol);
    ctx.lineWidth = th;
    ctx.stroke();
  }
}

function arc(cx, cy, rx, ry, a0, a1, col, w) {
  ctx.beginPath();
  ctx.ellipse(R(cx), R(cy), rx, ry, 0, (a0 * Math.PI) / 180, (a1 * Math.PI) / 180);
  ctx.strokeStyle = rgb(col);
  ctx.lineWidth = w;
  ctx.stroke();
}

function panel(x1, y1, x2, y2, alpha = 0.6, col = WHITE) {
  ctx.fillStyle = rgb(col, alpha);
  ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
}

const FONT = "'Segoe UI', system-ui, -apple-system, sans-serif";
function put(s, x, y, scale = 0.7, col = WHITE, thick = 2, center = false) {
  ctx.font = `${thick >= 2 ? "bold " : ""}${Math.round(scale * 29)}px ${FONT}`;
  ctx.textAlign = center ? "center" : "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillStyle = rgb(col);
  ctx.fillText(s, x, y);
}

function drawSky() {
  const grad = ctx.createLinearGradient(0, 0, 0, GROUND_Y);
  grad.addColorStop(0, rgb([110, 195, 255]));
  grad.addColorStop(1, rgb([255, 232, 245]));
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, GROUND_Y);
  ctx.fillStyle = rgb([0, 0, 0]);
  ctx.fillRect(0, GROUND_Y, W, H - GROUND_Y);
  circle(630, 62, 50, [255, 244, 200]);
  circle(630, 62, 34, [255, 226, 120]);
}

function drawHills(scroll) {
  const layers = [
    [238, 22, 150.0, 0.12, [178, 226, 190]],
    [258, 16, 95.0, 0.30, [130, 205, 140]]
  ];
  for (const [base, amp, period, speed, col] of layers) {
    const pts = [];
    for (let x = 0; x < W + 7; x += 6) {
      pts.push([x, base + amp * Math.sin((x + scroll * speed) / period)]);
    }
    pts.push([W + 6, GROUND_Y], [0, GROUND_Y]);
    poly(pts, col);
  }
}

function drawCloud(x, y, s) {
  const col = WHITE;
  circle(x, y, R(14 * s), col);
  circle(x + 18 * s, y - 9 * s, R(19 * s), col);
  circle(x + 38 * s, y, R(14 * s), col);
  ctx.fillStyle = rgb(col);
  ctx.fillRect(R(x), R(y), R(38 * s), R(14 * s));
}

function drawGround(scroll) {
  ctx.fillStyle = rgb([196, 146, 104]);
  ctx.fillRect(0, GROUND_Y, W, H - GROUND_Y);
  ctx.fillStyle = rgb([112, 204, 100]);
  ctx.fillRect(0, GROUND_Y, W, 14);
  line(0, GROUND_Y + 14, W, GROUND_Y + 14, [70, 150, 70], 3);

  const off = Math.floor(scroll) % 48;
  for (let i = -1; i < Math.floor(W / 48) + 2; i++) {
    const x = i * 48 - off;
    for (const dx of [0, 6, 12]) {
      line(x + dx, GROUND_Y, x + dx - 2 + Math.floor(dx / 6), GROUND_Y - 7, [80, 175, 80], 2);
    }
    circle(x + 24, GROUND_Y + 32, 3, [170, 120, 85]);
    circle(x + 8, GROUND_Y + 52, 2, [170, 120, 85]);
  }
}

function drawPanda(cx, feet, t, state, dead = false) {
  const swing = state === "run" ? Math.sin(t * 16) * 7 : 0;
  const bob = state === "idle" ? 2 * Math.sin(t * 4) : 0;

  let by, bax, hx, hy;
  if (state === "duck") {
    by = feet - 16; bax = [26, 13]; hx = cx + 12; hy = feet - 32;
  } else {
    by = feet - 26; bax = [21, 21]; hx = cx + 4; hy = feet - 52 + bob;
  }

  // legs
  if (state === "jump") {
    ell([cx - 16, feet - 7], [8, 6], BLACK, 20, null);
    ell([cx + 15, feet - 11], [8, 6], BLACK, -20, null);
  } else if (state === "duck" || state === "idle") {
    ell([cx - 12, feet - 5], [8, 6], BLACK, 0, null);
    ell([cx + 12, feet - 5], [8, 6], BLACK, 0, null);
  } else {
    ell([cx - 10 + swing, feet - 6], [8, 7], BLACK, 0, null);
    ell([cx + 10 - swing, feet - 6], [8, 7], BLACK, 0, null);
  }

  // back arm
  const adx = bax[0] - 2;
  if (state === "jump") ell([cx - adx, by - 12], [5, 11], BLACK, 25, null);
  else if (state === "duck") ell([cx - adx + 2, by + 2], [5, 9], BLACK, 70, null);
  else ell([cx - adx, by - 1 - swing * 0.7], [5, 11], BLACK, 15, null);

  // body
  ell([cx, by], bax, WHITE);
  ell([cx, by + bax[1] * 0.25], [bax[0] * 0.55, bax[1] * 0.55], [245, 245, 250], 0, null);

  // front arm
  if (state === "jump") ell([cx + adx, by - 14], [5, 11], BLACK, -25, null);
  else if (state === "duck") ell([cx + adx - 2, by + 2], [5, 9], BLACK, -70, null);
  else ell([cx + adx, by - 1 + swing * 0.7], [5, 11], BLACK, -15, null);

  // ears + head
  circle(hx - 15, hy - 16, 8, BLACK);
  circle(hx + 15, hy - 16, 8, BLACK);
  circle(hx - 15, hy - 16, 3, [255, 160, 180]);
  circle(hx + 15, hy - 16, 3, [255, 160, 180]);
  ell([hx, hy], [21, 19], WHITE);

  // eye patches
  ell([hx - 8, hy + 1], [6, 8], BLACK, -25, null);
  ell([hx + 8, hy + 1], [6, 8], BLACK, 25, null);
  if (dead) {
    for (const ex of [hx - 8, hx + 8]) {
      line(R(ex - 3), R(hy - 3), R(ex + 3), R(hy + 3), WHITE, 2);
      line(R(ex - 3), R(hy + 3), R(ex + 3), R(hy - 3), WHITE, 2);
    }
  } else {
    for (const ex of [hx - 8, hx + 8]) {
      circle(ex, hy - 1, 3, WHITE);
      circle(ex + 1, hy - 2, 1, BLACK);
    }
  }

  // nose, mouth, blush
  ell([hx, hy + 6], [4, 3], BLACK, 0, null);
  if (dead) arc(hx, hy + 14, 4, 3, 180, 360, INK, 1);
  else if (state === "jump") ell([hx, hy + 11], [3, 3], [225, 90, 115], 0, null);
  else arc(hx, hy + 8, 4, 3, 0, 180, INK, 1);
  circle(hx - 15, hy + 8, 4, [255, 175, 195]);
  circle(hx + 15, hy + 8, 4, [255, 175, 195]);
}

function drawBamboo(x, w, h) {
  const stalks = Math.max(1, Math.floor(w / 14));
  const sw = Math.floor(w / stalks);
  for (let i = 0; i < stalks; i++) {
    const sx = R(x + i * sw);
    const sh = i === Math.floor(stalks / 2) ? h : Math.floor(h * 0.8);
    const top = GROUND_Y - sh;
    ctx.fillStyle = rgb([96, 196, 84]);
    ctx.fillRect(sx, top, sw - 2, GROUND_Y - top);
    ctx.fillStyle = rgb([140, 225, 120]);
    ctx.fillRect(sx, top, 3, GROUND_Y - top);
    ctx.strokeStyle = rgb([50, 130, 50]);
    ctx.lineWidth = 1;
    ctx.strokeRect(sx + 0.5, top + 0.5, sw - 2, GROUND_Y - top);
    for (let ny = GROUND_Y - 14; ny > top; ny -= 16) {
      line(sx, ny, sx + sw - 2, ny, [50, 130, 50], 2);
    }
    const tip = [sx + Math.floor(sw / 2), top];
    for (const sgn of [-1, 1]) {
      poly([tip, [tip[0] + sgn * 16, tip[1] - 6], [tip[0] + sgn * 5, tip[1] + 5]], [70, 170, 70]);
    }
  }
}

function drawBee(x, y, t) {
  const cx = R(x + 17), cy = R(y);
  const flap = 5 + 4 * Math.sin(t * 40);
  ell([cx - 2, cy - 11], [8, flap], [215, 240, 255], 25, [150, 190, 230], 1);
  ell([cx + 8, cy - 11], [8, flap], [215, 240, 255], -25, [150, 190, 230], 1);
  ell([cx, cy], [16, 11], [255, 214, 60], 0, INK, 2);
  for (const dx of [-4, 4]) line(cx + dx, cy - 8, cx + dx, cy + 8, INK, 3);
  circle(cx - 10, cy - 2, 3, WHITE);
  circle(cx - 11, cy - 2, 1, INK);
  poly([[cx + 16, cy - 3], [cx + 23, cy], [cx + 16, cy + 3]], INK);
}

function starPts(cx, cy, r) {
  const pts = [];
  for (let i = 0; i < 10; i++) {
    const rr = i % 2 === 0 ? r : r * 0.45;
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    pts.push([cx + rr * Math.cos(a), cy + rr * Math.sin(a)]);
  }
  return pts;
}

function drawStar(cx, cy, r, t = 0) {
  r += Math.sin(t * 8) * 1.5;
  poly(starPts(cx, cy, r), [255, 220, 60], [230, 150, 20], 2);
}

function drawHeart(cx, cy, s, full = true) {
  const col = full ? [255, 85, 120] : [205, 205, 215];
  circle(cx - s / 2, cy - s / 4, R(s / 2) + 1, col);
  circle(cx + s / 2, cy - s / 4, R(s / 2) + 1, col);
  poly([[cx - s - 1, cy - s / 8], [cx + s + 1, cy - s / 8], [cx, cy + s]], col);
}

// ======================================================================
// 6. RENDER (same layout / overlays as the Python render())
// ======================================================================
function render(label, conf) {
  const t = g.t;

  drawSky();
  for (const c of g.clouds) drawCloud(c[0], c[1], c[2]);
  drawHills(g.scroll);
  drawGround(g.scroll);

  // stars
  for (const c of g.coins) drawStar(R(c.x), R(c.y), 11, t + c.x * 0.01);

  // obstacles
  for (const o of g.obstacles) {
    if (o.kind === "bamboo") drawBamboo(R(o.x), o.w, o.h);
    else drawBee(o.x, o.y + 3 * Math.sin(t * 6 + o.x * 0.02), t);
  }

  // panda
  const off = g.mode === "playing" ? jumpOffset() : 0;
  let state;
  if (g.mode !== "playing") state = "idle";
  else if (g.jumpT0 !== null) state = "jump";
  else if (g.ducking) state = "duck";
  else state = "run";

  // shadow
  ctx.beginPath();
  ctx.ellipse(PLAYER_X + PLAYER_W / 2, GROUND_Y + 6, R(24 - off * 0.08), 5, 0, 0, Math.PI * 2);
  ctx.fillStyle = rgb([90, 150, 90]);
  ctx.fill();

  const blink = g.mode === "playing" && g.invuln > 0 && Math.floor(t * 14) % 2 === 0;
  if (!blink) {
    drawPanda(PLAYER_X + Math.floor(PLAYER_W / 2), GROUND_Y - off - 1, t, state, g.mode === "dead");
  }

  // particles
  for (const p of g.particles) {
    const r = Math.max(1, R((p.r * p.life) / p.max + 1));
    circle(p.x, p.y, r, p.col);
  }

  // --- HUD
  panel(10, 10, 300, 74);
  put(`SCORE ${Math.floor(g.score)}`, 22, 40, 0.8, [60, 60, 110], 2);
  put(`BEST ${g.best}`, 22, 64, 0.5, [110, 110, 150], 1);
  drawStar(200, 59, 8);
  put(`x ${g.stars}`, 214, 64, 0.5, [110, 110, 150], 1);
  for (let i = 0; i < MAX_LIVES; i++) drawHeart(W - 32 - i * 36, 30, 11, i < g.lives);

  // gesture bar
  panel(10, H - 50, 440, H - 10, 0.55);
  if (label) {
    let act, acol;
    if (JUMP_LABELS.has(label)) { act = "JUMP!"; acol = [235, 120, 20]; }
    else if (DUCK_LABELS.has(label)) { act = "DUCK!"; acol = [40, 120, 230]; }
    else { act = "RUN"; acol = [40, 160, 70]; }
    put(`Hand: ${pretty(label)} ${Math.round(conf * 100)}%`, 22, H - 24, 0.5, [70, 70, 100], 1);
    put(act, 310, H - 22, 0.8, acol, 2);
  } else {
    let msg;
    if (STATS.err) msg = "ERROR: " + STATS.err;
    else if (STATS.frames === 0) msg = "Waiting for camera frames...";
    else msg = `No hand detected (camera frames: ${STATS.frames})`;
    put(msg, 22, H - 24, 0.45, [150, 70, 70], 1);
  }

  // --- overlays
  const nowS = performance.now() / 1000;
  if (g.mode === "ready") {
    panel(110, 80, W - 110, 215, 0.65);
    put("PANDA RUN", W / 2, 135, 1.6, [60, 60, 110], 3, true);
    const pulse = 0.65 + 0.1 * Math.sin(t * 5);
    put(`Show ${JUMP_TXT} to start!`, W / 2, 175, pulse, [235, 120, 20], 2, true);
    if (ENABLE_DUCK) put(`${DUCK_TXT} = duck under bees`, W / 2, 203, 0.5, [90, 90, 130], 1, true);
  } else if (g.mode === "dead") {
    panel(120, 70, W - 120, 225, 0.7);
    put("OOPS! GAME OVER", W / 2, 118, 1.2, [210, 60, 80], 3, true);
    put(`Score ${Math.floor(g.score)}   Stars ${g.stars}   Best ${g.best}`, W / 2, 158, 0.7, [60, 60, 110], 2, true);
    if (nowS - g.deadAt > 1.5) put(`Show ${JUMP_TXT} to play again`, W / 2, 200, 0.7, [235, 120, 20], 2, true);
    else put("Get ready...", W / 2, 200, 0.7, [130, 130, 160], 2, true);
  }
}

// ======================================================================
// 7. MAIN LOOP (same as Python tick())
// ======================================================================
function tick(nowMs) {
  const now = nowMs / 1000;
  const dt = g.lastReal === null ? 0 : Math.min(now - g.lastReal, 0.1);
  g.lastReal = now;
  g.t += dt;

  const fresh = now - g.lastFrame < 0.7; // hand disappeared / camera stalled
  const label = fresh ? g.stable : null;
  const conf = fresh ? g.conf : 0;
  const wantJump = now < g.jumpUntil;
  const wantDuck = ENABLE_DUCK && now < g.duckUntil;

  for (const c of g.clouds) {
    c[0] -= (c[3] + (g.mode === "playing" ? g.speed * 0.05 : 0)) * dt;
    if (c[0] < -90) { c[0] = W + rnd(20, 120); c[1] = rnd(30, 120); }
  }

  updateParticles(dt);
  update(wantJump, wantDuck, dt, now);
  render(label, conf);

  scoreEl.textContent =
    `Score: ${Math.floor(g.score)} · Lives: ${"♥".repeat(g.lives)}${"♡".repeat(MAX_LIVES - g.lives)} · Best: ${g.best}`;

  requestAnimationFrame(tick);
}

// ======================================================================
// 8. CAMERA
// ======================================================================
async function startCamera() {
  if (!handLandmarker || !classifier) { setStatus("Models are not ready yet."); return; }
  try {
    startButton.disabled = true;
    setStatus("Requesting webcam permission...");
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false
    });
    video.srcObject = cameraStream;
    await video.play();
    cameraReady = true;
    g.mode = "ready";
    setStatus(`Camera active. Show ${JUMP_TXT.toLowerCase()} to start.`);
    requestAnimationFrame(cameraLoop);
  } catch (error) {
    console.error(error);
    setStatus(`Camera error: ${error.message}`);
    startButton.disabled = false;
  }
}

async function cameraLoop(now) {
  if (!cameraReady) return;

  if (
    video.readyState >= 2 &&
    !inferenceBusy &&
    now - lastInferenceAt >= INFERENCE_INTERVAL_MS &&
    video.currentTime !== lastVideoTime
  ) {
    inferenceBusy = true;
    lastInferenceAt = now;
    lastVideoTime = video.currentTime;

    try {
      const ts = Math.max(Math.round(now), lastTimestamp + 1);
      lastTimestamp = ts;
      const result = handLandmarker.detectForVideo(video, ts);
      STATS.frames++;

      if (result.landmarks && result.landmarks.length) {
        const { label, conf } = await classifyHand(result.landmarks[0]);
        onGesture(label, conf);
      } else {
        onGesture(null, 0);
      }
      STATS.err = "";
    } catch (error) {
      console.error("Recognition error:", error);
      STATS.err = `${error.name}: ${error.message}`.slice(0, 45);
      setStatus(`Recognition error: ${error.message}`);
    } finally {
      inferenceBusy = false;
    }
  }

  requestAnimationFrame(cameraLoop);
}

// ======================================================================
// 9. EVENTS + INIT
// ======================================================================
startButton.addEventListener("click", startCamera);
restartButton.addEventListener("click", () => resetRun());
window.addEventListener("beforeunload", () => {
  cameraStream?.getTracks().forEach((track) => track.stop());
});

try {
  await loadModels();
} catch (error) {
  console.error(error);
  setStatus(`Model loading failed: ${error.message}. Check the model files and paths.`);
}

requestAnimationFrame(tick);