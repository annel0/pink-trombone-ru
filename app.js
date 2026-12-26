import { textToIds, textToPhonemes } from "./russian_g2p.js";
import { PinkTromboneV6JS, encodeWavBlob } from "./pink_trombone.js";

const $ = (id) => document.getElementById(id);

const MUSCLE_META = [
  { idx: 0, label: "Высота F0", color: "#f472b6" },
  { idx: 1, label: "Связки", color: "#fb7185" },
  { idx: 11, label: "Лёгкие", color: "#60c3ff" },
  { idx: 2, label: "Напряжён.", color: "#fda4af" },
  { idx: 3, label: "Придых.", color: "#7dd3fc" },
  { idx: 18, label: "Jitter", color: "#c084fc" },
  { idx: 4, label: "Язык поз.", color: "#fbbf24" },
  { idx: 5, label: "Язык выс.", color: "#f59e0b" },
  { idx: 12, label: "Кончик п.", color: "#34d399" },
  { idx: 13, label: "Кончик в.", color: "#10b981" },
  { idx: 14, label: "Челюсть", color: "#a78bfa" },
  { idx: 8, label: "Губы", color: "#fb923c" },
  { idx: 9, label: "Нос", color: "#38bdf8" },
  { idx: 17, label: "Гортань", color: "#e879f9" },
  { idx: 6, label: "Смычка п.", color: "#f87171" },
  { idx: 7, label: "Смычка о.", color: "#fca5a5" },
  { idx: 10, label: "Шипящие", color: "#22d3ee" },
  { idx: 15, label: "Част. ш.", color: "#67e8f9" },
  { idx: 16, label: "Шир. ш.", color: "#a5f3fc" },
  { idx: 19, label: "Взрыв", color: "#facc15" },
];

const PHONEME_DISPLAY = {
  a: "а", o: "о", u: "у", i: "и", e: "э", y: "ы",
  b: "б", p: "п", v: "в", f: "ф", g: "г", k: "к", d: "д", t: "т",
  zh: "ж", z: "з", s: "с", j: "й", l: "л", m: "м", n: "н", r: "р", h: "х",
  ts: "ц", sh: "ш", bj: "бь", pj: "пь", vj: "вь", fj: "фь", gj: "гь", kj: "кь",
  dj: "дь", tj: "ть", zj: "зь", sj: "сь", lj: "ль", mj: "мь", nj: "нь", rj: "рь",
  hj: "хь", chj: "ч", shchj: "щ", "<sp>": "·", "<bos>": "", "<eos>": "",
};

let meta = null;
let encSession = null;
let decSession = null;
let synthEngine = null;
let audioCtx = null;
let currentSource = null;
let currentWavBlob = null;

// Live playback state for 60 fps canvas animation
let state = {
  controls: null,
  diamSeq: null,
  burstFrame: null,
  pcm: null,
  T: 0,
  phonemes: [],
  spans: [], // [{ph, start, end}]
  playStart: 0,
  playDur: 0,
  playing: false,
  particles: [],
  shockwaves: [],
  lastBurstT: -1,
};

const muscleFills = [];
const restDiam = new Float32Array(24);

function buildMuscleMeters() {
  const grid = $("muscleGrid");
  grid.innerHTML = "";
  muscleFills.length = 0;
  for (const m of MUSCLE_META) {
    const el = document.createElement("div");
    el.className = "meter";
    el.innerHTML =
      `<div class="mlabel"><span>${m.label}</span><span class="mval">0.00</span></div>` +
      `<div class="mtrack"><div class="mfill" style="background:${m.color}"></div></div>`;
    grid.appendChild(el);
    muscleFills.push({
      idx: m.idx,
      fill: el.querySelector(".mfill"),
      val: el.querySelector(".mval"),
    });
  }
}

function setStatus(msg, cls = "") {
  const el = $("status");
  el.textContent = msg;
  el.className = "status " + cls;
}

function getAudioContext() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AC();
  }
  if (audioCtx.state === "suspended") audioCtx.resume();
  return audioCtx;
}

async function loadModels(preferWebGPU = false) {
  setStatus("Загрузка v6 Conformer (~30 MB)…", "busy");
  $("speakBtn").disabled = true;

  ort.env.wasm.wasmPaths = new URL("./lib/", window.location.href).href;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;

  const providers = [];
  if (preferWebGPU && "gpu" in navigator) providers.push("webgpu");
  providers.push("wasm");

  try {
    const metaResp = await fetch("./model/meta.json?v=6", { cache: "no-store" });
    meta = await metaResp.json();
    const ver = encodeURIComponent(meta.version || "6") + "_" + (meta.checkpoint_step || 0);
    synthEngine = new PinkTromboneV6JS(meta.tract_cfg, meta.learned_physics);

    // Precompute resting 24-segment geometry
    const restCtrl = new Float32Array(20);
    restCtrl[0] = 0.3; restCtrl[4] = 0.5; restCtrl[5] = 0.65;
    restCtrl[6] = 0.5; restCtrl[7] = 0.9; restCtrl[8] = 0.55;
    restCtrl[12] = 0.5; restCtrl[13] = 0.65; restCtrl[14] = 0.45;
    restCtrl[17] = 0.5;
    synthEngine.computeDiameters(restCtrl, 0, restDiam);

    let used = "wasm";
    for (const ep of providers) {
      try {
        const opts = { executionProviders: [ep], graphOptimizationLevel: "all" };
        const [e, d] = await Promise.all([
          ort.InferenceSession.create(`./model/encoder.onnx?v=${ver}`, opts),
          ort.InferenceSession.create(`./model/decoder.onnx?v=${ver}`, opts),
        ]);
        encSession = e;
        decSession = d;
        used = ep;
        break;
      } catch (err) {
        console.warn(`Provider ${ep} failed:`, err);
      }
    }
    $("backendBadge").textContent = used === "webgpu" ? "WebGPU" : "WASM SIMD";
    $("backendBadge").className = "badge " + (used === "webgpu" ? "gpu" : "cpu");
    const cerPct = meta.val_cer_avg >= 0 ? `CER ${(meta.val_cer_avg * 100).toFixed(1)}%` : "";
    $("modelInfo").textContent =
      `v6 Conformer · 20 мышц · 24 сегм. · 64 гарм. · ${cerPct} · 0% постобработки`;
    setStatus("Готово — 100% локальная физическая симуляция!", "ok");
    $("speakBtn").disabled = false;
  } catch (err) {
    console.error(err);
    setStatus("Ошибка загрузки: " + err.message, "err");
  }
}

function upsampleGaussian(hData, dursData, sigsData, priorLogitsData, S, D, speed, numParams) {
  const centers = new Float32Array(S);
  const sigmas = new Float32Array(S);
  const spans = [];
  let cur = 0.0;
  for (let s = 0; s < S; s++) {
    const d = Math.max(1.0, Math.min(80.0, dursData[s] / Math.max(0.35, speed)));
    centers[s] = cur + 0.5 * d;
    sigmas[s] = Math.max(0.65, d * Math.max(0.08, Math.min(0.80, sigsData[s])));
    spans.push({ start: cur, end: cur + d });
    cur += d;
  }
  const T = Math.max(8, Math.min(4000, Math.ceil(cur)));
  const hFrame = new Float32Array(T * D);
  const priorFrame = new Float32Array(T * numParams);
  const weights = new Float32Array(S);

  for (let t = 0; t < T; t++) {
    const tf = t + 0.5;
    let maxL = -1e30;
    for (let s = 0; s < S; s++) {
      const z = (tf - centers[s]) / sigmas[s];
      const lg = -0.5 * z * z;
      weights[s] = lg;
      if (lg > maxL) maxL = lg;
    }
    let sum = 0.0;
    for (let s = 0; s < S; s++) {
      const e = Math.exp(weights[s] - maxL);
      weights[s] = e;
      sum += e;
    }
    const invSum = 1.0 / sum;
    const hfOff = t * D;
    const pfOff = t * numParams;
    for (let s = 0; s < S; s++) {
      const w = weights[s] * invSum;
      if (w < 1e-5) continue;
      const hsOff = s * D;
      for (let d = 0; d < D; d++) hFrame[hfOff + d] += w * hData[hsOff + d];
      const psOff = s * numParams;
      for (let p = 0; p < numParams; p++) priorFrame[pfOff + p] += w * priorLogitsData[psOff + p];
    }
  }
  return { hFrame, priorFrame, T, spans, totalFrames: cur };
}

// Color interpolation from deep orange (low freq ш/х) -> bright cyan-white (high freq с)
function fricColor(fcNorm, alpha = 1.0) {
  const r = Math.round(251 - 150 * fcNorm);
  const g = Math.round(146 + 90 * fcNorm);
  const b = Math.round(60 + 195 * fcNorm);
  return `rgba(${r},${g},${b},${alpha})`;
}

function drawThroat(frameIdx, nowSec) {
  const canvas = $("throatCanvas");
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  if (W === 0 || H === 0) return;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  // Subtle ambient studio backdrop
  const bg = ctx.createLinearGradient(0, 0, W, H);
  bg.addColorStop(0, "#0b0e18");
  bg.addColorStop(0.55, "#111426");
  bg.addColorStop(1, "#0d111d");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  const active = frameIdx >= 0 && state.controls && frameIdx < state.T;
  const o = active ? frameIdx * 20 : -1;
  const c = active ? state.controls : null;
  const get = (i, def) => (active ? c[o + i] : def);

  const f0Norm = get(0, 0.30);
  const voicing = get(1, 0.0);
  const tenseness = get(2, 0.5);
  const breath = get(3, 0.05);
  const tIdx = get(4, 0.50);
  const cIdx = get(6, 0.50);
  const lip = get(8, 0.55);
  const velum = get(9, 0.0);
  const fric = get(10, 0.0);
  const lung = get(11, 0.0);
  const tipIdx = get(12, 0.50);
  const tipD = get(13, 0.65);
  const jaw = get(14, 0.45);
  const fricFc = get(15, 0.55);
  const larynx = get(17, 0.50);
  const jitter = get(18, 0.15);
  const burst = active && state.burstFrame ? state.burstFrame[frameIdx] : 0.0;

  const diam = active ? state.diamSeq.subarray(frameIdx * 24, frameIdx * 24 + 24) : restDiam;

  // Dynamic geometry scaled cleanly for both iPhone (narrow) & Mac (wide)
  const N = 24;
  const padL = Math.max(58, W * 0.12);
  const padR = Math.max(36, W * 0.07);
  const larynxShiftX = (larynx - 0.5) * 14; // larynx glides slightly right/left!
  const tractStart = padL + larynxShiftX;
  const tubeW = W - tractStart - padR;
  const baseMid = H * 0.62;
  const maxHalfH = Math.min(H * 0.27, 68);
  const jawDrop = (jaw - 0.45) * 18;

  // === 1. Subtle coordinate grid lines ===
  ctx.strokeStyle = "rgba(148, 163, 184, 0.06)";
  ctx.lineWidth = 1;
  for (let gx = tractStart; gx < W - padR; gx += tubeW / 6) {
    ctx.beginPath(); ctx.moveTo(gx, 22); ctx.lineTo(gx, H - 24); ctx.stroke();
  }

  // === 2. Expanding Lungs & Airway Glow ===
  const lungR = 20 + lung * 14;
  const lungX = 28;
  const lungY = baseMid + 4;
  const lg = ctx.createRadialGradient(lungX, lungY, 4, lungX, lungY, lungR * 2.2);
  lg.addColorStop(0, `rgba(96, 195, 255, ${0.18 + 0.65 * lung})`);
  lg.addColorStop(0.5, `rgba(192, 132, 252, ${0.05 + 0.22 * lung * voicing})`);
  lg.addColorStop(1, "rgba(96, 195, 255, 0)");
  ctx.fillStyle = lg;
  ctx.beginPath(); ctx.arc(lungX, lungY, lungR * 2.2, 0, Math.PI * 2); ctx.fill();

  // Trachea tube from lungs to glottis
  ctx.fillStyle = `rgba(96, 195, 255, ${0.07 + 0.28 * lung})`;
  ctx.beginPath();
  ctx.moveTo(lungX + 6, lungY - 12 - lung * 4);
  ctx.lineTo(tractStart, baseMid - 14);
  ctx.lineTo(tractStart, baseMid + 14);
  ctx.lineTo(lungX + 6, lungY + 12 + lung * 4);
  ctx.closePath();
  ctx.fill();

  // Lung ring emblem
  ctx.strokeStyle = `rgba(96, 195, 255, ${0.3 + 0.7 * lung})`;
  ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.ellipse(lungX, lungY, lungR * 0.68, lungR * 0.88, -0.1, 0, Math.PI * 2); ctx.stroke();

  // === 3. Nasal Cavity & Animated Soft Palate (Velum) ===
  const nasalX0 = tractStart + 0.40 * tubeW;
  const nasalEnd = tractStart + tubeW * 0.99;
  const nasalTop = Math.max(18, H * 0.08);
  const nasalGlow = velum * lung;
  ctx.fillStyle = `rgba(56, 189, 248, ${0.05 + 0.42 * nasalGlow})`;
  ctx.strokeStyle = nasalGlow > 0.12 ? `rgba(125, 211, 252, ${0.4 + 0.6 * nasalGlow})` : "rgba(100,116,139,0.28)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(nasalX0, baseMid - maxHalfH * 0.62);
  ctx.bezierCurveTo(nasalX0 + tubeW * 0.08, nasalTop, nasalEnd - tubeW * 0.22, nasalTop - 4, nasalEnd, nasalTop + 26);
  ctx.lineTo(nasalEnd - 4, nasalTop + 44);
  ctx.bezierCurveTo(nasalEnd - tubeW * 0.22, nasalTop + 24, nasalX0 + 26, nasalTop + 28, nasalX0 + 20, baseMid - maxHalfH * 0.46);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Velum trapdoor flap
  const velumAngle = velum * 0.65;
  ctx.strokeStyle = velum > 0.2 ? "#38bdf8" : "#64748b";
  ctx.lineWidth = 4;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(nasalX0 + 2, baseMid - maxHalfH * 0.56);
  ctx.lineTo(nasalX0 + 2 + Math.cos(0.4 + velumAngle) * 20, baseMid - maxHalfH * 0.56 + Math.sin(0.4 + velumAngle) * 20);
  ctx.stroke();

  // === 4. Compute Smooth 24-Segment Upper/Lower Walls ===
  const xs = [], upper = [], lower = [];
  for (let i = 0; i < N; i++) {
    const sp = i / (N - 1);
    const x = tractStart + sp * tubeW;
    const half = Math.max(3.5, Math.min(maxHalfH, (diam[i] / 2.75) * maxHalfH));
    const drop = sp * jawDrop * 0.55;
    xs.push(x);
    upper.push(baseMid - half + drop * 0.1);
    lower.push(baseMid + half + drop);
  }

  // Smooth quadratic-curve path fill for vocal tract interior
  const interior = ctx.createLinearGradient(tractStart, 0, tractStart + tubeW, 0);
  const vPower = voicing * lung;
  interior.addColorStop(0, `rgba(244, 114, 182, ${0.14 + 0.50 * vPower})`);
  interior.addColorStop(0.5, `rgba(192, 132, 252, ${0.09 + 0.30 * lung})`);
  interior.addColorStop(1, `rgba(52, 211, 153, ${0.07 + 0.25 * lung})`);
  ctx.fillStyle = interior;
  ctx.beginPath();
  ctx.moveTo(xs[0], upper[0]);
  for (let i = 1; i < N - 1; i++) {
    ctx.quadraticCurveTo(xs[i], upper[i], (xs[i] + xs[i + 1]) * 0.5, (upper[i] + upper[i + 1]) * 0.5);
  }
  ctx.lineTo(xs[N - 1], upper[N - 1]);
  ctx.lineTo(xs[N - 1], lower[N - 1]);
  for (let i = N - 2; i >= 1; i--) {
    ctx.quadraticCurveTo(xs[i], lower[i], (xs[i] + xs[i - 1]) * 0.5, (lower[i] + lower[i - 1]) * 0.5);
  }
  ctx.lineTo(xs[0], lower[0]);
  ctx.closePath();
  ctx.fill();

  // Tongue mass silhouette underneath lower wall
  const tGrad = ctx.createLinearGradient(0, baseMid - 10, 0, H - 18);
  tGrad.addColorStop(0, "rgba(244, 114, 182, 0.34)");
  tGrad.addColorStop(1, "rgba(131, 24, 67, 0.08)");
  ctx.fillStyle = tGrad;
  ctx.beginPath();
  ctx.moveTo(xs[3], lower[3]);
  for (let i = 4; i < N; i++) ctx.lineTo(xs[i], lower[i]);
  ctx.lineTo(xs[N - 1] - 8, H - 22);
  ctx.lineTo(xs[3], H - 22);
  ctx.closePath();
  ctx.fill();

  // Glowing upper palate / lips ridge
  ctx.save();
  ctx.shadowColor = "rgba(244, 114, 182, 0.5)";
  ctx.shadowBlur = active ? 8 + 12 * vPower : 4;
  ctx.strokeStyle = "#f472b6";
  ctx.lineWidth = 3.2;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(xs[0], upper[0]);
  for (let i = 1; i < N; i++) ctx.lineTo(xs[i], upper[i]);
  ctx.stroke();

  // Glowing lower tongue/jaw ridge
  ctx.shadowColor = "rgba(251, 146, 60, 0.45)";
  ctx.strokeStyle = "#fb923c";
  ctx.beginPath();
  ctx.moveTo(xs[0], lower[0]);
  for (let i = 1; i < N; i++) ctx.lineTo(xs[i], lower[i]);
  ctx.stroke();
  ctx.restore();

  // Highlight dots for tongue BODY, tongue TIP, and Lips!
  const tX = tractStart + (0.18 + 0.56 * tIdx) * tubeW;
  const tipX = tractStart + (0.56 + 0.39 * tipIdx) * tubeW;
  const tipY = lower[Math.min(N - 1, Math.round((0.56 + 0.39 * tipIdx) * (N - 1)))] + 2;
  const tY = lower[Math.min(N - 1, Math.round((0.18 + 0.56 * tIdx) * (N - 1)))] + 4;
  ctx.fillStyle = "#fbbf24";
  ctx.beginPath(); ctx.arc(tX, tY, 4.5, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#34d399";
  ctx.beginPath(); ctx.arc(tipX, tipY, 3.8 + (1 - tipD) * 2.2, 0, Math.PI * 2); ctx.fill();

  // Lips markers at outlet
  const lipX = xs[N - 1] + 2;
  ctx.fillStyle = "#fb7185";
  ctx.beginPath(); ctx.ellipse(lipX, upper[N - 1], 4 + (1 - lip) * 3, 6, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(lipX, lower[N - 1], 4 + (1 - lip) * 3, 6, 0, 0, Math.PI * 2); ctx.fill();

  // === 5. Vibrating Vocal Cords (oscillating at live F0!) ===
  const f0Hz = 90 + 370 * f0Norm;
  const vib = Math.sin(nowSec * (f0Hz * 0.25)) * vPower * (4 + jitter * 3);
  ctx.strokeStyle = vPower > 0.08 ? `rgba(255, 100, 160, ${0.5 + 0.5 * vPower})` : "#475569";
  ctx.lineWidth = 4.5;
  ctx.beginPath();
  ctx.moveTo(tractStart - 2, baseMid - 20);
  ctx.quadraticCurveTo(tractStart + vib, baseMid - 9, tractStart - 1, baseMid - 2 - vPower * 3);
  ctx.moveTo(tractStart - 2, baseMid + 20);
  ctx.quadraticCurveTo(tractStart - vib, baseMid + 9, tractStart - 1, baseMid + 2 + vPower * 3);
  ctx.stroke();

  // === 6. Animated Airflow, Fricative Sparks & Plosive Shockwaves! ===
  if (active && lung > 0.08 && Math.random() < 0.75) {
    const speedPx = 2.0 + 4.0 * lung;
    state.particles.push({
      x: tractStart + 4,
      y: baseMid + (Math.random() - 0.5) * 18,
      vx: speedPx,
      vy: (Math.random() - 0.5) * 0.4,
      life: 1.0,
      r: 1.4 + Math.random() * 1.6,
      col: vPower > 0.25 ? "rgba(244,114,182,0.75)" : "rgba(125,211,252,0.65)",
    });
  }
  const cX = tractStart + (0.08 + 0.90 * cIdx) * tubeW;
  if (active && fric * lung > 0.06) {
    const nSparks = Math.floor(2 + 8 * fric * lung);
    for (let k = 0; k < nSparks; k++) {
      state.particles.push({
        x: cX + (Math.random() - 0.2) * 14,
        y: baseMid + (Math.random() - 0.5) * 18,
        vx: 2.5 + Math.random() * 4.5,
        vy: (Math.random() - 0.5) * 2.8,
        life: 0.75 + Math.random() * 0.25,
        r: 1.4 + Math.random() * 2.2,
        col: fricColor(fricFc, 0.92),
      });
    }
  }
  // Fire shockwave ring on plosive release (п, т, к, б, д, г)!
  if (active && burst > 0.22 && frameIdx !== state.lastBurstT) {
    state.lastBurstT = frameIdx;
    state.shockwaves.push({ x: cX, y: baseMid, r: 4, life: 1.0, power: Math.min(1, burst) });
  }

  // Update & draw particles
  for (let i = state.particles.length - 1; i >= 0; i--) {
    const p = state.particles[i];
    p.x += p.vx; p.y += p.vy; p.life -= 0.032;
    if (p.life <= 0 || p.x > W + 8) { state.particles.splice(i, 1); continue; }
    ctx.globalAlpha = p.life;
    ctx.fillStyle = p.col;
    ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2); ctx.fill();
  }
  ctx.globalAlpha = 1;

  // Update & draw plosive shockwaves
  for (let i = state.shockwaves.length - 1; i >= 0; i--) {
    const sw = state.shockwaves[i];
    sw.r += 2.6 + sw.power * 2.0; sw.life -= 0.06;
    if (sw.life <= 0) { state.shockwaves.splice(i, 1); continue; }
    ctx.strokeStyle = `rgba(250, 204, 21, ${sw.life * 0.9})`;
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(sw.x, sw.y, sw.r, 0, Math.PI * 2); ctx.stroke();
  }

  // === 7. Sound Wave Ripples leaving lips! ===
  if (active && lung > 0.06) {
    const amp = (vPower + fric * lung * 0.7 + breath * lung * 0.4);
    for (let k = 0; k < 3; k++) {
      const rr = 10 + ((nowSec * 90 + k * 22) % 44);
      const al = (1 - rr / 54) * Math.min(0.85, amp);
      ctx.strokeStyle = fric > 0.2 ? fricColor(fricFc, al) : `rgba(52, 211, 153, ${al})`;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(lipX + 4, baseMid, rr, -0.8, 0.8); ctx.stroke();
    }
  }

  // === 8. Clean Labels & Live F0 Readout ===
  ctx.font = "600 11px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.fillStyle = "rgba(203,213,225,0.68)";
  ctx.fillText("Лёгкие", 10, H - 9);
  ctx.fillText("Нос", nasalX0 + (nasalEnd - nasalX0) * 0.45, nasalTop + 12);
  ctx.fillStyle = "rgba(251,191,36,0.85)";
  ctx.fillText("Язык", tX - 14, H - 9);
  ctx.fillStyle = "rgba(52,211,153,0.9)";
  ctx.fillText("Кончик", tipX - 18, H - 23);
  ctx.fillStyle = "rgba(251,113,133,0.85)";
  ctx.fillText("Губы", lipX - 24, H - 9);

  if (active) {
    ctx.fillStyle = "rgba(248,250,252,0.88)";
    ctx.font = "700 12px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText(`${Math.round(f0Hz)} Гц`, 10, 20);
    if (tenseness > 0.1) {
      ctx.fillStyle = "rgba(148,163,184,0.8)";
      ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
      const curPh = findActivePhoneme(frameIdx);
      if (curPh) {
        ctx.fillStyle = "#f472b6";
        ctx.font = "700 22px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillText(curPh, W - 40, 32);
      }
    }
  }
}

function findActivePhoneme(frameIdx) {
  for (let i = 0; i < state.spans.length; i++) {
    const sp = state.spans[i];
    if (frameIdx >= sp.start && frameIdx < sp.end) {
      return PHONEME_DISPLAY[state.phonemes[i]] || "";
    }
  }
  return "";
}

function drawTimeline(frameIdx) {
  const canvas = $("waveCanvas");
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  if (W === 0 || H === 0) return;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#0b0f19";
  ctx.fillRect(0, 0, W, H);

  if (!state.pcm || state.T <= 0) {
    ctx.fillStyle = "rgba(148,163,184,0.35)";
    ctx.font = "12px -apple-system, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Нажми «Произнести», чтобы увидеть волну и тайминг фонем", W / 2, H / 2 + 4);
    ctx.textAlign = "left";
    return;
  }

  const waveH = H - 22;
  const midY = waveH * 0.5;
  const pcm = state.pcm;
  const step = Math.max(1, Math.floor(pcm.length / W));

  // Waveform envelope
  for (let x = 0; x < W; x++) {
    const i0 = Math.floor((x / W) * pcm.length);
    let maxA = 0;
    for (let j = 0; j < step && i0 + j < pcm.length; j++) {
      const a = Math.abs(pcm[i0 + j]);
      if (a > maxA) maxA = a;
    }
    const barH = Math.max(1.5, maxA * (waveH * 0.88));
    const tPos = (x / W) * state.T;
    const past = frameIdx >= 0 && tPos <= frameIdx;
    ctx.fillStyle = past ? "#f472b6" : "rgba(148, 163, 184, 0.35)";
    ctx.fillRect(x, midY - barH * 0.5, 1.2, barH);
  }

  // Phoneme timeline strip
  const stripY = waveH + 2;
  for (let i = 0; i < state.spans.length; i++) {
    const ph = state.phonemes[i];
    const lbl = PHONEME_DISPLAY[ph] || "";
    if (!lbl || lbl === "·") continue;
    const x0 = (state.spans[i].start / state.T) * W;
    const x1 = (state.spans[i].end / state.T) * W;
    const isAct = frameIdx >= state.spans[i].start && frameIdx < state.spans[i].end;
    ctx.fillStyle = isAct ? "rgba(244, 114, 182, 0.35)" : "rgba(51, 65, 85, 0.45)";
    ctx.fillRect(x0 + 0.5, stripY, Math.max(1, x1 - x0 - 1), 17);
    if (x1 - x0 > 9) {
      ctx.fillStyle = isAct ? "#fff" : "#94a3b8";
      ctx.font = isAct ? "700 10.5px -apple-system, sans-serif" : "500 10px -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(lbl, (x0 + x1) * 0.5, stripY + 12);
    }
  }
  ctx.textAlign = "left";

  // Moving playhead
  if (frameIdx >= 0) {
    const px = (frameIdx / state.T) * W;
    ctx.strokeStyle = "#fde047";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, H); ctx.stroke();
  }
}

function updateMeters(frameIdx) {
  const active = frameIdx >= 0 && state.controls && frameIdx < state.T;
  const o = active ? frameIdx * 20 : 0;
  for (const m of muscleFills) {
    const v = active ? state.controls[o + m.idx] : 0;
    m.fill.style.width = `${Math.round(v * 100)}%`;
    m.val.textContent = v.toFixed(2);
  }
}

function animLoop(ts) {
  const nowSec = ts * 0.001;
  let frameIdx = -1;
  if (state.playing && audioCtx) {
    const el = audioCtx.currentTime - state.playStart;
    if (el >= state.playDur) {
      state.playing = false;
      currentSource = null;
    } else {
      frameIdx = Math.max(0, Math.min(state.T - 1, Math.floor(el * 100)));
    }
  }
  drawThroat(frameIdx, nowSec);
  drawTimeline(frameIdx);
  updateMeters(frameIdx);
  requestAnimationFrame(animLoop);
}

async function speak() {
  const text = $("textInput").value.trim();
  if (!text || !encSession || !decSession) return;

  getAudioContext();
  $("speakBtn").disabled = true;
  setStatus("Синтез через 20-мышцевый тракт…", "busy");

  try {
    const t0 = performance.now();
    const phs = textToPhonemes(text, true);
    const ids = textToIds(text, true);
    if (ids.length <= 2) {
      setStatus("Введите русский текст", "err");
      $("speakBtn").disabled = false;
      return;
    }
    $("phonemesOut").textContent = phs.slice(1, -1).join(" ");
    const tG2p = performance.now();

    const idsTensor = new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]);
    const encOut = await encSession.run({ phoneme_ids: idsTensor });

    const S = ids.length;
    const D = meta.model_cfg.d_model;
    const P = meta.num_params || 20;
    const speed = parseFloat($("speedSlider").value);
    const { hFrame, priorFrame, T, spans } = upsampleGaussian(
      encOut.h.data, encOut.durations.data, encOut.sigmas.data, encOut.prior_logits.data, S, D, speed, P
    );

    const decOut = await decSession.run({ h_frame: new ort.Tensor("float32", hFrame, [1, T, D]) });
    const tOnnx = performance.now();

    const delta = decOut.ctrl_delta.data;
    const controls = new Float32Array(T * P);
    for (let i = 0; i < T * P; i++) {
      controls[i] = 1.0 / (1.0 + Math.exp(-(delta[i] + priorFrame[i])));
    }

    const { pcm, diamSeq, burstFrame } = synthEngine.synthesize(controls, T, {
      pitchSemitones: parseFloat($("pitchSlider").value),
      tractScale: parseFloat($("tractSlider").value),
      whisper: parseFloat($("whisperSlider").value),
      jitterMult: parseFloat($("jitterSlider").value),
    });
    const tSynth = performance.now();

    if (currentSource) { try { currentSource.stop(); } catch (_) {} }
    const buf = audioCtx.createBuffer(1, pcm.length, synthEngine.sr);
    buf.getChannelData(0).set(pcm);
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(audioCtx.destination);
    currentSource = src;

    state.controls = controls;
    state.diamSeq = diamSeq;
    state.burstFrame = burstFrame;
    state.pcm = pcm;
    state.T = T;
    state.phonemes = phs;
    state.spans = spans;
    state.playDur = pcm.length / synthEngine.sr;
    state.playStart = audioCtx.currentTime;
    state.playing = true;
    state.lastBurstT = -1;
    src.start();

    currentWavBlob = encodeWavBlob(pcm, synthEngine.sr);
    const dl = $("downloadBtn");
    dl.href = URL.createObjectURL(currentWavBlob);
    dl.download = "pink_trombone_ru_v6.wav";
    dl.classList.remove("hidden");

    const rtf = (state.playDur * 1000) / Math.max(1, tSynth - t0);
    $("metrics").textContent =
      `G2P ${(tG2p - t0).toFixed(1)} мс · Conformer ${(tOnnx - tG2p).toFixed(0)} мс · ` +
      `Тракт ${(tSynth - tOnnx).toFixed(0)} мс · ${state.playDur.toFixed(2)} с (${rtf.toFixed(1)}× real-time)`;
    setStatus("Готово — 100% физическая симуляция!", "ok");
  } catch (err) {
    console.error(err);
    setStatus("Ошибка: " + err.message, "err");
  } finally {
    $("speakBtn").disabled = false;
  }
}

function wireUI() {
  buildMuscleMeters();
  const bind = (id, vid, fmt) => {
    const s = $(id), v = $(vid);
    const upd = () => (v.textContent = fmt(parseFloat(s.value)));
    s.addEventListener("input", upd); upd();
  };
  bind("speedSlider", "speedVal", (x) => x.toFixed(2) + "×");
  bind("pitchSlider", "pitchVal", (x) => (x > 0 ? "+" : "") + x.toFixed(0) + " пт");
  bind("tractSlider", "tractVal", (x) => (14.7 * x).toFixed(1) + " см");
  bind("whisperSlider", "whisperVal", (x) => Math.round(x * 100) + "%");
  bind("jitterSlider", "jitterVal", (x) => x.toFixed(1) + "×");

  document.querySelectorAll(".chip").forEach((b) =>
    b.addEventListener("click", () => { $("textInput").value = b.dataset.text; speak(); })
  );
  $("speakBtn").addEventListener("click", speak);
  $("textInput").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") speak();
  });
  $("gpuToggle").addEventListener("change", (e) => loadModels(e.target.checked));
  requestAnimationFrame(animLoop);
}

wireUI();
loadModels(false);
