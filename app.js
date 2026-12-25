import { textToIds, textToPhonemes } from "./russian_g2p.js";
import { PinkTromboneJS, encodeWavBlob } from "./pink_trombone.js";

const $ = (id) => document.getElementById(id);

let meta = null;
let encSession = null;
let decSession = null;
let synthEngine = null;
let activeBackend = "wasm";
let audioCtx = null;
let currentSource = null;
let currentWavBlob = null;
let lastControls = null;
let lastT = 0;
let playStartCtxTime = 0;
let playDurSec = 0;
let animId = null;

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
  setStatus("Загрузка модели (~9 MB)…", "busy");
  $("speakBtn").disabled = true;

  // Configure ORT-Web safely for plain HTTP on iPhone 15 Safari & desktop
  ort.env.wasm.wasmPaths = new URL("./lib/", window.location.href).href;
  ort.env.wasm.numThreads = 1; // avoids SharedArrayBuffer COOP/COEP requirement over HTTP LAN
  ort.env.wasm.simd = true;

  const providers = [];
  if (preferWebGPU && "gpu" in navigator) {
    providers.push("webgpu");
  }
  providers.push("wasm");

  try {
    const metaResp = await fetch("./model/meta.json");
    meta = await metaResp.json();
    synthEngine = new PinkTromboneJS(meta.tract_cfg);

    let used = "wasm";
    for (const ep of providers) {
      try {
        const opts = { executionProviders: [ep], graphOptimizationLevel: "all" };
        const [e, d] = await Promise.all([
          ort.InferenceSession.create("./model/encoder.onnx", opts),
          ort.InferenceSession.create("./model/decoder.onnx", opts),
        ]);
        encSession = e;
        decSession = d;
        used = ep;
        break;
      } catch (err) {
        console.warn(`Provider ${ep} failed, trying fallback:`, err);
      }
    }
    activeBackend = used;
    $("backendBadge").textContent = used === "webgpu" ? "WebGPU (GPU)" : "WASM SIMD (CPU)";
    $("backendBadge").className = "badge " + (used === "webgpu" ? "gpu" : "cpu");
    $("modelInfo").textContent =
      `v4 · step ${meta.checkpoint_step} · CER ${(meta.val_cer * 100).toFixed(1)}% · ${meta.tract_cfg.n_segments} сегм.`;
    setStatus("Готово — работает локально в браузере!", "ok");
    $("speakBtn").disabled = false;
  } catch (err) {
    console.error(err);
    setStatus("Ошибка загрузки: " + err.message, "err");
  }
}

// Pure-JS GaussianSoftUpsampler with per-phoneme learnable sigma_i!
function upsampleGaussian(hData, dursData, sigsData, priorLogitsData, S, D, speed) {
  const scaledDurs = new Float32Array(S);
  const centers = new Float32Array(S);
  const sigmas = new Float32Array(S);
  let cur = 0.0;
  for (let s = 0; s < S; s++) {
    const d = Math.max(1.0, Math.min(80.0, dursData[s] / Math.max(0.35, speed)));
    scaledDurs[s] = d;
    centers[s] = cur + 0.5 * d;
    sigmas[s] = Math.max(0.65, d * Math.max(0.08, Math.min(0.80, sigsData[s])));
    cur += d;
  }
  const T = Math.max(8, Math.min(4000, Math.ceil(cur)));
  const hFrame = new Float32Array(T * D);
  const priorFrame = new Float32Array(T * 12);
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
    const pfOff = t * 12;
    for (let s = 0; s < S; s++) {
      const w = weights[s] * invSum;
      if (w < 1e-5) continue;
      const hsOff = s * D;
      for (let d = 0; d < D; d++) hFrame[hfOff + d] += w * hData[hsOff + d];
      const psOff = s * 12;
      for (let p = 0; p < 12; p++) priorFrame[pfOff + p] += w * priorLogitsData[psOff + p];
    }
  }
  return { hFrame, priorFrame, T };
}

function drawThroat(frameCtrl, pulsePhase = 0) {
  const canvas = $("throatCanvas");
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  if (canvas.width !== W * dpr || canvas.height !== H * dpr) {
    canvas.width = W * dpr;
    canvas.height = H * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  // Controls or resting pose
  const c = frameCtrl || [0.3, 0.0, 0.5, 0.05, 0.5, 0.65, 0.5, 0.9, 0.55, 0.0, 0.0, 0.0];
  const voicing = c[1];
  const tIdx = c[4];
  const tDiam = c[5];
  const cIdx = c[6];
  const cDiam = c[7];
  const lip = c[8];
  const velum = c[9];
  const fric = c[10];
  const lung = c[11];

  // Background subtle grid
  ctx.fillStyle = "#0e121b";
  ctx.fillRect(0, 0, W, H);

  const N = 20;
  const padL = 56;
  const padR = 30;
  const tubeW = W - padL - padR;
  const baseMid = H * 0.58;
  const maxHalfH = H * 0.25;

  // Lungs glow (left)
  const lungGlow = Math.max(0, Math.min(1, lung));
  const lg = ctx.createRadialGradient(24, baseMid, 4, 24, baseMid, 38 + 20 * lungGlow);
  lg.addColorStop(0, `rgba(96, 195, 255, ${0.2 + 0.75 * lungGlow})`);
  lg.addColorStop(1, "rgba(96, 195, 255, 0)");
  ctx.fillStyle = lg;
  ctx.beginPath();
  ctx.arc(24, baseMid, 52, 0, Math.PI * 2);
  ctx.fill();

  // Vocal cords indicator at glottis
  const buzz = Math.sin(pulsePhase * 0.9) * voicing * lungGlow * 5;
  ctx.strokeStyle = voicing > 0.1 ? `rgba(255, 118, 158, ${0.35 + 0.65 * voicing * lungGlow})` : "#384152";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(padL - 4, baseMid - 24);
  ctx.lineTo(padL - 4 + buzz, baseMid - 6);
  ctx.moveTo(padL - 4, baseMid + 24);
  ctx.lineTo(padL - 4 - buzz, baseMid + 6);
  ctx.stroke();

  // Compute segment diameters (matching PinkTromboneJS)
  const upperY = [];
  const lowerY = [];
  const xs = [];
  const tPos = 0.22 + 0.56 * tIdx;
  const cPos = 0.08 + 0.90 * cIdx;
  const tD = 0.25 + 2.35 * tDiam;
  const cD = 0.08 + 2.50 * cDiam;
  const lipD = 0.18 + 2.20 * lip;

  for (let i = 0; i < N; i++) {
    const sp = i / (N - 1);
    const x = padL + sp * tubeW;
    let d = 1.1 + 0.8 / (1 + Math.exp(-(sp - 0.18) * 14)) - 0.25 * Math.exp(-Math.pow((sp - 0.88) / 0.1, 2));
    const tw = Math.exp(-Math.pow((sp - tPos) / 0.17, 2));
    d = d * (1 - tw) + tD * tw;
    const cw = Math.exp(-Math.pow((sp - cPos) / 0.075, 2));
    const pull = (1 / (1 + Math.exp(-(d - cD) * 3))) * cw;
    d = d * (1 - pull) + cD * pull;
    const lw = Math.exp(-Math.pow((sp - 1.0) / 0.085, 2));
    d = d * (1 - lw) + lipD * lw;
    const half = Math.max(4, Math.min(maxHalfH, (d / 2.6) * maxHalfH));
    xs.push(x);
    upperY.push(baseMid - half);
    lowerY.push(baseMid + half);
  }

  // Nasal cavity branch (top)
  const nasalStartX = padL + 0.42 * tubeW;
  ctx.fillStyle = `rgba(116, 200, 255, ${0.08 + 0.38 * velum * lungGlow})`;
  ctx.strokeStyle = velum > 0.18 ? "#74c8ff" : "#2f384a";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(nasalStartX, baseMid - maxHalfH * 0.72);
  ctx.quadraticCurveTo(padL + 0.72 * tubeW, 12, padL + tubeW, 24);
  ctx.lineTo(padL + tubeW, 38);
  ctx.quadraticCurveTo(padL + 0.72 * tubeW, 32, nasalStartX + 18, baseMid - maxHalfH * 0.55);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Oral vocal tract fill
  const fillGrad = ctx.createLinearGradient(padL, 0, padL + tubeW, 0);
  fillGrad.addColorStop(0, `rgba(255, 118, 158, ${0.15 + 0.38 * lungGlow})`);
  fillGrad.addColorStop(1, `rgba(110, 231, 183, ${0.10 + 0.25 * lungGlow})`);
  ctx.fillStyle = fillGrad;
  ctx.beginPath();
  ctx.moveTo(xs[0], upperY[0]);
  for (let i = 1; i < N; i++) ctx.lineTo(xs[i], upperY[i]);
  for (let i = N - 1; i >= 0; i--) ctx.lineTo(xs[i], lowerY[i]);
  ctx.closePath();
  ctx.fill();

  // Tract walls
  ctx.strokeStyle = "#f472b6";
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(xs[0], upperY[0]);
  for (let i = 1; i < N; i++) ctx.lineTo(xs[i], upperY[i]);
  ctx.stroke();

  ctx.strokeStyle = "#fda4af";
  ctx.beginPath();
  ctx.moveTo(xs[0], lowerY[0]);
  for (let i = 1; i < N; i++) ctx.lineTo(xs[i], lowerY[i]);
  ctx.stroke();

  // Fricative turbulence sparks at constriction
  if (fric * lungGlow > 0.08) {
    const fx = padL + cPos * tubeW;
    const count = Math.floor(4 + 14 * fric * lungGlow);
    ctx.fillStyle = `rgba(125, 211, 252, ${0.4 + 0.55 * fric})`;
    for (let k = 0; k < count; k++) {
      const px = fx + Math.random() * 26;
      const py = baseMid + (Math.random() - 0.5) * 18;
      ctx.beginPath();
      ctx.arc(px, py, 1.5 + Math.random() * 2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Labels
  ctx.fillStyle = "#8a94a6";
  ctx.font = "11px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.fillText("Лёгкие", 8, baseMid + maxHalfH + 18);
  ctx.fillText("Нос", padL + 0.72 * tubeW - 10, 14);
  ctx.fillText("Язык", padL + tPos * tubeW - 14, baseMid + maxHalfH + 18);
  ctx.fillText("Губы", padL + tubeW - 22, baseMid + maxHalfH + 18);
}

function startAnimLoop() {
  if (animId) cancelAnimationFrame(animId);
  const tick = () => {
    if (!audioCtx || !lastControls || !currentSource) {
      drawThroat(null, 0);
      return;
    }
    const elapsed = audioCtx.currentTime - playStartCtxTime;
    if (elapsed >= playDurSec) {
      drawThroat(null, 0);
      currentSource = null;
      return;
    }
    const frame = Math.max(0, Math.min(lastT - 1, Math.floor(elapsed * 100)));
    const slice = lastControls.subarray(frame * 12, frame * 12 + 12);
    drawThroat(slice, elapsed * 60);
    animId = requestAnimationFrame(tick);
  };
  animId = requestAnimationFrame(tick);
}

async function speak() {
  const text = $("textInput").value.trim();
  if (!text || !encSession || !decSession) return;

  getAudioContext(); // unlock iOS Safari audio immediately in click handler
  $("speakBtn").disabled = true;
  setStatus("Генерация…", "busy");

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

    // 1) Run Encoder ONNX
    const idsBig = BigInt64Array.from(ids.map((x) => BigInt(x)));
    const idsTensor = new ort.Tensor("int64", idsBig, [1, ids.length]);
    const encOut = await encSession.run({ phoneme_ids: idsTensor });

    const S = ids.length;
    const D = meta.model_cfg.d_model;
    const speed = parseFloat($("speedSlider").value);
    const { hFrame, priorFrame, T } = upsampleGaussian(
      encOut.h.data,
      encOut.durations.data,
      encOut.sigmas.data,
      encOut.prior_logits.data,
      S,
      D,
      speed
    );

    // 2) Run Coarticulation Decoder ONNX
    const hfTensor = new ort.Tensor("float32", hFrame, [1, T, D]);
    const decOut = await decSession.run({ h_frame: hfTensor });
    const tOnnx = performance.now();

    // 3) Sigmoid(delta + prior_logits) -> 12 muscles in [0, 1]
    const delta = decOut.ctrl_delta.data;
    const controls = new Float32Array(T * 12);
    for (let i = 0; i < T * 12; i++) {
      controls[i] = 1.0 / (1.0 + Math.exp(-(delta[i] + priorFrame[i])));
    }

    // 4) Synthesize 24 kHz audio via pure-JS Pink Trombone Kelly-Lochbaum tube
    const mods = {
      pitchSemitones: parseFloat($("pitchSlider").value),
      tractScale: parseFloat($("tractSlider").value),
      whisper: parseFloat($("whisperSlider").value),
    };
    const pcm = synthEngine.synthesize(controls, T, mods);
    const tSynth = performance.now();

    // Play via Web Audio API
    if (currentSource) {
      try { currentSource.stop(); } catch (_) {}
    }
    const buf = audioCtx.createBuffer(1, pcm.length, synthEngine.sr);
    buf.getChannelData(0).set(pcm);
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(audioCtx.destination);
    currentSource = src;
    lastControls = controls;
    lastT = T;
    playDurSec = pcm.length / synthEngine.sr;
    playStartCtxTime = audioCtx.currentTime;
    src.start();
    startAnimLoop();

    // Prepare downloadable WAV
    currentWavBlob = encodeWavBlob(pcm, synthEngine.sr);
    const dlBtn = $("downloadBtn");
    dlBtn.href = URL.createObjectURL(currentWavBlob);
    dlBtn.download = "pink_trombone_ru.wav";
    dlBtn.classList.remove("hidden");

    const rtf = (playDurSec * 1000) / Math.max(1, tSynth - t0);
    $("metrics").textContent =
      `G2P ${(tG2p - t0).toFixed(1)} мс · ONNX ${(tOnnx - tG2p).toFixed(0)} мс · ` +
      `Тракт ${(tSynth - tOnnx).toFixed(0)} мс · ${playDurSec.toFixed(2)} с аудио (${rtf.toFixed(1)}× real-time)`;
    setStatus("Готово!", "ok");
  } catch (err) {
    console.error(err);
    setStatus("Ошибка: " + err.message, "err");
  } finally {
    $("speakBtn").disabled = false;
  }
}

function wireUI() {
  const bindSlider = (id, valId, fmt) => {
    const s = $(id);
    const v = $(valId);
    const upd = () => (v.textContent = fmt(parseFloat(s.value)));
    s.addEventListener("input", upd);
    upd();
  };
  bindSlider("speedSlider", "speedVal", (x) => x.toFixed(2) + "×");
  bindSlider("pitchSlider", "pitchVal", (x) => (x > 0 ? "+" : "") + x.toFixed(0) + " пт");
  bindSlider("tractSlider", "tractVal", (x) => (14.6 * x).toFixed(1) + " см");
  bindSlider("whisperSlider", "whisperVal", (x) => Math.round(x * 100) + "%");

  document.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("textInput").value = btn.dataset.text;
      speak();
    });
  });

  $("speakBtn").addEventListener("click", speak);
  $("textInput").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") speak();
  });

  $("gpuToggle").addEventListener("change", (e) => {
    loadModels(e.target.checked);
  });

  drawThroat(null, 0);
  window.addEventListener("resize", () => drawThroat(null, 0));
}

wireUI();
loadModels(false);
