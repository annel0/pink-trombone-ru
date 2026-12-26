// Pure-JS Differentiable Pink Trombone v6 (20 anatomical levers, 24 segments, 64 harmonics).
// 100% pure physical acoustic simulation — ZERO neural post-filter!
// Mirrors src/pink_trombone_v6.py including:
//   - learned harmonic_phase_offset[64], r_glottis, r_lips from meta.json
//   - tongue body + independent tongue tip + jaw + lips + velum + constriction
//   - tunable fricative bandpass coloring (fric_center_norm, fric_bw_norm)
//   - dynamic per-frame larynx_height tract scaling
//   - glottal_jitter (micro period jitter & amplitude shimmer)
//   - glottal-phase-modulated aspiration breathiness
//   - physical plosive_burst release transient detector (п, т, к, б, д, г)!

function fftRadix2(re, im, inverse = false) {
  const N = re.length;
  for (let i = 1, j = 0; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= N; len <<= 1) {
    const half = len >> 1;
    const ang = (sign * 2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < N; i += len) {
      let wRe = 1.0, wIm = 0.0;
      for (let j = 0; j < half; j++) {
        const uIdx = i + j;
        const vIdx = uIdx + half;
        const uRe = re[uIdx], uIm = im[uIdx];
        const vRe = re[vIdx] * wRe - im[vIdx] * wIm;
        const vIm = re[vIdx] * wIm + im[vIdx] * wRe;
        re[uIdx] = uRe + vRe; im[uIdx] = uIm + vIm;
        re[vIdx] = uRe - vRe; im[vIdx] = uIm - vIm;
        const nextRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextRe;
      }
    }
  }
  if (inverse) {
    const invN = 1.0 / N;
    for (let i = 0; i < N; i++) { re[i] *= invN; im[i] *= invN; }
  }
}

const sigmoid = (x) => 1.0 / (1.0 + Math.exp(-x));
const softplus = (x, beta = 4.0) => (beta * x > 20 ? x : Math.log(1.0 + Math.exp(beta * x)) / beta);
const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);

function makeRng(seed = 1337) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    const u1 = Math.max(1e-7, s / 4294967296);
    s = (s * 1664525 + 1013904223) >>> 0;
    const u2 = s / 4294967296;
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  };
}

export class PinkTromboneV6JS {
  constructor(cfg, learnedPhysics = null) {
    this.sr = cfg.sample_rate || 24000;
    this.hop = cfg.hop_length || 240;
    this.winLen = cfg.win_length || 480;
    this.nFft = cfg.n_fft || 1024;
    this.nSeg = cfg.n_segments || 24;
    this.baseTractScale = cfg.base_tract_scale ?? 0.84;
    this.nNasal = cfg.n_nasal_segments || 14;
    this.nHarm = cfg.n_harmonics || 64;
    this.f0Min = cfg.f0_min || 90.0;
    this.f0Max = cfg.f0_max || 460.0;
    this.wallLoss = cfg.wall_loss ?? 0.992;

    this.rGlottis = learnedPhysics?.r_glottis ?? cfg.r_glottis ?? 0.85;
    this.rLips = learnedPhysics?.r_lips ?? cfg.r_lips ?? -0.90;
    this.phaseOffset = new Float32Array(this.nHarm);
    if (learnedPhysics?.harmonic_phase_offset?.length === this.nHarm) {
      for (let k = 0; k < this.nHarm; k++) this.phaseOffset[k] = learnedPhysics.harmonic_phase_offset[k];
    } else {
      this.phaseOffset.fill(-0.35 * Math.PI);
    }

    this.nBins = (this.nFft >> 1) + 1;
    this.segPos = new Float32Array(this.nSeg);
    this.restDiam = new Float32Array(this.nSeg);
    for (let i = 0; i < this.nSeg; i++) {
      const p = i / (this.nSeg - 1);
      this.segPos[i] = p;
      this.restDiam[i] = 1.1 + 0.82 * sigmoid((p - 0.18) * 14.0) - 0.25 * Math.exp(-Math.pow((p - 0.88) / 0.10, 2));
    }

    this.omega = new Float32Array(this.nBins);
    this.freqsHz = new Float32Array(this.nBins);
    this.lipRadRe = new Float32Array(this.nBins);
    this.lipRadIm = new Float32Array(this.nBins);
    for (let b = 0; b < this.nBins; b++) {
      const w = (b / (this.nBins - 1)) * Math.PI;
      this.omega[b] = w;
      this.freqsHz[b] = (w * this.sr) / (2 * Math.PI);
      this.lipRadRe[b] = 1.0 - 0.94 * Math.cos(w);
      this.lipRadIm[b] = 0.94 * Math.sin(w);
    }

    this.window = new Float32Array(this.winLen);
    for (let i = 0; i < this.winLen; i++) {
      this.window[i] = 0.5 * (1.0 - Math.cos((2 * Math.PI * i) / this.winLen));
    }

    this.nasalRe = new Float32Array(this.nBins);
    this.nasalIm = new Float32Array(this.nBins);
    this._computeNasalTF();
  }

  _computeNasalTF() {
    const M = this.nNasal;
    const area = new Float32Array(M);
    for (let i = 0; i < M; i++) {
      const p = i / (M - 1);
      const d = Math.max(0.3, 1.35 + 0.35 * Math.sin(Math.PI * p) - 0.45 * p * p * p);
      area[i] = d * d;
    }
    const r = new Float32Array(M - 1);
    for (let i = 0; i < M - 1; i++) {
      const raw = (area[i] - area[i + 1]) / (area[i] + area[i + 1] + 1e-6);
      r[i] = 0.96 * Math.tanh(raw / 0.96);
    }
    let powSum = 0.0;
    for (let b = 0; b < this.nBins; b++) {
      const w = this.omega[b] * this.baseTractScale;
      const eRe = this.wallLoss * 0.985 * Math.cos(w);
      const eIm = -this.wallLoss * 0.985 * Math.sin(w);
      let fRe = 1.0, fIm = 0.0, bRe = -0.82, bIm = 0.0;
      for (let i = M - 2; i >= 0; i--) {
        const ri = r[i];
        const nfRe = fRe + ri * bRe, nfIm = fIm + ri * bIm;
        const tbRe = ri * fRe + bRe, tbIm = ri * fIm + bIm;
        fRe = nfRe; fIm = nfIm;
        bRe = tbRe * eRe - tbIm * eIm;
        bIm = tbRe * eIm + tbIm * eRe;
      }
      const fbRe = bRe * eRe - bIm * eIm, fbIm = bRe * eIm + bIm * eRe;
      const dRe = fRe - this.rGlottis * fbRe + 1e-4, dIm = fIm - this.rGlottis * fbIm;
      const dm2 = dRe * dRe + dIm * dIm;
      const sc = (1.0 + this.rGlottis) * (1.0 - 0.82);
      const nRe = sc * this.lipRadRe[b], nIm = sc * this.lipRadIm[b];
      const shelf = sigmoid((1800.0 - this.freqsHz[b]) / 500.0) * 0.85 + 0.15;
      const hRe = ((nRe * dRe + nIm * dIm) / dm2) * shelf;
      const hIm = ((nIm * dRe - nRe * dIm) / dm2) * shelf;
      this.nasalRe[b] = hRe; this.nasalIm[b] = hIm;
      powSum += hRe * hRe + hIm * hIm;
    }
    const norm = Math.max(1e-4, Math.sqrt(powSum / this.nBins));
    for (let b = 0; b < this.nBins; b++) { this.nasalRe[b] /= norm; this.nasalIm[b] /= norm; }
  }

  // Compute 24-segment tract diameter profile for a single 20-param frame (shared by DSP & canvas!)
  computeDiameters(controls, offset, outDiam) {
    const tIdx = 0.18 + 0.56 * controls[offset + 4];
    const tDiam = 0.25 + 2.35 * controls[offset + 5];
    const cIdx = 0.08 + 0.90 * controls[offset + 6];
    const cDiam = 0.06 + 2.50 * controls[offset + 7];
    const lipD = 0.16 + 2.25 * controls[offset + 8];
    const tipIdx = 0.56 + 0.39 * controls[offset + 12];
    const tipD = 0.06 + 2.40 * controls[offset + 13];
    const jaw = 0.65 + 0.70 * controls[offset + 14];

    for (let i = 0; i < this.nSeg; i++) {
      const sp = this.segPos[i];
      let d = this.restDiam[i];
      const oralW = sigmoid((sp - 0.32) * 10.0);
      d = d * (1.0 + (jaw - 1.0) * oralW);

      const tw = Math.exp(-Math.pow((sp - tIdx) / 0.17, 2));
      d = d * (1.0 - tw) + tDiam * tw;

      const tipW = Math.exp(-Math.pow((sp - tipIdx) / 0.085, 2));
      d = d * (1.0 - 0.85 * tipW) + tipD * (0.85 * tipW);

      const cw = Math.exp(-Math.pow((sp - cIdx) / 0.068, 2));
      const pull = sigmoid((d - cDiam) * 3.2) * cw;
      d = d * (1.0 - pull) + cDiam * pull;

      const lw = Math.exp(-Math.pow((sp - 1.0) / 0.08, 2));
      d = d * (1.0 - lw) + lipD * lw;

      outDiam[i] = softplus(d, 4.0) + 0.05;
    }
    return { tIdx, cIdx, tipIdx, lipD, jaw };
  }

  synthesize(controls, T, mods = {}) {
    const P = 20;
    const pitchMult = Math.pow(2, (mods.pitchSemitones || 0) / 12.0);
    const userTractScale = mods.tractScale || 1.0;
    const whisper = mods.whisper || 0.0;
    const jitterMult = mods.jitterMult ?? 1.0;

    const L = T * this.hop;
    const rngJ = makeRng(101);
    const rngS = makeRng(202);
    const rngAsp = makeRng(303);
    const rngFric = makeRng(404);
    const rngBurst = makeRng(505);

    // Precompute frame-level jitter, shimmer, and physical plosive release burst!
    const f0JitFrame = new Float32Array(T);
    const ampShimFrame = new Float32Array(T);
    const burstFrame = new Float32Array(T);
    let prevCDiam = 0.9;
    for (let t = 0; t < T; t++) {
      const o = t * P;
      const f0Hz = (this.f0Min + (this.f0Max - this.f0Min) * controls[o + 0]) * pitchMult;
      const jit = clamp(controls[o + 18] * jitterMult, 0.0, 1.0);
      f0JitFrame[t] = f0Hz * (1.0 + 0.015 * jit * clamp(rngJ(), -2.5, 2.5));
      ampShimFrame[t] = clamp(1.0 + 0.06 * jit * clamp(rngS(), -2.5, 2.5), 0.7, 1.3);

      const cDiam = controls[o + 7];
      const plosive = controls[o + 19];
      const dOpen = Math.max(0.0, cDiam - prevCDiam);
      const closedPrev = sigmoid((0.38 - prevCDiam) * 9.0);
      burstFrame[t] = (clamp(dOpen * 4.5, 0.0, 1.0) * closedPrev * 0.85 + 0.25 * plosive) * plosive;
      prevCDiam = cDiam;
    }

    // Build excitation waveforms
    const voiceSrc = new Float32Array(L);
    const fricSrc = new Float32Array(L);
    const kArr = new Float32Array(this.nHarm);
    for (let k = 0; k < this.nHarm; k++) kArr[k] = k + 1;
    const ampK = new Float32Array(this.nHarm);

    let phase = 0.0;
    const TWO_PI = 2.0 * Math.PI;
    const invSr = TWO_PI / this.sr;
    const nyqSoft = 0.46 * this.sr;

    for (let s = 0; s < L; s++) {
      const posF = (s + 0.5) / this.hop - 0.5;
      const t0 = clamp(Math.floor(posF), 0, T - 1);
      const t1 = Math.min(T - 1, t0 + 1);
      const frac = clamp(posF - t0, 0, 1);
      const o0 = t0 * P, o1 = t1 * P;
      const lerpC = (i) => controls[o0 + i] * (1 - frac) + controls[o1 + i] * frac;

      const f0Hz = f0JitFrame[t0] * (1 - frac) + f0JitFrame[t1] * frac;
      const shim = ampShimFrame[t0] * (1 - frac) + ampShimFrame[t1] * frac;
      const voicing = lerpC(1) * shim * (1.0 - whisper);
      const tenseness = lerpC(2);
      const breath = Math.min(1.0, lerpC(3) + whisper * 0.65 * lerpC(1));
      const fricLvl = lerpC(10);
      const lungP = lerpC(11);
      const burst = burstFrame[t0] * (1 - frac) + burstFrame[t1] * frac;

      phase += invSr * f0Hz;
      if (phase > 1e6) phase -= Math.floor(phase / TWO_PI) * TWO_PI;

      let glottal = 0.0;
      if (voicing > 0.005 && lungP > 0.005) {
        const tilt = 0.95 + 1.65 * (1.0 - tenseness);
        let energy = 1e-6;
        let activeK = 0;
        for (let k = 0; k < this.nHarm; k++) {
          const kv = kArr[k];
          if (f0Hz * kv > this.sr * 0.52) break;
          const a = Math.pow(kv, -tilt) * sigmoid((nyqSoft - f0Hz * kv) / 250.0);
          ampK[k] = a;
          energy += a * a;
          activeK = k + 1;
        }
        const invN = 1.0 / Math.sqrt(energy);
        for (let k = 0; k < activeK; k++) {
          glottal += ampK[k] * Math.sin(phase * kArr[k] + this.phaseOffset[k]);
        }
        glottal *= invN * voicing;
      }

      const glottalOpen = 0.35 + 0.65 * sigmoid(Math.sin(phase) * 2.5);
      voiceSrc[s] = (glottal + rngAsp() * (0.30 * breath * glottalOpen)) * lungP;
      fricSrc[s] = (0.85 * fricLvl * rngFric() + 1.35 * burst * rngBurst()) * lungP;
    }

    // Overlap-add Kelly-Lochbaum filtering with dynamic larynx & fricative bandpass
    const out = new Float32Array(L);
    const winNorm = new Float32Array(L);
    const vRe = new Float32Array(this.nFft), vIm = new Float32Array(this.nFft);
    const fRe = new Float32Array(this.nFft), fIm = new Float32Array(this.nFft);
    const hVRe = new Float32Array(this.nBins), hVIm = new Float32Array(this.nBins);
    const hFRe = new Float32Array(this.nBins), hFIm = new Float32Array(this.nBins);
    const diam = new Float32Array(this.nSeg);
    const areas = new Float32Array(this.nSeg);
    const rCoef = new Float32Array(this.nSeg - 1);
    const wFric = new Float32Array(this.nSeg - 1);
    const eRe = new Float32Array(this.nBins), eIm = new Float32Array(this.nBins);

    // Save compact per-frame visualization snapshots (24 diameters + burst env)
    const diamSeq = new Float32Array(T * this.nSeg);

    const halfWin = this.winLen >> 1;
    const padOff = (this.nFft - this.winLen) >> 1;
    const gScale = (1.0 + this.rGlottis) * (1.0 + this.rLips);

    for (let frame = 0; frame < T; frame++) {
      const o = frame * P;
      const { cIdx } = this.computeDiameters(controls, o, diam);
      diamSeq.set(diam, frame * this.nSeg);

      for (let i = 0; i < this.nSeg; i++) areas[i] = diam[i] * diam[i];
      let wSum = 1e-6;
      for (let i = 0; i < this.nSeg - 1; i++) {
        const raw = (areas[i] - areas[i + 1]) / (areas[i] + areas[i + 1] + 1e-6);
        rCoef[i] = 0.96 * Math.tanh(raw / 0.96);
        const w = Math.exp(-Math.pow((this.segPos[i] - cIdx) / 0.11, 2));
        wFric[i] = w;
        wSum += w;
      }
      for (let i = 0; i < this.nSeg - 1; i++) wFric[i] /= wSum;

      const velum = controls[o + 9];
      const fricFc = 1200.0 + 7800.0 * controls[o + 15];
      const fricBw = Math.max(250.0, 450.0 + 3600.0 * controls[o + 16]);
      const larynxScale = this.baseTractScale * userTractScale * (1.13 - 0.24 * controls[o + 17]);

      for (let b = 0; b < this.nBins; b++) {
        const w = this.omega[b] * larynxScale;
        eRe[b] = this.wallLoss * Math.cos(w);
        eIm[b] = -this.wallLoss * Math.sin(w);
      }

      let oralPow = 1e-6, fricPow = 1e-6;
      for (let b = 0; b < this.nBins; b++) {
        const ebRe = eRe[b], ebIm = eIm[b];
        let fcRe = 1.0, fcIm = 0.0;
        let bcRe = this.rLips, bcIm = 0.0;
        let hfRe = 0.0, hfIm = 0.0;
        for (let i = this.nSeg - 2; i >= 0; i--) {
          const ri = rCoef[i];
          const nfRe = fcRe + ri * bcRe, nfIm = fcIm + ri * bcIm;
          const tbRe = ri * fcRe + bcRe, tbIm = ri * fcIm + bcIm;
          fcRe = nfRe; fcIm = nfIm;
          bcRe = tbRe * ebRe - tbIm * ebIm;
          bcIm = tbRe * ebIm + tbIm * ebRe;
          const wi = wFric[i];
          if (wi > 1e-4) {
            const dr = fcRe + 0.18, dm2 = dr * dr + fcIm * fcIm;
            hfRe += wi * (dr / dm2);
            hfIm += wi * (-fcIm / dm2);
          }
        }
        const fbRe = bcRe * ebRe - bcIm * ebIm, fbIm = bcRe * ebIm + bcIm * ebRe;
        const dRe = fcRe - this.rGlottis * fbRe + 1e-4, dIm = fcIm - this.rGlottis * fbIm;
        const dm2 = dRe * dRe + dIm * dIm;
        const nRe = gScale * this.lipRadRe[b], nIm = gScale * this.lipRadIm[b];
        const oRe = (nRe * dRe + nIm * dIm) / dm2;
        const oIm = (nIm * dRe - nRe * dIm) / dm2;
        hVRe[b] = oRe; hVIm[b] = oIm;
        oralPow += oRe * oRe + oIm * oIm;

        const bp = 0.25 + 0.75 * Math.exp(-0.5 * Math.pow((this.freqsHz[b] - fricFc) / fricBw, 2));
        const lrRe = this.lipRadRe[b], lrIm = this.lipRadIm[b];
        const frRe = (hfRe * lrRe - hfIm * lrIm) * bp;
        const frIm = (hfRe * lrIm + hfIm * lrRe) * bp;
        hFRe[b] = frRe; hFIm[b] = frIm;
        fricPow += frRe * frRe + frIm * frIm;
      }

      const oNorm = Math.max(0.25, Math.sqrt(oralPow / this.nBins));
      const fNorm = Math.max(0.25, Math.sqrt(fricPow / this.nBins));
      const vBlend = 0.72 * velum;
      for (let b = 0; b < this.nBins; b++) {
        hVRe[b] = (1 - vBlend) * (hVRe[b] / oNorm) + vBlend * this.nasalRe[b];
        hVIm[b] = (1 - vBlend) * (hVIm[b] / oNorm) + vBlend * this.nasalIm[b];
        hFRe[b] /= fNorm; hFIm[b] /= fNorm;
      }

      vRe.fill(0); vIm.fill(0); fRe.fill(0); fIm.fill(0);
      const center = frame * this.hop;
      for (let i = 0; i < this.winLen; i++) {
        const idx = center - halfWin + i;
        if (idx >= 0 && idx < L) {
          const w = this.window[i];
          vRe[padOff + i] = voiceSrc[idx] * w;
          fRe[padOff + i] = fricSrc[idx] * w;
        }
      }
      fftRadix2(vRe, vIm, false);
      fftRadix2(fRe, fIm, false);
      for (let b = 0; b < this.nBins; b++) {
        const yr = vRe[b] * hVRe[b] - vIm[b] * hVIm[b] + fRe[b] * hFRe[b] - fIm[b] * hFIm[b];
        const yi = vRe[b] * hVIm[b] + vIm[b] * hVRe[b] + fRe[b] * hFIm[b] + fIm[b] * hFRe[b];
        vRe[b] = yr; vIm[b] = yi;
        if (b > 0 && b < this.nBins - 1) {
          const m = this.nFft - b;
          vRe[m] = yr; vIm[m] = -yi;
        }
      }
      fftRadix2(vRe, vIm, true);
      for (let i = 0; i < this.winLen; i++) {
        const idx = center - halfWin + i;
        if (idx >= 0 && idx < L) {
          const w = this.window[i];
          out[idx] += vRe[padOff + i] * w;
          winNorm[idx] += w * w;
        }
      }
    }

    let peak = 1e-4;
    for (let i = 0; i < L; i++) {
      if (winNorm[i] > 1e-4) out[i] /= winNorm[i];
      out[i] = Math.tanh(out[i] * 0.85);
      const a = Math.abs(out[i]);
      if (a > peak) peak = a;
    }
    if (peak > 0.96) {
      const s = 0.94 / peak;
      for (let i = 0; i < L; i++) out[i] *= s;
    }
    return { pcm: out, diamSeq, burstFrame };
  }
}

export function encodeWavBlob(samples, sampleRate = 24000) {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const view = new DataView(buf);
  const ws = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  ws(0, "RIFF"); view.setUint32(4, 36 + n * 2, true); ws(8, "WAVE");
  ws(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); view.setUint16(32, 2, true);
  view.setUint16(34, 16, true); ws(36, "data"); view.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const v = clamp(samples[i], -1, 1);
    view.setInt16(off, v < 0 ? v * 0x8000 : v * 0x7fff, true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}
