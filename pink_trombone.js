// Pure-JS Differentiable Pink Trombone Kelly-Lochbaum vocal tract synthesizer.
// Mirrors src/pink_trombone.py at 24 kHz (20-segment female tract, LF-like harmonic
// glottal source, nasal cavity branch, front-cavity fricative noise, lung_pressure gate)
// using an overlap-add radix-2 FFT — ZERO external dependencies!

// Fast iterative radix-2 Cooley-Tukey FFT (in-place on Float32Array re, im of length N)
function fftRadix2(re, im, inverse = false) {
  const N = re.length;
  // Bit-reversal permutation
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
      let wRe = 1.0;
      let wIm = 0.0;
      for (let j = 0; j < half; j++) {
        const uIdx = i + j;
        const vIdx = uIdx + half;
        const uRe = re[uIdx];
        const uIm = im[uIdx];
        const vRe = re[vIdx] * wRe - im[vIdx] * wIm;
        const vIm = re[vIdx] * wIm + im[vIdx] * wRe;
        re[uIdx] = uRe + vRe;
        im[uIdx] = uIm + vIm;
        re[vIdx] = uRe - vRe;
        im[vIdx] = uIm - vIm;
        const nextRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextRe;
      }
    }
  }
  if (inverse) {
    const invN = 1.0 / N;
    for (let i = 0; i < N; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-x));
}

function softplus(x, beta = 4.0) {
  const bx = beta * x;
  if (bx > 20) return x;
  return Math.log(1.0 + Math.exp(bx)) / beta;
}

// Fast deterministic-ish PRNG for clean repeatable noise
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

export class PinkTromboneJS {
  constructor(cfg) {
    this.sr = cfg.sample_rate || 24000;
    this.hop = cfg.hop_length || 240;
    this.winLen = cfg.win_length || 480;
    this.nFft = cfg.n_fft || 1024;
    this.nSeg = cfg.n_segments || 20;
    this.nNasal = cfg.n_nasal_segments || 12;
    this.nHarm = cfg.n_harmonics || 48;
    this.f0Min = cfg.f0_min || 90.0;
    this.f0Max = cfg.f0_max || 460.0;
    this.rGlottis = cfg.r_glottis ?? 0.85;
    this.rLips = cfg.r_lips ?? -0.90;
    this.wallLoss = cfg.wall_loss ?? 0.992;

    this.nBins = (this.nFft >> 1) + 1;

    // Spatial positions & rest diameter profile
    this.segPos = new Float32Array(this.nSeg);
    this.restDiam = new Float32Array(this.nSeg);
    for (let i = 0; i < this.nSeg; i++) {
      const p = i / (this.nSeg - 1);
      this.segPos[i] = p;
      this.restDiam[i] =
        1.1 +
        0.8 * sigmoid((p - 0.18) * 14.0) -
        0.25 * Math.exp(-Math.pow((p - 0.88) / 0.10, 2));
    }

    // Frequency grid & radiation filter
    this.omega = new Float32Array(this.nBins);
    this.freqsHz = new Float32Array(this.nBins);
    this.eReBase = new Float32Array(this.nBins);
    this.eImBase = new Float32Array(this.nBins);
    this.lipRadRe = new Float32Array(this.nBins);
    this.lipRadIm = new Float32Array(this.nBins);
    for (let b = 0; b < this.nBins; b++) {
      const w = (b / (this.nBins - 1)) * Math.PI;
      this.omega[b] = w;
      this.freqsHz[b] = (w * this.sr) / (2 * Math.PI);
      const cw = Math.cos(w);
      const sw = -Math.sin(w);
      this.eReBase[b] = this.wallLoss * cw;
      this.eImBase[b] = this.wallLoss * sw;
      this.lipRadRe[b] = 1.0 - 0.94 * cw;
      this.lipRadIm[b] = -0.94 * sw;
    }

    // Hann window (periodic/centered to match PyTorch)
    this.window = new Float32Array(this.winLen);
    for (let i = 0; i < this.winLen; i++) {
      this.window[i] = 0.5 * (1.0 - Math.cos((2 * Math.PI * i) / this.winLen));
    }

    // Precompute fixed nasal transfer function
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
      const eRe = this.eReBase[b] * 0.985;
      const eIm = this.eImBase[b] * 0.985;
      let fRe = 1.0, fIm = 0.0;
      let bRe = -0.82, bIm = 0.0;
      for (let i = M - 2; i >= 0; i--) {
        const ri = r[i];
        const nfRe = fRe + ri * bRe;
        const nfIm = fIm + ri * bIm;
        const tbRe = ri * fRe + bRe;
        const tbIm = ri * fIm + bIm;
        const nbRe = tbRe * eRe - tbIm * eIm;
        const nbIm = tbRe * eIm + tbIm * eRe;
        fRe = nfRe; fIm = nfIm;
        bRe = nbRe; bIm = nbIm;
      }
      const fbRe = bRe * eRe - bIm * eIm;
      const fbIm = bRe * eIm + bIm * eRe;
      const dRe = fRe - this.rGlottis * fbRe + 1e-4;
      const dIm = fIm - this.rGlottis * fbIm;
      const dMag2 = dRe * dRe + dIm * dIm;
      const scale = (1.0 + this.rGlottis) * (1.0 - 0.82);
      const nRe = scale * this.lipRadRe[b];
      const nIm = scale * this.lipRadIm[b];
      const shelf = sigmoid((1800.0 - this.freqsHz[b]) / 500.0) * 0.85 + 0.15;
      const hRe = ((nRe * dRe + nIm * dIm) / dMag2) * shelf;
      const hIm = ((nIm * dRe - nRe * dIm) / dMag2) * shelf;
      this.nasalRe[b] = hRe;
      this.nasalIm[b] = hIm;
      powSum += hRe * hRe + hIm * hIm;
    }
    const norm = Math.max(1e-4, Math.sqrt(powSum / this.nBins));
    for (let b = 0; b < this.nBins; b++) {
      this.nasalRe[b] /= norm;
      this.nasalIm[b] /= norm;
    }
  }

  // Synthesize waveform Float32Array (24 kHz) from flat controls (T * 12) + live voice modifiers.
  synthesize(controls, T, mods = {}) {
    const pitchMult = Math.pow(2, (mods.pitchSemitones || 0) / 12.0);
    const tractScale = mods.tractScale || 1.0; // >1 = longer/deeper, <1 = shorter/brighter
    const whisper = mods.whisper || 0.0;       // [0..1]
    const breathAdd = mods.breathAdd || 0.0;   // [0..0.6]

    const L = T * this.hop;
    const voiceSrc = new Float32Array(L);
    const fricSrc = new Float32Array(L);
    const rng = makeRng(42);

    // Build per-sample glottal + aspiration + fricative sources
    let phase = 0.0;
    const TWO_PI = 2.0 * Math.PI;
    const invSr = TWO_PI / this.sr;
    const nyqSoft = 0.46 * this.sr;
    const kArr = new Float32Array(this.nHarm);
    for (let k = 0; k < this.nHarm; k++) kArr[k] = k + 1;
    const ampK = new Float32Array(this.nHarm);

    for (let s = 0; s < L; s++) {
      // Linear interpolation of 100 Hz controls
      const posF = (s + 0.5) / this.hop - 0.5;
      const t0 = Math.max(0, Math.min(T - 1, Math.floor(posF)));
      const t1 = Math.min(T - 1, t0 + 1);
      const frac = Math.max(0, Math.min(1, posF - t0));
      const o0 = t0 * 12;
      const o1 = t1 * 12;

      const lerp = (idx) => controls[o0 + idx] * (1 - frac) + controls[o1 + idx] * frac;

      const f0Norm = lerp(0);
      const f0Hz = (this.f0Min + (this.f0Max - this.f0Min) * f0Norm) * pitchMult;
      const voicing = lerp(1) * (1.0 - whisper);
      const tenseness = lerp(2);
      const breath = Math.min(1.0, lerp(3) + breathAdd + whisper * 0.65 * lerp(1));
      const fricLvl = lerp(10);
      const lungP = lerp(11);

      phase += invSr * f0Hz;
      if (phase > 1e6) phase -= Math.floor(phase / TWO_PI) * TWO_PI;

      // Additive LF-like harmonic glottal source (skip when voicing tiny -> 3x faster!)
      let glottal = 0.0;
      if (voicing > 0.005 && lungP > 0.005) {
        const tilt = 1.05 + 1.55 * (1.0 - tenseness);
        let energy = 1e-6;
        let activeK = 0;
        for (let k = 0; k < this.nHarm; k++) {
          const kv = kArr[k];
          const hf = f0Hz * kv;
          if (hf > this.sr * 0.52) break;
          const aa = sigmoid((nyqSoft - hf) / 250.0);
          const a = Math.pow(kv, -tilt) * aa;
          ampK[k] = a;
          energy += a * a;
          activeK = k + 1;
        }
        const invNorm = 1.0 / Math.sqrt(energy);
        for (let k = 0; k < activeK; k++) {
          glottal += ampK[k] * Math.sin(phase * kArr[k] - 0.35 * Math.PI);
        }
        glottal *= invNorm * voicing;
      }

      const asp = rng() * (0.28 * breath);
      voiceSrc[s] = (glottal + asp) * lungP;
      fricSrc[s] = rng() * (0.75 * fricLvl * lungP);
    }

    // Overlap-add frame-wise Kelly-Lochbaum filtering
    const out = new Float32Array(L);
    const winNorm = new Float32Array(L);
    const vRe = new Float32Array(this.nFft);
    const vIm = new Float32Array(this.nFft);
    const fRe = new Float32Array(this.nFft);
    const fIm = new Float32Array(this.nFft);
    const hVRe = new Float32Array(this.nBins);
    const hVIm = new Float32Array(this.nBins);
    const hFRe = new Float32Array(this.nBins);
    const hFIm = new Float32Array(this.nBins);
    const diam = new Float32Array(this.nSeg);
    const rCoef = new Float32Array(this.nSeg - 1);
    const wFric = new Float32Array(this.nSeg - 1);
    const eRe = new Float32Array(this.nBins);
    const eIm = new Float32Array(this.nBins);

    // Precompute tractScale-warped phase step e^{-j * omega * tractScale}
    for (let b = 0; b < this.nBins; b++) {
      const w = this.omega[b] * tractScale;
      eRe[b] = this.wallLoss * Math.cos(w);
      eIm[b] = -this.wallLoss * Math.sin(w);
    }

    const halfWin = this.winLen >> 1;
    const padOffset = (this.nFft - this.winLen) >> 1;

    for (let frame = 0; frame < T; frame++) {
      const o = frame * 12;
      const tIdx = 0.22 + 0.56 * controls[o + 4];
      const tDiam = 0.25 + 2.35 * controls[o + 5];
      const cIdx = 0.08 + 0.90 * controls[o + 6];
      const cDiam = 0.08 + 2.50 * controls[o + 7];
      const lipD = 0.18 + 2.20 * controls[o + 8];
      const velum = controls[o + 9];

      // Build area profile
      for (let i = 0; i < this.nSeg; i++) {
        const sp = this.segPos[i];
        let d = this.restDiam[i];
        const tw = Math.exp(-Math.pow((sp - tIdx) / 0.17, 2));
        d = d * (1 - tw) + tDiam * tw;
        const cw = Math.exp(-Math.pow((sp - cIdx) / 0.075, 2));
        const pull = sigmoid((d - cDiam) * 3.0) * cw;
        d = d * (1 - pull) + cDiam * pull;
        const lw = Math.exp(-Math.pow((sp - 1.0) / 0.085, 2));
        d = d * (1 - lw) + lipD * lw;
        d = softplus(d, 4.0) + 0.06;
        diam[i] = d * d;
      }

      let wSum = 1e-6;
      for (let i = 0; i < this.nSeg - 1; i++) {
        const raw = (diam[i] - diam[i + 1]) / (diam[i] + diam[i + 1] + 1e-6);
        rCoef[i] = 0.96 * Math.tanh(raw / 0.96);
        const w = Math.exp(-Math.pow((this.segPos[i] - cIdx) / 0.12, 2));
        wFric[i] = w;
        wSum += w;
      }
      for (let i = 0; i < this.nSeg - 1; i++) wFric[i] /= wSum;

      // Exact Kelly-Lochbaum backward recursion on FFT bins
      let oralPow = 1e-6;
      let fricPow = 1e-6;
      const gScale = (1.0 + this.rGlottis) * (1.0 + this.rLips);
      for (let b = 0; b < this.nBins; b++) {
        const ebRe = eRe[b];
        const ebIm = eIm[b];
        let fcRe = 1.0, fcIm = 0.0;
        let bcRe = this.rLips, bcIm = 0.0;
        let hfAccRe = 0.0, hfAccIm = 0.0;

        for (let i = this.nSeg - 2; i >= 0; i--) {
          const ri = rCoef[i];
          const nfRe = fcRe + ri * bcRe;
          const nfIm = fcIm + ri * bcIm;
          const tbRe = ri * fcRe + bcRe;
          const tbIm = ri * fcIm + bcIm;
          const nbRe = tbRe * ebRe - tbIm * ebIm;
          const nbIm = tbRe * ebIm + tbIm * ebRe;
          fcRe = nfRe; fcIm = nfIm;
          bcRe = nbRe; bcIm = nbIm;

          const wi = wFric[i];
          if (wi > 1e-4) {
            const dr = fcRe + 0.18;
            const di = fcIm;
            const dm2 = dr * dr + di * di;
            hfAccRe += wi * (dr / dm2);
            hfAccIm += wi * (-di / dm2);
          }
        }
        const fbRe = bcRe * ebRe - bcIm * ebIm;
        const fbIm = bcRe * ebIm + bcIm * ebRe;
        const dRe = fcRe - this.rGlottis * fbRe + 1e-4;
        const dIm = fcIm - this.rGlottis * fbIm;
        const dm2 = dRe * dRe + dIm * dIm;
        const nRe = gScale * this.lipRadRe[b];
        const nIm = gScale * this.lipRadIm[b];
        const oRe = (nRe * dRe + nIm * dIm) / dm2;
        const oIm = (nIm * dRe - nRe * dIm) / dm2;
        hVRe[b] = oRe;
        hVIm[b] = oIm;
        oralPow += oRe * oRe + oIm * oIm;

        const lrRe = this.lipRadRe[b];
        const lrIm = this.lipRadIm[b];
        const frRe = hfAccRe * lrRe - hfAccIm * lrIm;
        const frIm = hfAccRe * lrIm + hfAccIm * lrRe;
        hFRe[b] = frRe;
        hFIm[b] = frIm;
        fricPow += frRe * frRe + frIm * frIm;
      }

      const oNorm = Math.max(0.25, Math.sqrt(oralPow / this.nBins));
      const fNorm = Math.max(0.25, Math.sqrt(fricPow / this.nBins));
      const vBlend = 0.72 * velum;
      for (let b = 0; b < this.nBins; b++) {
        hVRe[b] = (1 - vBlend) * (hVRe[b] / oNorm) + vBlend * this.nasalRe[b];
        hVIm[b] = (1 - vBlend) * (hVIm[b] / oNorm) + vBlend * this.nasalIm[b];
        hFRe[b] /= fNorm;
        hFIm[b] /= fNorm;
      }

      // Window sources into zero-padded FFT buffer
      vRe.fill(0); vIm.fill(0); fRe.fill(0); fIm.fill(0);
      const center = frame * this.hop;
      for (let i = 0; i < this.winLen; i++) {
        const idx = center - halfWin + i;
        if (idx >= 0 && idx < L) {
          const w = this.window[i];
          vRe[padOffset + i] = voiceSrc[idx] * w;
          fRe[padOffset + i] = fricSrc[idx] * w;
        }
      }

      fftRadix2(vRe, vIm, false);
      fftRadix2(fRe, fIm, false);

      // Complex multiply & mirror Hermitian symmetry
      for (let b = 0; b < this.nBins; b++) {
        const yr =
          vRe[b] * hVRe[b] - vIm[b] * hVIm[b] +
          fRe[b] * hFRe[b] - fIm[b] * hFIm[b];
        const yi =
          vRe[b] * hVIm[b] + vIm[b] * hVRe[b] +
          fRe[b] * hFIm[b] + fIm[b] * hFRe[b];
        vRe[b] = yr;
        vIm[b] = yi;
        if (b > 0 && b < this.nBins - 1) {
          const mirror = this.nFft - b;
          vRe[mirror] = yr;
          vIm[mirror] = -yi;
        }
      }

      fftRadix2(vRe, vIm, true);

      // Overlap-add into output buffer
      for (let i = 0; i < this.winLen; i++) {
        const idx = center - halfWin + i;
        if (idx >= 0 && idx < L) {
          const w = this.window[i];
          out[idx] += vRe[padOffset + i] * w;
          winNorm[idx] += w * w;
        }
      }
    }

    // Normalize overlap-add and soft-clip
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
    return out;
  }
}

// Helper: encode Float32Array PCM to downloadable WAV Blob
export function encodeWavBlob(samples, sampleRate = 24000) {
  const numSamples = samples.length;
  const buf = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);
  let off = 44;
  for (let i = 0; i < numSamples; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(off, v < 0 ? v * 0x8000 : v * 0x7fff, true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}
