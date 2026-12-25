// Exact JS port of src/russian_g2p.py for browser-side Russian G2P.
// Supports both prefix '+' (Natasha style: 'прив+ет', '+он', 'нег+о')
// and suffix Unicode combining acute '\u0301' (Ruslan style: 'приве́т').

export const PAD = "<pad>";
export const BOS = "<bos>";
export const EOS = "<eos>";
export const SP = "<sp>";

export const PHONEMES = [
  PAD, BOS, EOS, SP,
  "a", "o", "u", "i", "e", "y",
  "b", "p", "v", "f", "g", "k", "d", "t",
  "zh", "z", "s", "j", "l", "m", "n", "r", "h", "ts", "sh",
  "bj", "pj", "vj", "fj", "gj", "kj", "dj", "tj",
  "zj", "sj", "lj", "mj", "nj", "rj", "hj", "chj", "shchj",
];

export const PHONEME_TO_ID = Object.fromEntries(PHONEMES.map((p, i) => [p, i]));

const VOWELS_HARD = { "а": "a", "о": "o", "у": "u", "э": "e", "ы": "y" };
const VOWELS_SOFT = { "я": "a", "ё": "o", "ю": "u", "е": "e", "и": "i" };
const ALL_VOWELS = new Set([...Object.keys(VOWELS_HARD), ...Object.keys(VOWELS_SOFT)]);

const CONS_MAP = {
  "б": "b", "п": "p", "в": "v", "ф": "f", "г": "g", "к": "k",
  "д": "d", "т": "t", "ж": "zh", "з": "z", "с": "s", "й": "j",
  "л": "l", "м": "m", "н": "n", "р": "r", "х": "h",
  "ц": "ts", "ч": "chj", "ш": "sh", "щ": "shchj",
};

const ALWAYS_HARD = new Set(["ж", "ш", "ц"]);
const ALWAYS_SOFT = new Set(["ч", "щ", "й"]);
const PALATALIZABLE = new Set(["б", "п", "в", "ф", "г", "к", "д", "т", "з", "с", "л", "м", "н", "р", "х"]);

const VOICED_TO_VOICELESS = { "б": "п", "в": "ф", "г": "к", "д": "т", "ж": "ш", "з": "с" };
const VOICELESS_TO_VOICED = { "п": "б", "ф": "в", "к": "г", "т": "д", "ш": "ж", "с": "з" };
const VOICELESS_TRIGGERS = new Set([...Object.keys(VOICELESS_TO_VOICED), "ч", "щ", "ц", "х"]);
const VOICED_TRIGGERS = new Set(["б", "г", "д", "ж", "з"]);

const SILENT_CLUSTERS = [
  ["стн", "сн"],
  ["здн", "зн"],
  ["стл", "сл"],
  ["вств", "ств"],
  ["лнц", "нц"],
  ["рдц", "рц"],
  ["рдч", "рч"],
  ["нтск", "нск"],
  ["стск", "сск"],
];

function applyConsonantRules(word) {
  let w = word;
  for (const [src, dst] of SILENT_CLUSTERS) {
    w = w.split(src).join(dst);
  }
  const chars = [...w];
  const n = chars.length;

  // Word-final devoicing first so it propagates leftward through clusters
  if (n > 0 && VOICED_TO_VOICELESS[chars[n - 1]]) {
    chars[n - 1] = VOICED_TO_VOICELESS[chars[n - 1]];
  } else if (n >= 2 && chars[n - 1] === "ь" && VOICED_TO_VOICELESS[chars[n - 2]]) {
    chars[n - 2] = VOICED_TO_VOICELESS[chars[n - 2]];
  }

  for (let i = n - 2; i >= 0; i--) {
    const ch = chars[i];
    const nxt = chars[i + 1];
    if (VOICED_TO_VOICELESS[ch] && VOICELESS_TRIGGERS.has(nxt)) {
      chars[i] = VOICED_TO_VOICELESS[ch];
    } else if (VOICELESS_TO_VOICED[ch] && VOICED_TRIGGERS.has(nxt)) {
      chars[i] = VOICELESS_TO_VOICED[ch];
    }
  }
  return chars.join("");
}

function g2pWord(rawWord) {
  const lower = rawWord.toLowerCase();
  let stressedVowelIdx = null;
  const cleanChars = [];
  let vowelCount = 0;
  let prefixStressNext = false;

  for (const ch of lower) {
    if (ch === "+") {
      prefixStressNext = true;
      continue;
    }
    if (ch === "\u0301") {
      if (vowelCount > 0) stressedVowelIdx = vowelCount - 1;
      continue;
    }
    if (ALL_VOWELS.has(ch)) {
      if (ch === "ё" || prefixStressNext) {
        stressedVowelIdx = vowelCount;
        prefixStressNext = false;
      }
      vowelCount += 1;
    }
    cleanChars.push(ch);
  }

  let word = cleanChars.join("");
  if (word.length >= 4 && (word.endsWith("ого") || word.endsWith("его"))) {
    word = word.slice(0, -2) + "в" + word.slice(-1);
  }
  word = applyConsonantRules(word);

  const tokens = [];
  let vIdx = 0;
  const n = word.length;
  for (let i = 0; i < n; i++) {
    const ch = word[i];
    const prev = i > 0 ? word[i - 1] : "";
    const nxt = i + 1 < n ? word[i + 1] : "";

    if (ch === "ь" || ch === "ъ") continue;

    if (VOWELS_HARD[ch]) {
      let ph = VOWELS_HARD[ch];
      if (ch === "о" && stressedVowelIdx !== null && vIdx !== stressedVowelIdx) {
        ph = "a";
      }
      tokens.push(ph);
      vIdx++;
      continue;
    }

    if (VOWELS_SOFT[ch]) {
      const ph = VOWELS_SOFT[ch];
      if (ch !== "и" && (i === 0 || ALL_VOWELS.has(prev) || prev === "ь" || prev === "ъ")) {
        tokens.push("j");
      }
      tokens.push(ph);
      vIdx++;
      continue;
    }

    if (CONS_MAP[ch]) {
      const base = CONS_MAP[ch];
      const isSoft =
        PALATALIZABLE.has(ch) &&
        !ALWAYS_HARD.has(ch) &&
        !ALWAYS_SOFT.has(ch) &&
        (VOWELS_SOFT[nxt] !== undefined || nxt === "ь");
      if (isSoft && PHONEME_TO_ID[base + "j"] !== undefined) {
        tokens.push(base + "j");
      } else {
        tokens.push(base);
      }
    }
  }
  return tokens;
}

export function textToPhonemes(text, addBosEos = true) {
  const words = text.match(/[а-яА-ЯёЁ\u0301+]+/g) || [];
  const out = addBosEos ? [BOS] : [];
  for (let wi = 0; wi < words.length; wi++) {
    if (wi > 0) out.push(SP);
    out.push(...g2pWord(words[wi]));
  }
  if (addBosEos) out.push(EOS);
  return out;
}

export function textToIds(text, addBosEos = true) {
  return textToPhonemes(text, addBosEos).map((p) =>
    PHONEME_TO_ID[p] !== undefined ? PHONEME_TO_ID[p] : PHONEME_TO_ID[SP]
  );
}
