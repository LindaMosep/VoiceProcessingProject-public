/* global JSZip */

const el = (id) => document.getElementById(id);

const ui = {
  apiBase: el('apiBase'),
  text: el('text'),
  btn: el('btn'),
  status: el('status'),
  audio: el('audio'),
  img: el('img'),
  imgBox: el('imgBox'),
  imgOverlay: el('imgOverlay'),
  phonemes: el('phonemes'),
  textPreview: el('textPreview'),
  history: el('history'),
};

let currentAudioUrl = null;
let currentImgUrl = null;
let currentTokenStarts = [];
let currentTokenEnds = [];
let currentActiveTokenIndex = -1;
let currentAlignment = null;
let previewTimerId = null;

let currentWordRanges = [];
let currentTokenToWordIndex = [];
let currentActiveWordIndex = -1;

/** @type {{id:string, createdAt:number, text:string, wavName:string, pngName:string, wavBlob:Blob, pngBlob:Blob, phonemesRaw:string, tokens:string[], alignment:any}[]} */
const historyItems = [];
const HISTORY_LIMIT = 12;

function setStatus(message, kind = '') {
  ui.status.className = 'status' + (kind ? ' ' + kind : '');
  ui.status.textContent = message;
}

function cleanupUrls() {
  if (currentAudioUrl) URL.revokeObjectURL(currentAudioUrl);
  if (currentImgUrl) URL.revokeObjectURL(currentImgUrl);
  currentAudioUrl = null;
  currentImgUrl = null;
}

function extractPhonemesFromFilename(filename) {
  // Expect: "<text>-<phones>.wav" (or .png)
  const stem = filename.replace(/\.[^.]+$/, '');
  const idx = stem.indexOf('-');
  if (idx === -1) return '';
  return stem.slice(idx + 1);
}

function normalizePhonemes(raw) {
  return String(raw || '')
    .trim()
    .replace(/_+/g, ' ')
    .replace(/\|+/g, ' ')
    .replace(/,+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function splitTokens(raw) {
  const s = normalizePhonemes(raw);
  if (!s) return [];
  return s.split(' ').filter(Boolean);
}

function stripStress(token) {
  return String(token || '').replace(/[0-2]$/, '');
}

function arpaBase(token) {
  return stripStress(token).toUpperCase();
}

function isArpaVowel(base) {
  // ARPAbet vowels (without stress digits)
  return (
    base === 'AA' ||
    base === 'AE' ||
    base === 'AH' ||
    base === 'AO' ||
    base === 'AW' ||
    base === 'AY' ||
    base === 'EH' ||
    base === 'ER' ||
    base === 'EY' ||
    base === 'IH' ||
    base === 'IY' ||
    base === 'OW' ||
    base === 'OY' ||
    base === 'UH' ||
    base === 'UW'
  );
}

function arpaToIpaToken(token) {
  const t = String(token || '');
  const base = arpaBase(t);

  // Special silence tokens used by this repo
  if (base === 'SP' || base === 'SIL' || base === 'SPN') return ' ';

  // Common ARPAbet -> IPA mapping (English-focused).
  // This is a phoneme-level mapping; exact allophony/accent may differ.
  const map = {
    // consonants
    B: 'b',
    CH: 'tʃ',
    D: 'd',
    DH: 'ð',
    F: 'f',
    G: 'ɡ',
    HH: 'h',
    JH: 'dʒ',
    K: 'k',
    L: 'l',
    M: 'm',
    N: 'n',
    NG: 'ŋ',
    P: 'p',
    R: 'r',
    S: 's',
    SH: 'ʃ',
    T: 't',
    TH: 'θ',
    V: 'v',
    W: 'w',
    Y: 'j',
    Z: 'z',
    ZH: 'ʒ',

    // vowels
    AA: 'ɑ',
    AE: 'æ',
    AH: 'ʌ',
    AO: 'ɔ',
    AW: 'aʊ',
    AY: 'aɪ',
    EH: 'ɛ',
    ER: 'ɜr',
    EY: 'eɪ',
    IH: 'ɪ',
    IY: 'i',
    OW: 'oʊ',
    OY: 'ɔɪ',
    UH: 'ʊ',
    UW: 'u',
  };

  return map[base] || t;
}

function stressOfToken(token) {
  const m = String(token || '').match(/([0-2])$/);
  return m ? m[1] : '';
}

function formatTime(ts) {
  const d = new Date(ts);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

function setActiveToken(index) {
  if (index === currentActiveTokenIndex) return;
  const prev = ui.phonemes.querySelector('.phonemeToken.active');
  if (prev) prev.classList.remove('active');
  currentActiveTokenIndex = index;
  if (index < 0) return;
  const elToken = ui.phonemes.querySelector(`[data-idx="${index}"]`);
  if (elToken) elToken.classList.add('active');
}

function setActiveWord(index) {
  if (!ui.textPreview) return;
  if (index === currentActiveWordIndex) return;
  const prev = ui.textPreview.querySelector('.textWord.active');
  if (prev) prev.classList.remove('active');
  currentActiveWordIndex = index;
  if (index < 0) return;
  const elWord = ui.textPreview.querySelector(`[data-widx="${index}"]`);
  if (elWord) elWord.classList.add('active');
}

function splitTextPartsForWordSpans(text) {
  // Mirrors backend English preprocess split: delimiters are punctuation + whitespace.
  // Keep delimiters as text nodes so preview preserves original spacing/punctuation.
  return String(text || '').split(/([,;.\-\?\!\s]+)/);
}

function renderTextPreview(text) {
  if (!ui.textPreview) return;
  ui.textPreview.innerHTML = '';
  currentActiveWordIndex = -1;
  setActiveWord(-1);

  const parts = splitTextPartsForWordSpans(text);
  let widx = 0;
  for (const part of parts) {
    if (!part) continue;
    if (/^[,;.\-\?\!\s]+$/.test(part)) {
      ui.textPreview.appendChild(document.createTextNode(part));
      continue;
    }
    const word = String(part).trim();
    if (!word) {
      ui.textPreview.appendChild(document.createTextNode(part));
      continue;
    }
    const span = document.createElement('span');
    span.className = 'textWord';
    span.dataset.widx = String(widx);
    span.textContent = part;
    ui.textPreview.appendChild(span);
    widx++;
  }
}

function clearPreviewTimer() {
  if (previewTimerId != null) {
    clearTimeout(previewTimerId);
    previewTimerId = null;
  }
}

function playTokenSegment(index) {
  if (!currentTokenStarts.length || !currentTokenEnds.length) {
    setStatus('Fonem zamanlaması yok. (Alignment JSON gelmedi)', 'error');
    return;
  }
  const start = Number(currentTokenStarts[index]);
  const end = Number(currentTokenEnds[index]);
  if (!Number.isFinite(start) || !Number.isFinite(end)) return;

  clearPreviewTimer();

  // Seek slightly before start to avoid cutting the transient.
  const seekTo = Math.max(0, start - 0.02);
  try {
    ui.audio.currentTime = seekTo;
  } catch {
    // Ignore if browser refuses before metadata is loaded.
  }

  const p = ui.audio.play();
  if (p && typeof p.catch === 'function') p.catch(() => {});

  // Best-effort: stop at token end.
  const durMs = Math.max(0, (end - start) * 1000);
  previewTimerId = setTimeout(() => {
    // Only pause if we're still around that segment (avoid fighting user).
    if (!ui.audio.paused && ui.audio.currentTime >= end - 0.05) {
      ui.audio.pause();
    }
  }, Math.min(4000, durMs + 120));
}

function buildLinearTimings(tokens, durationSeconds) {
  const n = tokens.length;
  if (!n || !Number.isFinite(durationSeconds) || durationSeconds <= 0) {
    currentTokenStarts = [];
    currentTokenEnds = [];
    return;
  }

  currentTokenStarts = new Array(n);
  currentTokenEnds = new Array(n);
  for (let i = 0; i < n; i++) {
    const a = (i / n) * durationSeconds;
    const b = ((i + 1) / n) * durationSeconds;
    currentTokenStarts[i] = a;
    currentTokenEnds[i] = b;
  }
}

function buildTimingsFromAlignment(alignment) {
  if (!alignment) return false;
  const starts = alignment.token_start_seconds;
  const ends = alignment.token_end_seconds;
  if (!Array.isArray(starts) || !Array.isArray(ends) || starts.length !== ends.length || !starts.length) {
    return false;
  }
  const s = starts.map((x) => Number(x));
  const e = ends.map((x) => Number(x));
  if (!s.every(Number.isFinite) || !e.every(Number.isFinite)) return false;
  currentTokenStarts = s;
  currentTokenEnds = e;
  return true;
}

function renderPhonemes(tokens, wordEndIndices) {
  ui.phonemes.innerHTML = '';
  currentActiveTokenIndex = -1;
  setActiveToken(-1);

  currentWordRanges = [];
  currentTokenToWordIndex = [];

  if (!tokens.length) {
    ui.phonemes.textContent = 'Fonem bulunamadı (dosya adı beklenen formatta değil).';
    return;
  }

  const wrap = document.createElement('div');
  wrap.className = 'phonemeTokens';

  // Prefer alignment-provided word boundaries so '/' placement matches real words.
  // Fallback: infer word boundaries from silence tokens.
  /** @type {{startIdx:number, endIdx:number}[]} */
  const wordRanges = [];
  if (Array.isArray(wordEndIndices) && wordEndIndices.length) {
    const ends = wordEndIndices
      .map((x) => Number(x))
      .filter((x) => Number.isFinite(x))
      .map((x) => Math.trunc(x))
      .filter((x) => x >= 0 && x < tokens.length)
      .sort((a, b) => a - b);
    let start = 0;
    for (const end of ends) {
      if (end >= start) {
        wordRanges.push({ startIdx: start, endIdx: end });
        start = end + 1;
      }
    }
    if (start < tokens.length) wordRanges.push({ startIdx: start, endIdx: tokens.length - 1 });
  } else {
    let wordStart = 0;
    for (let i = 0; i <= tokens.length; i++) {
      const tok = tokens[i];
      const base = arpaBase(tok);
      const isBoundary = i === tokens.length || base === 'SP' || base === 'SIL' || base === 'SPN';
      if (isBoundary) {
        if (i > wordStart) wordRanges.push({ startIdx: wordStart, endIdx: i - 1 });
        wordStart = i + 1;
      }
    }
  }

  const rangeByStart = new Map(wordRanges.map((r) => [r.startIdx, r]));
  const rangeIndexByStart = new Map(wordRanges.map((r, i) => [r.startIdx, i]));

  currentWordRanges = wordRanges;
  currentTokenToWordIndex = new Array(tokens.length).fill(-1);
  for (let wi = 0; wi < wordRanges.length; wi++) {
    const r = wordRanges[wi];
    for (let ti = r.startIdx; ti <= r.endIdx; ti++) currentTokenToWordIndex[ti] = wi;
  }

  for (let idx = 0; idx < tokens.length; idx++) {
    const t = tokens[idx];
    const base = arpaBase(t);

    // word container when this token begins a word
    const range = rangeByStart.get(idx);
    if (range) {
      const wordIdx = rangeIndexByStart.get(idx) ?? 0;
      const wordEl = document.createElement('span');
      wordEl.className = 'phonemeWord';

      // Add primary/secondary stress mark for multi-vowel words.
      let vowelCount = 0;
      let wordStress = '';
      for (let j = range.startIdx; j <= range.endIdx; j++) {
        const b = arpaBase(tokens[j]);
        if (isArpaVowel(b)) {
          vowelCount++;
          const s = stressOfToken(tokens[j]);
          if (s === '1') wordStress = 'ˈ';
          else if (s === '2' && !wordStress) wordStress = 'ˌ';
        }
      }

      // render tokens in this word
      for (let j = range.startIdx; j <= range.endIdx; j++) {
        const tt = tokens[j];
        const ipa = arpaToIpaToken(tt);
        const span = document.createElement('span');
        span.className = 'phonemeToken';
        span.textContent = (j === range.startIdx && vowelCount > 1 ? wordStress : '') + ipa;
        span.dataset.idx = String(j);
        span.dataset.arpa = String(tt);

        span.tabIndex = 0;
        span.setAttribute('role', 'button');
        span.setAttribute('aria-label', `Play phoneme: ${ipa}`);
        span.addEventListener('click', () => playTokenSegment(j));
        span.addEventListener('keydown', (e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            playTokenSegment(j);
          }
        });

        wordEl.appendChild(span);
      }

      wrap.appendChild(wordEl);

      if (wordIdx < wordRanges.length - 1) {
        const slash = document.createElement('span');
        slash.className = 'phonemeSlash';
        slash.textContent = '/';
        wrap.appendChild(slash);
      }

      idx = range.endIdx;
      continue;
    }

    // boundary token (sp/sil) => visual space, keep index so timing stays aligned
    if (base === 'SP' || base === 'SIL' || base === 'SPN') {
      const sep = document.createElement('span');
      sep.className = 'phonemeSep';
      sep.dataset.idx = String(idx);
      sep.textContent = ' ';
      wrap.appendChild(sep);
      continue;
    }

    // fallback: render single token
    const span = document.createElement('span');
    span.className = 'phonemeToken';
    span.textContent = arpaToIpaToken(t);
    span.dataset.idx = String(idx);
    span.dataset.arpa = String(t);
    span.tabIndex = 0;
    span.setAttribute('role', 'button');
    span.setAttribute('aria-label', `Play phoneme: ${span.textContent}`);
    span.addEventListener('click', () => playTokenSegment(idx));
    span.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        playTokenSegment(idx);
      }
    });
    wrap.appendChild(span);
  }

  ui.phonemes.appendChild(wrap);
}

function applyResultToUI({ text, wavBlob, pngBlob, wavName, pngName, phonemesRaw, alignment }) {
  cleanupUrls();

  currentAlignment = alignment || null;
  clearPreviewTimer();

  ui.audio.pause();
  ui.audio.currentTime = 0;
  ui.audio.removeAttribute('src');

  currentAudioUrl = URL.createObjectURL(wavBlob);
  currentImgUrl = URL.createObjectURL(pngBlob);

  ui.audio.src = currentAudioUrl;
  ui.img.src = currentImgUrl;
  ui.img.style.display = 'block';

  renderTextPreview(text || ui.text.value || '');

  const tokens = Array.isArray(currentAlignment?.tokens) && currentAlignment.tokens.length
    ? currentAlignment.tokens.map(String)
    : splitTokens(phonemesRaw);
  const wordEnds = Array.isArray(currentAlignment?.word_end_token_indices)
    ? currentAlignment.word_end_token_indices
    : null;
  renderPhonemes(tokens, wordEnds);

  // Prefer model-provided timings; otherwise compute after audio metadata.
  if (!buildTimingsFromAlignment(currentAlignment)) {
    currentTokenStarts = [];
    currentTokenEnds = [];
  }
  setActiveToken(-1);
  setActiveWord(-1);

  // improve accessibility: keep original text in textarea if user wants
  if (text && !ui.text.value.trim()) ui.text.value = text;

  // keep hint status
  setStatus('Hazır.', 'ok');
}

function renderHistory() {
  ui.history.innerHTML = '';

  if (!historyItems.length) {
    ui.history.textContent = 'Henüz yok.';
    return;
  }

  historyItems
    .slice()
    .reverse()
    .forEach((item) => {
      const card = document.createElement('div');
      card.className = 'historyItem';
      card.tabIndex = 0;
      card.setAttribute('role', 'button');
      card.setAttribute('aria-label', `Use history: ${item.text}`);

      const top = document.createElement('div');
      top.className = 'historyTop';

      const text = document.createElement('div');
      text.className = 'historyText';
      text.textContent = item.text;

      const meta = document.createElement('div');
      meta.className = 'historyMeta';
      meta.textContent = formatTime(item.createdAt);

      top.appendChild(text);
      top.appendChild(meta);

      const phones = document.createElement('div');
      phones.className = 'historyPhones';
      phones.textContent = normalizePhonemes(item.phonemesRaw) || '—';

      card.appendChild(top);
      card.appendChild(phones);

      const use = () => {
        applyResultToUI(item);
      };
      card.addEventListener('click', use);
      card.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          use();
        }
      });

      ui.history.appendChild(card);
    });
}

async function unzipFirst(zipBlob) {
  if (!window.JSZip) throw new Error('JSZip yüklenemedi (internet/CDN)');

  const zip = await JSZip.loadAsync(zipBlob);

  const entries = Object.keys(zip.files)
    .map((k) => zip.files[k])
    .filter((f) => !f.dir);

  const wav = entries.find((f) => f.name.toLowerCase().endsWith('.wav'));
  const png = entries.find((f) => f.name.toLowerCase().endsWith('.png'));
  const align =
    entries.find((f) => f.name.toLowerCase().endsWith('.alignment.json')) ||
    entries.find((f) => f.name.toLowerCase().endsWith('.json'));

  if (!wav || !png) {
    throw new Error('ZIP içinde .wav ve .png bulunamadı');
  }

  const wavBytes = await wav.async('blob');
  const pngBytes = await png.async('blob');

  let alignJson = null;
  if (align) {
    try {
      const txt = await align.async('string');
      alignJson = JSON.parse(txt);
    } catch {
      alignJson = null;
    }
  }

  return {
    wavName: wav.name.split('/').pop(),
    pngName: png.name.split('/').pop(),
    wavBlob: wavBytes,
    pngBlob: pngBytes,
    alignment: alignJson,
  };
}

async function synthesize() {
  const base = ui.apiBase.value.trim().replace(/\/+$/, '');
  const text = ui.text.value.trim();
  if (!text) {
    setStatus('Metin boş olamaz.', 'error');
    return;
  }

  cleanupUrls();
  ui.audio.removeAttribute('src');
  ui.img.removeAttribute('src');
  ui.img.style.display = 'none';
  ui.phonemes.textContent = '—';
  currentTokenStarts = [];
  currentTokenEnds = [];
  setActiveToken(-1);

  ui.btn.disabled = true;
  setStatus('Üretiliyor… (bu işlem biraz sürebilir)');

  try {
    const res = await fetch(base + '/synthesize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });

    if (!res.ok) {
      let detail = '';
      try {
        const j = await res.json();
        detail = j?.detail ? String(j.detail) : JSON.stringify(j);
      } catch {
        detail = await res.text();
      }
      throw new Error(`API hata (${res.status}): ${detail}`);
    }

    const zipBlob = await res.blob();
    const { wavName, pngName, wavBlob, pngBlob, alignment } = await unzipFirst(zipBlob);

    const phonemesRaw = extractPhonemesFromFilename(wavName) || extractPhonemesFromFilename(pngName);

    const item = {
      id: String(Date.now()) + Math.random().toString(16).slice(2),
      createdAt: Date.now(),
      text,
      wavName,
      pngName,
      wavBlob,
      pngBlob,
      phonemesRaw,
      alignment,
      tokens: splitTokens(phonemesRaw),
    };

    historyItems.push(item);
    while (historyItems.length > HISTORY_LIMIT) historyItems.shift();
    renderHistory();

    applyResultToUI(item);
  } catch (e) {
    setStatus(e?.message ? e.message : String(e), 'error');
  } finally {
    ui.btn.disabled = false;
  }
}

function updateActiveFromTime() {
  const t = ui.audio.currentTime;
  if (!currentTokenStarts.length || !Number.isFinite(t)) return;
  // quick bounds
  if (t <= currentTokenStarts[0]) {
    setActiveToken(0);
    setActiveWord(currentTokenToWordIndex[0] ?? -1);
    return;
  }
  const last = currentTokenEnds.length - 1;
  if (t >= currentTokenEnds[last]) {
    setActiveToken(last);
    setActiveWord(currentTokenToWordIndex[last] ?? -1);
    return;
  }
  // linear scan is fine at small token counts
  for (let i = 0; i < currentTokenStarts.length; i++) {
    if (t >= currentTokenStarts[i] && t < currentTokenEnds[i]) {
      setActiveToken(i);
      setActiveWord(currentTokenToWordIndex[i] ?? -1);
      return;
    }
  }
}

ui.audio.addEventListener('loadedmetadata', () => {
  if (!currentTokenStarts.length) {
    const tokens = ui.phonemes.querySelectorAll('.phonemeToken');
    const n = tokens.length;
    buildLinearTimings(new Array(n), ui.audio.duration);
  }
  updateActiveFromTime();
});

ui.audio.addEventListener('timeupdate', updateActiveFromTime);
ui.audio.addEventListener('seeked', updateActiveFromTime);
ui.audio.addEventListener('pause', () => {
  clearPreviewTimer();
  setActiveToken(-1);
  setActiveWord(-1);
});
ui.audio.addEventListener('ended', () => {
  setActiveToken(-1);
  setActiveWord(-1);
});

if (ui.imgBox) {
  const closeZoom = () => {
    ui.imgBox.classList.remove('zoomed');
    if (ui.imgOverlay) ui.imgOverlay.classList.remove('show');
    ui.imgBox.style.setProperty('--ox', '50%');
    ui.imgBox.style.setProperty('--oy', '50%');
  };

  const toggleZoom = () => {
    if (!ui.img || !ui.img.src) return;
    const next = !ui.imgBox.classList.contains('zoomed');
    ui.imgBox.classList.toggle('zoomed', next);
    if (ui.imgOverlay) ui.imgOverlay.classList.toggle('show', next);
  };

  ui.imgBox.addEventListener('mousemove', (e) => {
    const target = ui.img && ui.img.style.display !== 'none' ? ui.img : ui.imgBox;
    const rect = target.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const x = ((e.clientX - rect.left) / rect.width) * 100;
    const y = ((e.clientY - rect.top) / rect.height) * 100;
    ui.imgBox.style.setProperty('--ox', `${Math.max(0, Math.min(100, x))}%`);
    ui.imgBox.style.setProperty('--oy', `${Math.max(0, Math.min(100, y))}%`);
  });
  ui.imgBox.addEventListener('mouseleave', () => {
    ui.imgBox.style.setProperty('--ox', '50%');
    ui.imgBox.style.setProperty('--oy', '50%');
  });

  ui.imgBox.addEventListener('click', (e) => {
    // Prevent accidental text selection while zooming.
    e.preventDefault();
    toggleZoom();
  });

  if (ui.imgOverlay) {
    ui.imgOverlay.addEventListener('click', closeZoom);
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeZoom();
  });
}

ui.btn.addEventListener('click', synthesize);
ui.text.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') synthesize();
});

setStatus('API çalışıyorsa “Synthesize” ile başla.');
renderHistory();
