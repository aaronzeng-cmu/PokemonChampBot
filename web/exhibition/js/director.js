// Plays beats one at a time: text box, effects, pacing. Speed 1 (normal), 2 (fast) or 0 (instant).
// Skip finishes the current turn instantly; tapping the text box advances one beat.

const SPEED_KEY = "vgc_exhibition_speed";

export function loadSpeed() {
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) return 0;
  try {
    const raw = localStorage.getItem(SPEED_KEY);
    if (raw === null) return 1; // no saved choice: normal speed (Number(null) would be 0 = Instant)
    const v = Number(raw);
    return v === 0 || v === 2 ? v : 1;
  } catch { return 1; }
}
export function saveSpeed(v) { try { localStorage.setItem(SPEED_KEY, String(v)); } catch { /* ignore */ } }

/**
 * @param {object} o
 *   textEl: element for the narration line (aria-live region)
 *   onBeat(beat, instant): applies stage sync + effects for a beat
 *   onLog(beat): records a beat's text in the battle log
 *   getSpeed(): 0|1|2
 *   onPlaying(bool): toggles playing UI (caret, Skip button)
 */
export function createDirector({ textEl, onBeat, onLog, getSpeed, onPlaying }) {
  let skipping = false;
  let advanceNow = null;
  let playing = false;

  function wait(ms) {
    return new Promise((resolve) => {
      const timer = setTimeout(done, ms);
      function done() { clearTimeout(timer); advanceNow = null; resolve(); }
      advanceNow = done;
    });
  }

  /** beats: iterable (may be a generator that builds beats lazily as state changes). */
  async function play(beats) {
    playing = true;
    skipping = false;
    onPlaying(true);
    let lastText = null;
    try {
      for (const beat of beats) {
        if (!beat) continue;
        const speed = getSpeed();
        const instant = skipping || speed === 0;
        onBeat(beat, instant);
        if (beat.text) {
          lastText = beat.text;
          onLog(beat);
          if (!instant) textEl.innerHTML = beat.text;
        }
        if (!instant) {
          const base = beat.dur ?? (beat.text ? 950 : 0);
          if (base > 0) await wait(base / speed);
        }
      }
    } finally {
      if (lastText !== null && (skipping || getSpeed() === 0)) textEl.innerHTML = lastText;
      playing = false;
      skipping = false;
      advanceNow = null;
      onPlaying(false);
    }
  }

  return {
    play,
    get playing() { return playing; },
    skip() { skipping = true; if (advanceNow) advanceNow(); },
    advance() { if (advanceNow) advanceNow(); },
  };
}

/* Synthesized sound effects (no audio files). Off unless the visitor turns sound on. */
let audio = null;
const TONES = {
  move: [330, 0.12, "sine"], hit: [140, 0.16, "triangle"], super: [520, 0.24, "square"], faint: [110, 0.45, "triangle"],
  mega: [880, 0.55, "sine"], win: [784, 0.7, "sine"], lose: [196, 0.6, "triangle"], switch: [440, 0.1, "sine"],
  heal: [660, 0.2, "sine"], up: [600, 0.15, "sine"], down: [260, 0.15, "sine"], block: [900, 0.08, "square"], tick: [700, 0.04, "sine"],
};
export function sfx(kind, enabled) {
  if (!enabled || !TONES[kind]) return;
  try {
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const [f, d, type] = TONES[kind];
    const o = audio.createOscillator(), g = audio.createGain();
    o.type = type;
    o.frequency.setValueAtTime(f, audio.currentTime);
    if (kind === "win") o.frequency.linearRampToValueAtTime(f * 1.5, audio.currentTime + d);
    if (kind === "lose" || kind === "faint") o.frequency.linearRampToValueAtTime(f * 0.6, audio.currentTime + d);
    g.gain.setValueAtTime(0.07, audio.currentTime);
    g.gain.exponentialRampToValueAtTime(0.0001, audio.currentTime + d);
    o.connect(g).connect(audio.destination);
    o.start();
    o.stop(audio.currentTime + d);
  } catch { /* audio unavailable */ }
}
