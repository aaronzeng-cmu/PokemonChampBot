// Optional window sound. OBS Virtual Camera carries no audio. On this setup OBS already plays the game
// sound (its Mic/Aux input is the capture card, with audio monitoring on) and keeps it out of its own
// recording. Playing it here too would echo and would be recorded twice through OBS's Desktop Audio, so
// window sound is off unless the player turns it on (button or M); the choice is remembered. When on,
// the window plays the capture card's audio input (e.g. "Digital Audio Interface (UGREEN 25854)") in
// shared mode next to OBS. Live only: replays have no sound here. The device is opened only once it is
// listed by label (microphone access allowed for this window, which the launcher does).

const AUDIO_RE = /ugreen|digital audio interface|usb3\.0 capture|hdmi capture|capture card/i;
const RETRY_MS = 4000;
const ENABLED_KEY = 'switchPlay.windowSound';

export class GameAudio {
  constructor(el) {
    this.el = el;
    this.mode = null;
    this.stream = null;
    this.label = '';
    this.error = '';
    this.timer = null;
    this.starting = false;
    try { this.enabled = localStorage.getItem(ENABLED_KEY) === '1'; } catch (_) { this.enabled = false; }
    this.state = this.enabled ? 'off' : 'disabled'; // disabled | off | on | no_permission | not_found | error | replay
    if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
      navigator.mediaDevices.addEventListener('devicechange', () => { if (this._wanted() && !this.stream) this.start(); });
    }
  }

  get stats() {
    return { state: this.state, label: this.label, enabled: this.enabled, error: this.error };
  }

  /** Called with the video mode on every state poll. */
  configure(mode) {
    if (!mode || mode === this.mode) return;
    this.mode = mode;
    this._apply();
  }

  /** The advisor restarted or the window came back online: retry if sound should play but does not. */
  reconnect() {
    if (this._wanted() && !this.stream) this.start();
  }

  toggle() {
    this.enabled = !this.enabled;
    try { localStorage.setItem(ENABLED_KEY, this.enabled ? '1' : '0'); } catch (_) { /* ignore */ }
    this._apply();
  }

  _wanted() {
    return this.enabled && Boolean(this.mode) && this.mode !== 'replay';
  }

  _apply() {
    if (this._wanted()) {
      if (this.state === 'disabled' || this.state === 'replay') this.state = 'off';
      this.start();
    } else {
      this.stop();
      this.state = !this.enabled ? 'disabled' : 'replay';
    }
  }

  async start() {
    if (this.starting || this.stream || !this._wanted()) return;
    this.starting = true;
    clearTimeout(this.timer);
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const inputs = devices.filter((d) => d.kind === 'audioinput');
      if (!inputs.some((d) => d.label)) { this.state = 'no_permission'; throw new Error('labels hidden'); }
      const dev = inputs.find((d) => d.label && AUDIO_RE.test(d.label) && d.deviceId !== 'default' && d.deviceId !== 'communications');
      if (!dev) { this.state = 'not_found'; throw new Error('capture card audio not found'); }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: false,
        audio: {
          deviceId: { exact: dev.deviceId },
          // Game audio, not a voice: no voice processing.
          echoCancellation: false, noiseSuppression: false, autoGainControl: false,
          channelCount: { ideal: 2 }, sampleRate: { ideal: 48000 }, latency: { ideal: 0.01 },
        },
      });
      if (!this._wanted()) { stream.getTracks().forEach((t) => t.stop()); return; } // turned off meanwhile
      this.stream = stream;
      this.label = dev.label;
      this.state = 'on';
      this.error = '';
      stream.getAudioTracks().forEach((track) => track.addEventListener('ended', () => {
        this.stream = null;
        this.state = 'off';
        this._schedule();
      }));
      this.el.srcObject = stream;
      await this.el.play().catch((err) => { this.error = (err && err.name) || 'play failed'; });
    } catch (err) {
      if (this.state === 'on' || this.state === 'off') this.state = 'error';
      if (this.state === 'error') this.error = (err && (err.name || err.message)) || 'audio error';
      this._schedule();
    } finally {
      this.starting = false;
    }
  }

  stop() {
    clearTimeout(this.timer);
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.el.srcObject = null;
  }

  _schedule() {
    clearTimeout(this.timer);
    if (this._wanted()) this.timer = setTimeout(() => this.start(), RETRY_MS);
  }
}
