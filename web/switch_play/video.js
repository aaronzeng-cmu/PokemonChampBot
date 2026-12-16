// Video stage: the game picture. Prefers the browser reading "OBS Virtual Camera" directly (60 fps,
// no Python in the path). Falls back to the advisor's MJPEG relay when the camera cannot be used, and
// uses only the relay for capture-card and replay modes. Messages are shown only when there is no
// game picture to cover.

const CAMERA_RE = /obs virtual camera/i;
const CAMERA_RETRY_MS = 4000;
const BLANK_GRACE_MS = 3000;

export class VideoStage {
  constructor({ video, relay, msg }) {
    this.video = video;
    this.relay = relay;
    this.msg = msg;
    this.mode = null;          // "camera" | "capture_card" | "replay"
    this.relayUrl = null;
    this.cameraLabel = null;
    this.source = 'none';      // what is on screen now: "camera" | "relay" | "none"
    this.blocked = false;      // camera permission denied
    this.cameraError = '';
    this.stream = null;
    this.retryTimer = null;
    this.starting = false;
    this.fps = 0;
    this._frames = 0;
    this._fpsT0 = performance.now();
    this._blankSince = 0;
    this._relayFirstFrame = false;
    this._countFrames();
    this.relay.addEventListener('error', () => this._relayFailed());
  }

  get stats() {
    return { source: this.source, fps: this.fps, mode: this.mode, blocked: this.blocked, error: this.cameraError,
      needsPermission: Boolean(this.needsPermission) };
  }

  /** Called on every state poll with state.switch_play.video (may be undefined before the first poll). */
  configure(info) {
    if (!info) return;
    const mode = info.mode || 'camera';
    const relayUrl = info.relay_url || null;
    const changed = mode !== this.mode || relayUrl !== this.relayUrl;
    this.mode = mode;
    this.relayUrl = relayUrl;
    this.cameraLabel = info.camera_label || null;
    if (!changed) return;
    if (mode === 'camera') {
      this._watchPermission();
      this._startCamera();
    } else {
      this._stopCamera();
      this._startRelay();
    }
    this._render();
  }

  /** ui_state from the advisor. Returns true once a blank feed (IDLE_SIGNAL) has lasted past the grace period. */
  setSignal(uiState) {
    if (uiState === 'IDLE_SIGNAL') {
      if (!this._blankSince) this._blankSince = performance.now();
    } else {
      this._blankSince = 0;
    }
    return Boolean(this._blankSince && performance.now() - this._blankSince > BLANK_GRACE_MS);
  }

  // ---------- camera ----------
  async _startCamera() {
    if (this.starting || this.stream) return;
    this.starting = true;
    clearTimeout(this.retryTimer);
    // Show the relay while the camera opens (the first-run permission prompt can wait on the player).
    if (this.relayUrl) this._startRelay();
    try {
      const deviceId = await this._findCamera();
      if (!deviceId) throw Object.assign(new Error('OBS Virtual Camera not found'), { name: 'NotFoundError' });
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { deviceId: { exact: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 60 } },
      });
      this.stream = stream;
      this.blocked = false;
      this.cameraError = '';
      const track = stream.getVideoTracks()[0];
      track.addEventListener('ended', () => {
        this.stream = null;
        this.source = 'none';
        this._render();
        this._scheduleRetry();
      });
      this.video.srcObject = stream;
      this.video.hidden = false;
      this._stopRelay();
      this.source = 'camera';
    } catch (err) {
      this.stream = null;
      if (err && err.name === 'NotAllowedError') this.blocked = true;
      this.cameraError = (err && (err.name || err.message)) || 'camera error';
      this.video.hidden = true;
      if (this.relayUrl) this._startRelay();
      if (!this.blocked) this._scheduleRetry();
    } finally {
      this.starting = false;
      this._render();
    }
  }

  async _findCamera() {
    // Open only a device already identified as OBS by its label. Until camera access is allowed for this
    // window, Chromium hides labels (and lists a single placeholder), so nothing is opened: probing would
    // risk grabbing the capture card OBS holds, or a webcam. The relay plays meanwhile; the player allows
    // the camera once in the window's site permissions and the permission watcher switches to it.
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === 'videoinput' && d.label);
    this.needsPermission = cams.length === 0;
    if (this.needsPermission) return null;
    const wanted = this.cameraLabel ? new RegExp(this.cameraLabel.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'i') : CAMERA_RE;
    const hit = cams.find((d) => wanted.test(d.label)) || cams.find((d) => CAMERA_RE.test(d.label));
    return hit ? hit.deviceId : null;
  }

  /** Retry the camera as soon as camera access changes (allowed in site permissions, or revoked). */
  _watchPermission() {
    if (this._permWatch || !navigator.permissions || !navigator.permissions.query) return;
    this._permWatch = true;
    navigator.permissions.query({ name: 'camera' }).then((status) => {
      this.blocked = status.state === 'denied';
      status.onchange = () => {
        this.blocked = status.state === 'denied';
        if (this.mode === 'camera' && !this.stream) this._startCamera();
        this._render();
      };
    }).catch(() => { /* permission queries unsupported: the 4 s retry still runs */ });
  }

  /** The advisor restarted or came back: reopen whichever source is not live. */
  reconnect() {
    if (this.mode === 'camera' && !this.stream) this._startCamera();
    else if (this.source === 'relay' && this.relayUrl) this._loadRelay();
  }

  _scheduleRetry() {
    clearTimeout(this.retryTimer);
    if (this.mode !== 'camera') return;
    this.retryTimer = setTimeout(() => this._startCamera(), CAMERA_RETRY_MS);
  }

  _stopCamera() {
    clearTimeout(this.retryTimer);
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
    this.video.hidden = true;
  }

  // ---------- relay ----------
  _startRelay() {
    if (!this.relayUrl) { this.source = this.stream ? 'camera' : 'none'; return; }
    if (this.source === 'relay' && !this.relay.hidden) return;
    this.relay.hidden = false;
    this.source = 'relay';
    this._loadRelay();
  }

  /** (Re)open the relay stream and clear the empty-stage message once this attempt shows a frame. */
  _loadRelay() {
    const attempt = (this._relayAttempt = (this._relayAttempt || 0) + 1);
    this._relayFirstFrame = false;
    this.relay.src = `${this.relayUrl}?t=${Date.now()}`;
    const check = () => {
      if (this.source !== 'relay' || attempt !== this._relayAttempt) return;
      if (this.relay.naturalWidth > 0) { this._relayFirstFrame = true; this._render(); return; }
      requestAnimationFrame(check); // every paint, so the message never sits over a decoded frame
    };
    check();
  }

  _stopRelay() {
    this.relay.hidden = true;
    this.relay.removeAttribute('src');
    this._relayFirstFrame = false;
  }

  _relayFailed() {
    if (this.source !== 'relay') return;
    this._relayFirstFrame = false;
    this._render();
    setTimeout(() => { if (this.source === 'relay') this._loadRelay(); }, 2000);
  }

  // ---------- frame counter ----------
  _countFrames() {
    const tick = () => {
      this._frames++;
      const now = performance.now();
      if (now - this._fpsT0 >= 1000) {
        this.fps = Math.round((this._frames * 1000) / (now - this._fpsT0));
        this._frames = 0;
        this._fpsT0 = now;
      }
      if ('requestVideoFrameCallback' in this.video) this.video.requestVideoFrameCallback(tick);
    };
    if ('requestVideoFrameCallback' in this.video) this.video.requestVideoFrameCallback(tick);
  }

  // ---------- empty-stage messages ----------
  _render() {
    const showing = (this.source === 'camera' && this.stream) || (this.source === 'relay' && this._relayFirstFrame);
    let title = '';
    let sub = '';
    if (!this.mode) {
      title = 'Connecting to the game video…';
    } else if (!showing) {
      if (this.mode === 'camera' && this.blocked) {
        title = 'Camera access is blocked';
        sub = this.relayUrl
          ? 'Using the 30 fps relay as soon as it starts. For 60 fps, close this window and start it again with start_switch_play.'
          : 'Close this window and start it again with start_switch_play, which allows the camera.';
      } else if (this.mode === 'camera') {
        title = 'No game video yet';
        sub = this.needsPermission
          ? 'Camera access is not allowed for this window: close it and start it again with start_switch_play.'
          : 'In OBS, click Start Virtual Camera. This window reconnects by itself.';
      } else if (this.mode === 'replay') {
        title = 'Loading the recording…';
      } else {
        title = 'Waiting for the capture card…';
        sub = 'Check that the Switch is on and the capture card is plugged in.';
      }
    }
    // A blank feed is reported in the top bar and the bot card, never drawn over the picture: a dark
    // scene in the game must not get covered by a false alarm.
    this.msg.innerHTML = title ? `<div>${title}${sub ? `<span class="sub">${sub}</span>` : ''}</div>` : '';
    this.msg.classList.toggle('show', Boolean(title));
  }
}
