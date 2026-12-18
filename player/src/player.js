import './style.css';

const byId = (id) => document.getElementById(id);
const video = byId('video');
const canvas = byId('output');
const stage = byId('stage');
const file = byId('file');
const enabled = byId('enabled');
const mode = byId('mode');
const resolution = byId('resolution');
const strength = byId('strength');
const denoise = byId('denoise');
const clarity = byId('clarity');
const vivid = byId('vivid');
const darken = byId('darken');
const thin = byId('thin');
const compare = byId('compare');
const split = byId('split');
const seek = byId('seek');
const play = byId('play');
const gpuState = byId('gpu-state');

let objectUrl;
let renderer;
let generation = 0;
let gpuAvailable = false;
let ready = false;
let movingSeek = false;
let busy = false;
let repaint = false;
let skipped = 0;
let processed = 0;
let latency = 0;
let lastStatUpdate = 0;
let lastFrameCheck = -Infinity;
let lastVideoCallback = -Infinity;
let lastPaintTime = -1;
let watchdog;
const preferences = [enabled, mode, resolution, strength, denoise, clarity, vivid, darken, thin, compare];

try {
  const saved = JSON.parse(localStorage.getItem('upscale-controls') || '{}');
  for (const control of preferences) {
    const value = saved?.[control.id];
    if (control.type === 'checkbox' && typeof value === 'boolean') control.checked = value;
    if (control instanceof HTMLSelectElement && [...control.options].some((option) => option.value === value)) control.value = value;
    if (control.type === 'range' && typeof value === 'string' && /^\d{1,3}$/.test(value)) control.value = value;
  }
} catch { /* Original settings are usable even if browser storage is unavailable. */ }

function savePreferences() {
  try {
    const values = Object.fromEntries(preferences.map((control) => [
      control.id, control.type === 'checkbox' ? control.checked : control.value,
    ]));
    localStorage.setItem('upscale-controls', JSON.stringify(values));
  } catch { /* Settings remain active for this session. */ }
}

for (const control of preferences) control.addEventListener('change', savePreferences);
byId('strength-value').value = `${strength.value}%`;

function status(message) {
  byId('status').textContent = message;
}

function updateOverlay() {
  const active = Boolean(renderer) && !canvas.hidden;
  byId('split-overlay').hidden = !(active && compare.checked);
  compare.disabled = !active;
  strength.disabled = !active;
  stage.style.setProperty('--split', `${split.value}%`);
}

function sizeOverlay() {
  if (!video.videoHeight) return;
  const aspect = video.videoWidth / video.videoHeight;
  const width = Math.min(stage.clientWidth, stage.clientHeight * aspect);
  const overlay = byId('split-overlay');
  overlay.style.inset = 'auto';
  overlay.style.width = `${width}px`;
  overlay.style.height = `${width / aspect}px`;
  overlay.style.left = `${(stage.clientWidth - width) / 2}px`;
  overlay.style.top = `${(stage.clientHeight - width / aspect) / 2}px`;
}

function stopFilter() {
  canvas.hidden = true;
  renderer?.destroy();
  renderer = undefined;
  busy = false;
  repaint = false;
  skipped = 0;
  processed = 0;
  latency = 0;
  lastStatUpdate = 0;
  lastFrameCheck = -Infinity;
  lastPaintTime = -1;
  delete canvas.dataset.frameTime;
  byId('output-size').textContent = '—';
  byId('gpu-time').textContent = '—';
  byId('processed').textContent = '—';
  byId('skipped').textContent = '—';
  updateOverlay();
}

function originalAfterError(error) {
  generation += 1;
  stopFilter();
  gpuState.textContent = 'Original playback';
  status(`Filter could not run. ${error.message || error}`);
}

const presentation = () => ({
  split: compare.checked ? Number(split.value) / 100 : 0,
  strength: Number(strength.value) / 100,
  darken: darken.checked,
  thin: thin.checked,
  clarity: clarity.checked,
  vivid: vivid.checked,
});

async function rebuild() {
  const revision = ++generation;
  stopFilter();
  if (!ready) return;
  if (!gpuAvailable || !enabled.checked) {
    gpuState.textContent = gpuAvailable ? 'Original playback' : 'WebGPU unavailable';
    status(gpuAvailable ? '' : 'Original playback is available. Enable WebGPU in a supported browser for filtering.');
    return;
  }
  let maxHeight = resolution.value === 'source2x' ? video.videoHeight * 2 : Number(resolution.value);
  if (resolution.value === '2160') {
    maxHeight = Math.min(maxHeight, Math.floor(3840 * video.videoHeight / video.videoWidth));
  }
  const settings = {
    mode: mode.value, maxHeight, denoise: denoise.checked,
    onError(error) {
      if (revision === generation) originalAfterError(error);
    },
  };
  gpuState.textContent = 'Starting filter';
  status('Loading GPU shaders…');
  let candidate;
  try {
    const { createGpuRenderer } = await import('./gpu.js');
    if (revision !== generation) return;
    candidate = await createGpuRenderer(canvas, video, settings);
    if (revision !== generation) {
      candidate.destroy();
      return;
    }
    renderer = candidate;
    candidate.lost.then((info) => {
      if (renderer === candidate && info.reason !== 'destroyed') {
        originalAfterError(new Error(info.message || 'The WebGPU device was lost.'));
      }
    });
    candidate.attach();
    paint();
  } catch (error) {
    if (revision === generation) originalAfterError(error);
  }
}

async function paint(fromVideo = false) {
  const active = renderer;
  if (!active || video.readyState < 2 || video.seeking) return;
  if (busy) {
    if (fromVideo && !video.paused && !canvas.hidden) skipped += 1;
    else if (!fromVideo) repaint = true;
    return;
  }
  busy = true;
  repaint = false;
  const started = performance.now();
  const mediaTime = video.currentTime;
  lastPaintTime = mediaTime;
  const starting = canvas.hidden;
  const verify = starting || started - lastFrameCheck >= 750;
  try {
    const frame = await active.draw(presentation(), { verify, starting });
    if (renderer !== active || !frame) return;
    await frame.done;
    if (renderer !== active) return;
    if (verify) lastFrameCheck = started;
    if (starting) {
      canvas.hidden = false;
      byId('output-size').textContent = `${active.output.width} × ${active.output.height}`;
      gpuState.textContent = 'GPU active';
      gpuState.title = active.adapter;
      status('');
      updateOverlay();
      sizeOverlay();
    }
    processed += 1;
    canvas.dataset.frameTime = String(mediaTime);
    const elapsed = performance.now() - started;
    latency = latency ? 0.85 * latency + 0.15 * elapsed : elapsed;
    if (performance.now() - lastStatUpdate > 250 || video.paused) {
      byId('gpu-time').textContent = `${latency.toFixed(1)} ms`;
      byId('processed').textContent = `${processed}`;
      byId('skipped').textContent = `${skipped}`;
      lastStatUpdate = performance.now();
    }
  } catch (error) {
    if (renderer === active) originalAfterError(error);
  } finally {
    if (renderer === active) {
      busy = false;
      if (repaint) paint();
    }
  }
}

function pictureLoop() {
  video.requestVideoFrameCallback((now) => {
    lastVideoCallback = now;
    paint(true);
    pictureLoop();
  });
}
if (video.requestVideoFrameCallback) pictureLoop();

function watchPicture(now) {
  if (video.paused || video.ended) return;
  if (!busy && now - lastVideoCallback > 150 && Math.abs(video.currentTime - lastPaintTime) >= 1 / 60) {
    paint(true);
  }
  watchdog = requestAnimationFrame(watchPicture);
}

function enableTransport(enabled) {
  for (const id of ['seek', 'play', 'mute', 'volume', 'fullscreen']) byId(id).disabled = !enabled;
}

function setFile(selection) {
  if (!selection) return;
  generation += 1;
  ready = false;
  stopFilter();
  enableTransport(false);
  video.pause();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(selection);
  byId('filename').textContent = selection.name;
  byId('source-info').textContent = '';
  byId('empty').hidden = true;
  video.src = objectUrl;
  status('Opening local video…');
}

function timestamp(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  const minutes = Math.floor(total / 60);
  return `${minutes}:${String(total % 60).padStart(2, '0')}`;
}

function timeline() {
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  seek.max = String(Math.max(0.01, duration));
  if (!movingSeek) seek.value = String(video.currentTime || 0);
  byId('clock').textContent = `${timestamp(video.currentTime)} / ${timestamp(duration)}`;
}

function togglePlay() {
  if (!ready) return;
  if (video.paused) video.play().catch((error) => status(`Playback could not start. ${error.message}`));
  else video.pause();
}

byId('open-file').addEventListener('click', () => file.click());
byId('empty-open').addEventListener('click', () => file.click());
file.addEventListener('change', () => {
  setFile(file.files[0]);
  file.value = '';
});
stage.addEventListener('dragover', (event) => {
  event.preventDefault();
  stage.classList.add('dragging');
});
stage.addEventListener('dragleave', () => stage.classList.remove('dragging'));
stage.addEventListener('drop', (event) => {
  event.preventDefault();
  stage.classList.remove('dragging');
  setFile(event.dataTransfer.files[0]);
});
video.addEventListener('loadeddata', () => {
  ready = true;
  enableTransport(true);
  byId('source-info').textContent = `${video.videoWidth} × ${video.videoHeight}`;
  stage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  sizeOverlay();
  timeline();
  rebuild();
});
video.addEventListener('resize', () => {
  if (!ready || !video.videoHeight) return;
  byId('source-info').textContent = `${video.videoWidth} × ${video.videoHeight}`;
  stage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  sizeOverlay();
  if (renderer && (renderer.inputSize.width !== video.videoWidth || renderer.inputSize.height !== video.videoHeight)) rebuild();
});
video.addEventListener('error', () => {
  generation += 1;
  ready = false;
  stopFilter();
  enableTransport(false);
  byId('empty').hidden = false;
  status('This video could not be opened. Try an MP4 or WebM file your browser supports.');
});
video.addEventListener('timeupdate', timeline);
video.addEventListener('durationchange', timeline);
video.addEventListener('seeked', () => {
  lastFrameCheck = -Infinity;
  paint();
});
video.addEventListener('play', () => {
  play.textContent = 'Pause';
  lastVideoCallback = performance.now();
  watchdog = requestAnimationFrame(watchPicture);
});
video.addEventListener('pause', () => {
  play.textContent = 'Play';
  cancelAnimationFrame(watchdog);
});
play.addEventListener('click', togglePlay);
video.addEventListener('click', togglePlay);
seek.addEventListener('input', () => {
  movingSeek = true;
  video.currentTime = Number(seek.value);
});
seek.addEventListener('change', () => { movingSeek = false; timeline(); });
byId('mute').addEventListener('click', () => { video.muted = !video.muted; });
byId('volume').addEventListener('input', (event) => {
  video.volume = Number(event.target.value);
  video.muted = false;
});
video.addEventListener('volumechange', () => {
  byId('mute').textContent = video.muted ? 'Unmute' : 'Mute';
  byId('mute').setAttribute('aria-pressed', String(video.muted));
  byId('volume').value = String(video.muted ? 0 : video.volume);
});
byId('fullscreen').addEventListener('click', () => {
  const operation = document.fullscreenElement ? document.exitFullscreen() : byId('viewer').requestFullscreen();
  operation.catch((error) => status(`Full screen is unavailable. ${error.message}`));
});
document.addEventListener('fullscreenchange', () => {
  byId('fullscreen').textContent = document.fullscreenElement ? 'Exit full screen' : 'Full screen';
  sizeOverlay();
});
new ResizeObserver(sizeOverlay).observe(stage);
document.addEventListener('keydown', (event) => {
  if (!ready || event.altKey || event.ctrlKey || event.metaKey || event.target.closest('button, input, select')) return;
  if (event.code === 'Space') {
    event.preventDefault();
    togglePlay();
  }
});
for (const control of [enabled, mode, resolution, denoise]) control.addEventListener('change', rebuild);
for (const control of [clarity, vivid, darken, thin]) control.addEventListener('change', () => paint());
compare.addEventListener('change', () => { updateOverlay(); paint(); });
split.addEventListener('input', () => { updateOverlay(); paint(); });
strength.addEventListener('input', () => {
  byId('strength-value').value = `${strength.value}%`;
  paint();
});
window.addEventListener('pagehide', () => {
  generation += 1;
  stopFilter();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
});

try {
  gpuAvailable = Boolean(await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' }));
} catch {
  gpuAvailable = false;
}
gpuState.textContent = gpuAvailable ? 'WebGPU ready' : 'WebGPU unavailable';
gpuState.classList.toggle('ready', gpuAvailable);
byId('filter-settings').disabled = !gpuAvailable;
updateOverlay();
if (ready) rebuild();
