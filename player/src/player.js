import './style.css';
import { createResourceHud } from './hud.js';
import { createMediaLibrary } from './library.js';

const byId = (id) => document.getElementById(id);
const video = byId('video');
const canvas = byId('output');
const stage = byId('stage');
const file = byId('file');
const folderInput = byId('folder-input');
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
const seekTip = byId('seek-tip');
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
let lastVideoCallback = -Infinity;
let lastPaintTime = -1;
let watchdog;
let currentModeLabel = 'Original';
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

const hud = createResourceHud({
  hudEl: byId('resource-hud'),
  toggleBtn: byId('hud-toggle'),
  fields: {
    fps: byId('hud-fps'),
    latency: byId('hud-latency'),
    res: byId('hud-res'),
    mode: byId('hud-mode'),
    cpu: byId('hud-cpu'),
    gpu: byId('hud-gpu'),
    ram: byId('hud-ram'),
    heap: byId('hud-heap'),
    renderRow: byId('hud-render-row'),
    render: byId('hud-render'),
  },
});

const library = createMediaLibrary({
  listEl: byId('media-list'),
  countEl: byId('library-count'),
  folderLabelEl: byId('folder-label'),
  searchEl: byId('library-search'),
  onSelect: (item) => loadLibraryItem(item),
});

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
  lastPaintTime = -1;
  delete canvas.dataset.frameTime;
  byId('output-size').textContent = '—';
  byId('gpu-time').textContent = '—';
  byId('vram-budget').textContent = '—';
  byId('processed').textContent = '—';
  byId('skipped').textContent = '—';
  hud.resetPlayback(video.videoWidth, video.videoHeight, 'Original');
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
  const selectedText = mode.options[mode.selectedIndex]?.textContent || mode.value;
  currentModeLabel = selectedText.split('·')[0].trim();
  const settings = {
    mode: mode.value,
    maxHeight,
    denoise: denoise.checked,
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
  // Verify pixel upload only on initial frame start to avoid 750ms readback stalls during playback.
  const verify = starting;
  try {
    const frame = await active.draw(presentation(), { verify, starting });
    if (renderer !== active || !frame) return;
    await frame.done;
    if (renderer !== active) return;
    if (starting) {
      canvas.hidden = false;
      byId('output-size').textContent = `${active.output.width} × ${active.output.height}`;
      byId('vram-budget').textContent = `${active.estimatedVramMb} MB (${active.precision})`;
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
    hud.recordFrame({
      srcWidth: video.videoWidth,
      srcHeight: video.videoHeight,
      outWidth: active.output.width,
      outHeight: active.output.height,
      latencyMs: latency,
      modeLabel: currentModeLabel,
      precision: active.precision,
      vramMb: active.estimatedVramMb,
    });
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

function enableTransport(state) {
  const ids = [
    'seek', 'play', 'stop', 'prev-media', 'next-media', 'skip-back', 'skip-fwd',
    'speed', 'loop-btn', 'snapshot', 'mute', 'volume', 'fullscreen',
  ];
  for (const id of ids) byId(id).disabled = !state;
  const hasMultiple = library.getCount() > 1;
  byId('prev-media').disabled = !state || !hasMultiple;
  byId('next-media').disabled = !state || !hasMultiple;
}

function loadLibraryItem(item, autoplay = true) {
  if (!item) return;
  generation += 1;
  ready = false;
  stopFilter();
  enableTransport(false);
  video.pause();
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = undefined;
  }
  let src;
  if (item.file) {
    objectUrl = URL.createObjectURL(item.file);
    src = objectUrl;
  } else {
    src = item.streamUrl;
  }
  byId('filename').textContent = item.name;
  byId('source-info').textContent = '';
  byId('empty').hidden = true;
  video.dataset.autoplay = autoplay ? '1' : '0';
  video.src = src;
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

function stopPlayback() {
  if (!ready) return;
  video.pause();
  video.currentTime = 0;
  timeline();
}

function saveSnapshot() {
  if (!ready) return;
  const sourceEl = !canvas.hidden ? canvas : video;
  const w = !canvas.hidden ? canvas.width : video.videoWidth;
  const h = !canvas.hidden ? canvas.height : video.videoHeight;
  if (!w || !h) return;
  const snap = document.createElement('canvas');
  snap.width = w;
  snap.height = h;
  const ctx = snap.getContext('2d');
  if (!ctx) return;
  ctx.drawImage(sourceEl, 0, 0, w, h);
  snap.toBlob((blob) => {
    if (!blob) return;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `${byId('filename').textContent.replace(/\.[^.]+$/, '')}_snap.png`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1500);
  }, 'image/png');
}

byId('open-file').addEventListener('click', () => file.click());
byId('empty-open').addEventListener('click', () => file.click());
file.addEventListener('change', async () => {
  if (file.files.length > 0) {
    await library.openLocalFiles(file.files);
  }
  file.value = '';
});

byId('open-folder').addEventListener('click', async () => {
  if (typeof window.showDirectoryPicker === 'function') {
    try {
      const handle = await window.showDirectoryPicker({ mode: 'read' });
      const loaded = await library.openDirectoryHandle(handle);
      if (!loaded) status('No video files found in the selected folder.');
      return;
    } catch (err) {
      if (err?.name === 'AbortError') return;
    }
  }
  folderInput.click();
});
folderInput.addEventListener('change', async () => {
  if (folderInput.files.length > 0) {
    await library.openLocalFiles(folderInput.files);
  }
  folderInput.value = '';
});
byId('refresh-library').addEventListener('click', () => library.loadFromServer());

byId('toggle-filters').addEventListener('click', () => {
  const layout = byId('app-layout');
  const panel = byId('settings-panel');
  const nextVisible = panel.hidden;
  panel.hidden = !nextVisible;
  layout.classList.toggle('filters-collapsed', !nextVisible);
  byId('toggle-filters').setAttribute('aria-pressed', String(nextVisible));
});

stage.addEventListener('dragover', (event) => {
  event.preventDefault();
  stage.classList.add('dragging');
});
stage.addEventListener('dragleave', () => stage.classList.remove('dragging'));
stage.addEventListener('drop', async (event) => {
  event.preventDefault();
  stage.classList.remove('dragging');
  if (event.dataTransfer.files.length > 0) {
    await library.openLocalFiles(event.dataTransfer.files);
  }
});

video.addEventListener('loadeddata', () => {
  ready = true;
  enableTransport(true);
  byId('source-info').textContent = `${video.videoWidth} × ${video.videoHeight}`;
  stage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  library.updateActiveMetadata(video.videoWidth, video.videoHeight, video.duration);
  sizeOverlay();
  timeline();
  rebuild();
  if (video.dataset.autoplay === '1' && !navigator.webdriver) {
    video.play().catch(() => {});
  }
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
  status('This video could not be opened. Try an MP4, MOV, or WebM file your browser supports.');
});
video.addEventListener('ended', () => {
  if (!video.loop && library.getCount() > 1) {
    library.next();
  }
});
video.addEventListener('timeupdate', timeline);
video.addEventListener('durationchange', timeline);
video.addEventListener('seeked', () => {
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
video.addEventListener('dblclick', () => {
  if (!ready) return;
  const op = document.fullscreenElement ? document.exitFullscreen() : byId('viewer').requestFullscreen();
  op.catch(() => {});
});
byId('stop').addEventListener('click', stopPlayback);
byId('prev-media').addEventListener('click', () => library.prev());
byId('next-media').addEventListener('click', () => library.next());
byId('skip-back').addEventListener('click', () => {
  if (ready) video.currentTime = Math.max(0, video.currentTime - 5);
});
byId('skip-fwd').addEventListener('click', () => {
  if (ready && Number.isFinite(video.duration)) {
    video.currentTime = Math.min(video.duration, video.currentTime + 5);
  }
});
byId('speed').addEventListener('change', (e) => {
  video.playbackRate = Number(e.target.value) || 1;
});
byId('loop-btn').addEventListener('click', () => {
  video.loop = !video.loop;
  byId('loop-btn').setAttribute('aria-pressed', String(video.loop));
});
byId('snapshot').addEventListener('click', saveSnapshot);

seek.addEventListener('input', () => {
  movingSeek = true;
  video.currentTime = Number(seek.value);
});
seek.addEventListener('change', () => { movingSeek = false; timeline(); });
seek.addEventListener('mousemove', (e) => {
  const max = Number(seek.max) || 0;
  if (!ready || max <= 0.05) return;
  const rect = seek.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  seekTip.hidden = false;
  seekTip.style.left = `${ratio * 100}%`;
  seekTip.textContent = timestamp(ratio * max);
});
seek.addEventListener('mouseleave', () => { seekTip.hidden = true; });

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
  if (event.altKey || event.ctrlKey || event.metaKey || event.target.closest('button, input, select')) return;
  if (event.code === 'KeyO') {
    event.preventDefault();
    hud.toggle();
    return;
  }
  if (!ready) return;
  if (event.code === 'Space') {
    event.preventDefault();
    togglePlay();
  } else if (event.code === 'ArrowLeft') {
    event.preventDefault();
    video.currentTime = Math.max(0, video.currentTime - 5);
  } else if (event.code === 'ArrowRight' && Number.isFinite(video.duration)) {
    event.preventDefault();
    video.currentTime = Math.min(video.duration, video.currentTime + 5);
  } else if (event.code === 'KeyM') {
    video.muted = !video.muted;
  } else if (event.code === 'KeyF') {
    const op = document.fullscreenElement ? document.exitFullscreen() : byId('viewer').requestFullscreen();
    op.catch(() => {});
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
  hud.destroy();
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

// Auto-populate workspace media folder on load so thumbnails appear on the left immediately.
library.loadFromServer();
if (ready) rebuild();
