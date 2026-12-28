function formatTime(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}:${String(secs).padStart(2, '0')}`;
}

export function createFilmstripTimeline({
  containerEl,
  rulerEl,
  framesEl,
  playheadEl,
  playheadLabelEl,
  onSeek,
}) {
  let generation = 0;
  let duration = 0;
  let dragging = false;

  const probeVideo = document.createElement('video');
  probeVideo.muted = true;
  probeVideo.playsInline = true;
  probeVideo.preload = 'metadata';

  const probeCanvas = document.createElement('canvas');
  probeCanvas.width = 160;
  probeCanvas.height = 90;
  const probeCtx = probeCanvas.getContext('2d', { alpha: false });

  function renderRuler(dur) {
    rulerEl.innerHTML = '';
    const ticks = 8;
    for (let i = 0; i <= ticks; i++) {
      const span = document.createElement('span');
      span.className = 'ruler-tick';
      span.textContent = formatTime((dur * i) / ticks);
      rulerEl.appendChild(span);
    }
  }

  function updatePlayhead(currentTime) {
    if (!Number.isFinite(duration) || duration <= 0) {
      playheadEl.style.left = '0%';
      playheadLabelEl.textContent = '0:00';
      return;
    }
    const pct = Math.max(0, Math.min(100, (currentTime / duration) * 100));
    playheadEl.style.left = `${pct}%`;
    playheadLabelEl.textContent = formatTime(currentTime);
    const cards = framesEl.querySelectorAll('.timeline-frame');
    if (cards.length > 0) {
      const activeIdx = Math.min(cards.length - 1, Math.floor((pct / 100) * cards.length));
      cards.forEach((card, idx) => card.classList.toggle('active', idx === activeIdx));
    }
  }

  function seekFromPointer(event) {
    if (!Number.isFinite(duration) || duration <= 0) return;
    const rect = framesEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    const target = ratio * duration;
    updatePlayhead(target);
    onSeek(target);
  }

  framesEl.addEventListener('pointerdown', (e) => {
    dragging = true;
    framesEl.setPointerCapture?.(e.pointerId);
    seekFromPointer(e);
  });
  framesEl.addEventListener('pointermove', (e) => {
    if (dragging) seekFromPointer(e);
  });
  framesEl.addEventListener('pointerup', () => { dragging = false; });
  framesEl.addEventListener('pointercancel', () => { dragging = false; });

  async function build(src, videoDuration) {
    const gen = ++generation;
    duration = Number.isFinite(videoDuration) && videoDuration > 0 ? videoDuration : 0;
    framesEl.innerHTML = '';
    renderRuler(duration);
    updatePlayhead(0);
    if (!src || duration <= 0 || !probeCtx) return;

    const count = 7;
    const slots = [];
    for (let i = 0; i < count; i++) {
      const slot = document.createElement('div');
      slot.className = `timeline-frame${i === 0 ? ' active' : ''}`;
      slots.push(slot);
      framesEl.appendChild(slot);
    }

    try {
      await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('timeout')), 4000);
        probeVideo.onerror = () => { clearTimeout(timer); reject(new Error('decode')); };
        probeVideo.onloadedmetadata = () => { clearTimeout(timer); resolve(); };
        probeVideo.src = src;
      });
      if (gen !== generation) return;

      for (let i = 0; i < count; i++) {
        if (gen !== generation) break;
        const targetTime = Math.min(duration - 0.05, (duration * (i + 0.5)) / count);
        await new Promise((resolve) => {
          const timer = setTimeout(resolve, 2500);
          probeVideo.onseeked = () => { clearTimeout(timer); resolve(); };
          probeVideo.currentTime = Math.max(0, targetTime);
        });
        if (gen !== generation) break;
        if (probeVideo.videoWidth && probeVideo.videoHeight) {
          probeCtx.fillStyle = '#0b0506';
          probeCtx.fillRect(0, 0, probeCanvas.width, probeCanvas.height);
          const aspect = probeVideo.videoWidth / probeVideo.videoHeight;
          let dw = probeCanvas.width;
          let dh = Math.round(dw / aspect);
          if (dh > probeCanvas.height) {
            dh = probeCanvas.height;
            dw = Math.round(dh * aspect);
          }
          probeCtx.drawImage(
            probeVideo,
            Math.floor((probeCanvas.width - dw) / 2),
            Math.floor((probeCanvas.height - dh) / 2),
            dw,
            dh,
          );
          const img = document.createElement('img');
          img.src = probeCanvas.toDataURL('image/jpeg', 0.72);
          img.alt = '';
          img.draggable = false;
          slots[i].appendChild(img);
        }
        await new Promise((r) => setTimeout(r, 15));
      }
    } catch {
      /* Leave subtle timeline placeholders if seeking fails. */
    } finally {
      probeVideo.removeAttribute('src');
      probeVideo.load();
    }
  }

  function clear() {
    generation += 1;
    duration = 0;
    framesEl.innerHTML = '';
    rulerEl.innerHTML = '';
    updatePlayhead(0);
  }

  return {
    build,
    clear,
    updatePlayhead,
    setVisible(visible) {
      containerEl.hidden = !visible;
    },
  };
}
