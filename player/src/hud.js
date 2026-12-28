export function createResourceHud({
  hudEl,
  toggleBtn,
  fields,
}) {
  let active = false;
  try {
    active = localStorage.getItem('upscale-hud-overlay') === '1';
  } catch {
    active = false;
  }

  let pollTimer = null;
  let lastPaintTs = 0;
  let smoothedFps = 0;
  let currentRes = '—';
  let currentLatency = 0;
  let currentMode = 'Original';
  let currentVramEstimate = null;
  let currentPrecision = '—';

  function applyVisibility() {
    hudEl.hidden = !active;
    toggleBtn.setAttribute('aria-pressed', String(active));
    toggleBtn.classList.toggle('active', active);
    if (active) {
      startPolling();
    } else {
      stopPolling();
    }
  }

  function renderLocalStats() {
    if (!active) return;
    fields.fps.textContent = smoothedFps > 0 ? `${smoothedFps.toFixed(1)} fps` : '0.0 fps';
    fields.latency.textContent = currentLatency > 0 ? `${currentLatency.toFixed(1)} ms` : '—';
    fields.res.textContent = currentRes;
    fields.mode.textContent = `${currentMode}${currentPrecision !== '—' ? ` (${currentPrecision})` : ''}`;

    const mem = performance?.memory;
    if (mem?.usedJSHeapSize) {
      fields.heap.textContent = `${(mem.usedJSHeapSize / (1024 ** 2)).toFixed(0)} MB JS`;
    } else {
      fields.heap.textContent = '';
    }
  }

  async function pollSystemTelemetry() {
    if (!active) return;
    try {
      const response = await fetch('/api/telemetry', { cache: 'no-store' });
      if (!response.ok) return;
      const data = await response.json();

      fields.cpu.textContent = typeof data.cpuPct === 'number'
        ? `${data.cpuPct.toFixed(1)}% (${data.cpuThreads}T)`
        : '—';

      if (typeof data.ramUsedGb === 'number' && typeof data.ramTotalGb === 'number') {
        fields.ram.textContent = `${data.ramUsedGb.toFixed(1)} / ${data.ramTotalGb.toFixed(1)} GB (${data.ramPct}%)`;
      } else {
        fields.ram.textContent = '—';
      }

      if (data.gpu) {
        const util = data.gpu.gpuUtilPct !== null ? `${data.gpu.gpuUtilPct}%` : '—';
        const vram = data.gpu.vramUsedMb !== null
          ? `${data.gpu.vramUsedMb}/${data.gpu.vramTotalMb} MB`
          : '—';
        const therm = [
          data.gpu.tempC !== null ? `${data.gpu.tempC}°C` : null,
          data.gpu.powerW !== null ? `${Math.round(data.gpu.powerW)}W` : null,
        ].filter(Boolean).join(' · ');
        fields.gpu.textContent = `${util} · ${vram}${therm ? ` · ${therm}` : ''}`;
      } else {
        fields.gpu.textContent = currentVramEstimate ? `~${currentVramEstimate} MB filter` : 'WebGPU';
      }

      if (data.render?.active) {
        fields.renderRow.hidden = false;
        fields.render.textContent = `${data.render.mode} · ${data.render.width}×${data.render.height} · ${data.render.fps} fps (${data.render.frames}f)`;
      } else {
        fields.renderRow.hidden = true;
      }
    } catch {
      /* Local telemetry endpoint unavailable; keep live WebGPU FPS/res metrics updating. */
    }
  }

  function startPolling() {
    renderLocalStats();
    pollSystemTelemetry();
    if (!pollTimer) {
      pollTimer = setInterval(pollSystemTelemetry, 1000);
    }
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  function toggle(force) {
    active = typeof force === 'boolean' ? force : !active;
    try {
      localStorage.setItem('upscale-hud-overlay', active ? '1' : '0');
    } catch { /* Ignore storage errors. */ }
    applyVisibility();
  }

  toggleBtn.addEventListener('click', () => toggle());
  applyVisibility();

  return {
    toggle,
    isActive: () => active,
    recordFrame({ srcWidth, srcHeight, outWidth, outHeight, latencyMs, modeLabel, precision, vramMb }) {
      const now = performance.now();
      if (lastPaintTs > 0) {
        const dt = now - lastPaintTs;
        if (dt > 0 && dt < 2000) {
          const inst = 1000 / dt;
          smoothedFps = smoothedFps ? 0.85 * smoothedFps + 0.15 * inst : inst;
        }
      }
      lastPaintTs = now;
      currentLatency = latencyMs || 0;
      currentMode = modeLabel || 'Original';
      currentPrecision = precision || '—';
      currentVramEstimate = vramMb || null;
      currentRes = outWidth && outHeight
        ? `${srcWidth}×${srcHeight} → ${outWidth}×${outHeight}`
        : (srcWidth ? `${srcWidth}×${srcHeight}` : '—');
      renderLocalStats();
    },
    resetPlayback(srcWidth, srcHeight, modeLabel = 'Original') {
      lastPaintTs = 0;
      smoothedFps = 0;
      currentLatency = 0;
      currentMode = modeLabel;
      currentPrecision = '—';
      currentVramEstimate = null;
      currentRes = srcWidth && srcHeight ? `${srcWidth}×${srcHeight}` : '—';
      renderLocalStats();
    },
    destroy() {
      stopPolling();
    },
  };
}
