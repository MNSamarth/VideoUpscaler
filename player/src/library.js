const VIDEO_RE = /\.(mp4|mov|mkv|webm|avi|m4v|ts)$/i;

function formatDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) return '--:--';
  const total = Math.floor(seconds);
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  return hrs > 0
    ? `${hrs}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
    : `${mins}:${String(secs).padStart(2, '0')}`;
}

function formatSize(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '';
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

export function createMediaLibrary({
  listEl,
  countEl,
  folderLabelEl,
  searchEl,
  quickSelectEl,
  onSelect,
}) {
  let items = [];
  let activeId = null;
  let searchQuery = '';
  let thumbGeneration = 0;
  let thumbWorkerRunning = false;

  const thumbVideo = document.createElement('video');
  thumbVideo.muted = true;
  thumbVideo.playsInline = true;
  thumbVideo.preload = 'metadata';

  const thumbCanvas = document.createElement('canvas');
  thumbCanvas.width = 160;
  thumbCanvas.height = 90;
  const thumbCtx = thumbCanvas.getContext('2d', { alpha: false });

  function getVisibleItems() {
    if (!searchQuery) return items;
    const q = searchQuery.toLowerCase();
    return items.filter((item) => item.name.toLowerCase().includes(q));
  }

  function syncQuickSelect() {
    if (!quickSelectEl) return;
    quickSelectEl.innerHTML = '';
    if (items.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'No video loaded';
      quickSelectEl.appendChild(opt);
      quickSelectEl.disabled = true;
      return;
    }
    quickSelectEl.disabled = false;
    for (const item of items) {
      const opt = document.createElement('option');
      opt.value = item.id;
      opt.textContent = item.name;
      if (item.id === activeId) opt.selected = true;
      quickSelectEl.appendChild(opt);
    }
  }

  function renderList() {
    const visible = getVisibleItems();
    if (countEl) countEl.textContent = `${visible.length} ${visible.length === 1 ? 'video' : 'videos'}`;
    syncQuickSelect();
    listEl.innerHTML = '';

    if (visible.length === 0) {
      const empty = document.createElement('li');
      empty.className = 'media-empty';
      empty.textContent = items.length === 0
        ? 'Open a video or folder to browse local media.'
        : 'No videos match your filter.';
      listEl.appendChild(empty);
      return;
    }

    for (const item of visible) {
      const li = document.createElement('li');
      li.className = `media-item${item.id === activeId ? ' active' : ''}`;
      li.dataset.id = item.id;

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'media-card';
      btn.setAttribute('aria-current', item.id === activeId ? 'true' : 'false');
      btn.addEventListener('click', () => selectById(item.id));

      const thumbWrap = document.createElement('div');
      thumbWrap.className = 'media-thumb';
      if (item.thumb) {
        const img = document.createElement('img');
        img.src = item.thumb;
        img.alt = '';
        img.loading = 'lazy';
        thumbWrap.appendChild(img);
      } else {
        const placeholder = document.createElement('span');
        placeholder.className = 'media-thumb-placeholder';
        placeholder.textContent = '▶';
        thumbWrap.appendChild(placeholder);
      }
      if (item.durationText) {
        const dur = document.createElement('span');
        dur.className = 'media-duration';
        dur.textContent = item.durationText;
        thumbWrap.appendChild(dur);
      }

      const meta = document.createElement('div');
      meta.className = 'media-meta';
      const title = document.createElement('span');
      title.className = 'media-name';
      title.textContent = item.name;
      title.title = item.name;

      const sub = document.createElement('span');
      sub.className = 'media-sub';
      const parts = [];
      if (item.resolution) parts.push(item.resolution);
      if (item.sizeText) parts.push(item.sizeText);
      sub.textContent = parts.join(' · ') || 'Local video';

      meta.append(title, sub);
      btn.append(thumbWrap, meta);
      li.appendChild(btn);
      listEl.appendChild(li);
    }
  }

  function updateCardInDom(item) {
    const li = listEl.querySelector(`li[data-id="${CSS.escape(item.id)}"]`);
    if (!li) return;
    const thumbWrap = li.querySelector('.media-thumb');
    if (thumbWrap && item.thumb) {
      thumbWrap.innerHTML = '';
      const img = document.createElement('img');
      img.src = item.thumb;
      img.alt = '';
      thumbWrap.appendChild(img);
      if (item.durationText) {
        const dur = document.createElement('span');
        dur.className = 'media-duration';
        dur.textContent = item.durationText;
        thumbWrap.appendChild(dur);
      }
    }
    const sub = li.querySelector('.media-sub');
    if (sub) {
      const parts = [];
      if (item.resolution) parts.push(item.resolution);
      if (item.sizeText) parts.push(item.sizeText);
      sub.textContent = parts.join(' · ') || 'Local video';
    }
  }

  async function captureThumbnail(item, gen) {
    let tempUrl = null;
    try {
      const src = item.streamUrl || (tempUrl = URL.createObjectURL(item.file));
      await new Promise((resolve, reject) => {
        let settled = false;
        const finish = (fn) => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          thumbVideo.onloadeddata = null;
          thumbVideo.onseeked = null;
          thumbVideo.onerror = null;
          fn();
        };
        const timer = setTimeout(() => finish(() => reject(new Error('timeout'))), 3500);
        thumbVideo.onerror = () => finish(() => reject(new Error('decode error')));
        thumbVideo.onloadeddata = () => {
          if (gen !== thumbGeneration) {
            finish(resolve);
            return;
          }
          if (thumbVideo.videoWidth && thumbVideo.videoHeight) {
            item.resolution = `${thumbVideo.videoWidth}×${thumbVideo.videoHeight}`;
          }
          if (Number.isFinite(thumbVideo.duration)) {
            item.durationText = formatDuration(thumbVideo.duration);
          }
          const seekTarget = Number.isFinite(thumbVideo.duration) && thumbVideo.duration > 0.6
            ? Math.min(thumbVideo.duration * 0.18, 2.5)
            : 0;
          if (seekTarget > 0.05) {
            thumbVideo.onseeked = () => finish(resolve);
            thumbVideo.currentTime = seekTarget;
          } else {
            finish(resolve);
          }
        };
        thumbVideo.src = src;
      });

      if (gen === thumbGeneration && thumbCtx && thumbVideo.videoWidth && thumbVideo.videoHeight) {
        const aspect = thumbVideo.videoWidth / thumbVideo.videoHeight;
        let dw = thumbCanvas.width;
        let dh = Math.round(dw / aspect);
        if (dh > thumbCanvas.height) {
          dh = thumbCanvas.height;
          dw = Math.round(dh * aspect);
        }
        thumbCtx.fillStyle = '#0d0708';
        thumbCtx.fillRect(0, 0, thumbCanvas.width, thumbCanvas.height);
        thumbCtx.drawImage(
          thumbVideo,
          Math.floor((thumbCanvas.width - dw) / 2),
          Math.floor((thumbCanvas.height - dh) / 2),
          dw,
          dh,
        );
        item.thumb = thumbCanvas.toDataURL('image/jpeg', 0.78);
        updateCardInDom(item);
      }
    } catch {
      /* Leave placeholder icon if codec cannot decode a thumbnail. */
    } finally {
      thumbVideo.removeAttribute('src');
      thumbVideo.load();
      if (tempUrl) URL.revokeObjectURL(tempUrl);
    }
  }

  async function processThumbQueue(gen) {
    if (thumbWorkerRunning) return;
    thumbWorkerRunning = true;
    try {
      for (const item of items) {
        if (gen !== thumbGeneration) break;
        if (item.thumb) continue;
        await captureThumbnail(item, gen);
        // Yield briefly so active video playback stays silky smooth.
        await new Promise((r) => setTimeout(r, 30));
      }
    } finally {
      thumbWorkerRunning = false;
    }
  }

  function setItems(nextItems, folderTitle, selectId = null) {
    thumbGeneration += 1;
    items = nextItems;
    folderLabelEl.textContent = folderTitle || 'Local Folder';
    folderLabelEl.title = folderTitle || '';
    if (selectId) activeId = selectId;
    else if (!items.some((i) => i.id === activeId)) activeId = items[0]?.id ?? null;
    renderList();
    processThumbQueue(thumbGeneration);
  }

  function selectById(id) {
    const found = items.find((item) => item.id === id);
    if (!found) return null;
    activeId = found.id;
    renderList();
    onSelect(found);
    return found;
  }

  function step(delta) {
    if (items.length === 0) return null;
    const idx = items.findIndex((item) => item.id === activeId);
    const nextIdx = idx === -1 ? 0 : (idx + delta + items.length) % items.length;
    return selectById(items[nextIdx].id);
  }

  async function loadFromServer(dir = '', matchFile = null) {
    try {
      const params = new URLSearchParams();
      if (dir) params.set('dir', dir);
      if (matchFile) params.set('matchName', matchFile.name);
      const res = await fetch(`/api/media?${params.toString()}`);
      if (!res.ok) return false;
      const data = await res.json();
      if (!Array.isArray(data.files) || data.files.length === 0) return false;
      if (matchFile && !data.matched) return false;

      const mapped = data.files.map((f) => ({
        id: `srv:${f.path}`,
        name: f.name,
        sizeText: formatSize(f.size),
        streamUrl: f.streamUrl,
        file: null,
        thumb: null,
        resolution: '',
        durationText: '',
      }));
      const match = matchFile ? mapped.find((m) => m.name === matchFile.name) : null;
      setItems(mapped, data.directory, match?.id || activeId);
      return match || mapped[0];
    } catch {
      return false;
    }
  }

  async function openLocalFiles(fileList, folderTitle = 'Selected Videos') {
    const videos = [...fileList].filter((f) => VIDEO_RE.test(f.name) || f.type.startsWith('video/'));
    if (videos.length === 0) return null;

    if (videos.length === 1) {
      const single = videos[0];
      const serverMatch = await loadFromServer('', single);
      if (serverMatch) {
        // Play the exact chosen File object while showing its folder siblings.
        const exactItem = { ...serverMatch, file: single, streamUrl: null };
        const idx = items.findIndex((i) => i.id === serverMatch.id);
        if (idx >= 0) items[idx] = exactItem;
        activeId = exactItem.id;
        renderList();
        onSelect(exactItem);
        return exactItem;
      }
      const existing = items.find((i) => i.name === single.name && i.file?.size === single.size);
      if (existing) {
        return selectById(existing.id);
      }
      const added = {
        id: `file:${single.name}:${single.size}:${Date.now()}`,
        name: single.name,
        sizeText: formatSize(single.size),
        file: single,
        streamUrl: null,
        thumb: null,
        resolution: '',
        durationText: '',
      };
      setItems([added, ...items], folderLabelEl.textContent || folderTitle, added.id);
      onSelect(added);
      return added;
    }

    videos.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    const rel = videos[0].webkitRelativePath;
    const derivedFolder = rel && rel.includes('/') ? rel.split('/')[0] : folderTitle;
    const mapped = videos.map((f, idx) => ({
      id: `file:${f.name}:${f.size}:${idx}`,
      name: f.name,
      sizeText: formatSize(f.size),
      file: f,
      streamUrl: null,
      thumb: null,
      resolution: '',
      durationText: '',
    }));
    setItems(mapped, derivedFolder, mapped[0].id);
    onSelect(mapped[0]);
    return mapped[0];
  }

  async function openDirectoryHandle(dirHandle) {
    const files = [];
    for await (const entry of dirHandle.values()) {
      if (entry.kind === 'file' && VIDEO_RE.test(entry.name)) {
        files.push(await entry.getFile());
      }
    }
    if (files.length === 0) return false;
    await openLocalFiles(files, dirHandle.name);
    return true;
  }

  if (searchEl) {
    searchEl.addEventListener('input', () => {
      searchQuery = searchEl.value.trim();
      renderList();
    });
  }
  if (quickSelectEl) {
    quickSelectEl.addEventListener('change', () => {
      if (quickSelectEl.value) selectById(quickSelectEl.value);
    });
  }

  return {
    loadFromServer,
    openLocalFiles,
    openDirectoryHandle,
    next: () => step(1),
    prev: () => step(-1),
    getActive: () => items.find((i) => i.id === activeId) || null,
    getCount: () => items.length,
    updateActiveMetadata(width, height, duration) {
      const current = items.find((i) => i.id === activeId);
      if (!current) return;
      if (width && height) current.resolution = `${width}×${height}`;
      if (Number.isFinite(duration)) current.durationText = formatDuration(duration);
      updateCardInDom(current);
    },
  };
}
