'use strict';

const get = id => document.getElementById(id);
const player = get('player');
const sourceRoot = '../F1_NEURALSVB_FOUR_SONGS_2026-11-21_v001/audio/';
const takes = new Map(NASAL_TAKES.map(take => [take.id, take]));
const songs = NASAL_TAKES.filter(take => take.side === 'thin');
const versions = [
  {side: 'thin', track: 'original', text: '薄音原音'},
  {side: 'thin', track: 'svb', text: '薄音 SVB'},
  {side: 'normal', track: 'original', text: '正常原音'},
  {side: 'normal', track: 'svb', text: '正常 SVB'}
];
const grades = {strong: '选区明显', mild: '选区轻微', 'whole-mild': '整段轻微'};
const storageKey = 'voice-trans/neural-svb/four-songs/nasal-slices/v001';
const ranges = new Map();
const plots = {original: get('wave-original'), svb: get('wave-svb')};
const limit = (x, lo, hi) => Math.max(lo, Math.min(x, hi));
let take;
let track;
let view;
let zoomed = false;
let looping = false;
let pending = null;
let tick = 0;
let marks = readMarks();

function makeButton(text, action) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = text;
  button.addEventListener('click', action);
  return button;
}

const songButtons = songs.map(song => {
  const button = makeButton(song.song, () => selectTrack(song, 'svb'));
  get('songs').append(button);
  return button;
});
const trackButtons = versions.map(version => {
  const button = makeButton(version.text, () => selectTrack(takes.get(`${take.song_id}_${version.side}`), version.track));
  get('tracks').append(button);
  return button;
});

function readMarks() {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) || '[]');
    return saved.filter(mark => {
      const t = takes.get(mark.take);
      return t && (mark.track === 'original' || mark.track === 'svb') && t[mark.track].sha256 === mark.hash
        && Object.hasOwn(grades, mark.grade) && typeof mark.note === 'string'
        && Number.isInteger(mark.start) && Number.isInteger(mark.end)
        && 0 <= mark.start && mark.start < mark.end && mark.end <= t.frames;
    });
  } catch {
    return [];
  }
}

function tell(text) {
  get('status').textContent = text;
}

function seconds(frame, item = take) {
  return (frame / item.rate).toFixed(3);
}

function range() {
  return ranges.get(take.id);
}

function cursor() {
  return pending ? pending.frame : limit(Math.round((player.currentTime || 0) * take.rate), 0, take.frames);
}

function seek(frame) {
  const target = limit(frame, 0, take.frames);
  if (pending) pending.frame = target;
  else if (player.readyState >= 1) player.currentTime = Math.min(target / take.rate, player.duration);
  paintCursor();
}

function playAudio() {
  player.play().catch(error => {
    if (error.name !== 'AbortError') tell('这个版本暂时无法播放，可以再点一次播放。');
  });
}

function selectTrack(nextTake, nextTrack, saved) {
  const sameTake = nextTake.id === take?.id;
  const sameTrack = sameTake && nextTrack === track;
  const frame = saved?.start ?? (sameTake ? cursor() : 0);
  const resume = Boolean(saved || (sameTake && (!player.paused || pending?.autoplay)));
  if (!sameTake) zoomed = false;
  if (saved || !sameTake) looping = Boolean(saved);
  take = nextTake;
  track = nextTrack;
  if (saved) ranges.set(take.id, {start: saved.start, end: saved.end});
  if (!ranges.has(take.id)) ranges.set(take.id, {start: 0, end: Math.min(take.frames, Math.round(1.2 * take.rate))});
  songButtons.forEach((button, index) => button.setAttribute('aria-pressed', String(songs[index].song_id === take.song_id)));
  trackButtons.forEach((button, index) => {
    const item = versions[index];
    button.setAttribute('aria-pressed', String(item.side === take.side && item.track === track));
  });
  get('clip-title').textContent = `《${take.song}》 · ${take.side === 'thin' ? '薄音' : '正常'}`;
  get('take-length').textContent = `全长 ${seconds(take.frames)} 秒`;
  if (sameTrack) {
    seek(frame);
  } else {
    player.pause();
    const url = new URL(sourceRoot + take[track].file, location.href).href;
    pending = {url, frame, autoplay: resume};
    player.src = url;
    player.load();
  }
  updateView(true);
  if (resume) playAudio();
}

function updateView(force = false) {
  const {start, end} = range();
  if (!zoomed) {
    view = {start: 0, end: take.frames};
  } else if (force || start < view.start || end > view.end) {
    const width = Math.min(take.frames, Math.max(end - start + take.rate, take.rate * 1.5));
    const left = limit(Math.round((start + end - width) / 2), 0, take.frames - width);
    view = {start: left, end: left + width};
  }
  get('zoom').textContent = zoomed ? '返回全览' : '放大选区';
  for (const edge of ['start', 'end']) {
    const slider = get(`${edge}-range`);
    slider.min = view.start;
    slider.max = view.end;
    slider.value = range()[edge];
    slider.setAttribute('aria-valuetext', `${seconds(range()[edge])} 秒`);
    const input = get(`${edge}-time`);
    input.max = take.frames / take.rate;
    input.value = seconds(range()[edge]);
  }
  get('selection-length').textContent = `${seconds(end - start)} 秒`;
  get('ruler').replaceChildren(...Array.from({length: 5}, (_, index) => {
    const span = document.createElement('span');
    span.textContent = `${((view.start + (view.end - view.start) * index / 4) / take.rate).toFixed(2)}s`;
    return span;
  }));
  paintWaves();
  keepInSelection();
  paintCursor();
  updateTransport();
}

function setBoundary(edge, requested) {
  if (!Number.isFinite(requested)) {
    updateView();
    return;
  }
  const current = range();
  const frame = limit(Math.round(requested), 0, take.frames);
  const minimum = Math.round(take.rate / 100);
  if (edge === 'start') current.start = Math.min(frame, current.end - minimum);
  else current.end = Math.max(frame, current.start + minimum);
  updateView();
}

function xOf(frame, width) {
  return (frame - view.start) * width / (view.end - view.start);
}

function paintWaves() {
  if (!view) return;
  const {start, end} = range();
  const scale = Math.max(100, ...take.original.peaks.map(Math.abs), ...take.svb.peaks.map(Math.abs));
  for (const [type, canvas] of Object.entries(plots)) {
    const box = canvas.getBoundingClientRect();
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(box.width * dpr));
    canvas.height = Math.max(1, Math.round(box.height * dpr));
    const {width, height} = canvas;
    const ctx = canvas.getContext('2d');
    const left = limit(xOf(start, width), 0, width);
    const right = limit(xOf(end, width), 0, width);
    ctx.fillStyle = '#cde2d4';
    ctx.fillRect(left, 0, right - left, height);
    ctx.strokeStyle = '#9eb3a9';
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.stroke();
    ctx.strokeStyle = type === 'svb' ? '#275e49' : '#566b85';
    ctx.beginPath();
    const peaks = take[type].peaks;
    const first = Math.floor(view.start / take.block);
    const last = Math.min(peaks.length / 2, Math.ceil(view.end / take.block));
    for (let bin = first; bin < last; bin++) {
      const x = xOf((bin + .5) * take.block, width);
      ctx.moveTo(x, height * (.5 - .44 * peaks[2 * bin + 1] / scale));
      ctx.lineTo(x, height * (.5 - .44 * peaks[2 * bin] / scale));
    }
    ctx.stroke();
    ctx.fillStyle = '#267252';
    ctx.fillRect(left, 0, 2 * dpr, height);
    ctx.fillRect(Math.max(left, right - 2 * dpr), 0, 2 * dpr, height);
  }
}

function paintCursor() {
  if (!view) return;
  const frame = cursor();
  for (const node of document.querySelectorAll('.cursor')) {
    node.hidden = frame < view.start || frame > view.end;
    node.style.left = `${limit(xOf(frame, 100), 0, 99.9)}%`;
  }
  get('cursor-time').textContent = `播放点 ${seconds(frame)}s`;
}

function keepInSelection() {
  if (!looping || pending || player.paused || player.seeking) return;
  const {start, end} = range();
  const frame = cursor();
  if (frame >= end || frame < start - Math.round(.015 * take.rate)) seek(start);
}

function playbackFrame() {
  tick = 0;
  keepInSelection();
  paintCursor();
  if (!player.paused) tick = requestAnimationFrame(playbackFrame);
}

function updateTransport() {
  get('play-selection').textContent = !player.paused && looping ? '暂停循环' : '循环听选区';
  get('play-full').textContent = !player.paused && !looping ? '暂停全段' : '试听全段';
}

player.addEventListener('loadedmetadata', () => {
  if (!pending || player.currentSrc !== pending.url) return;
  const frame = pending.frame;
  pending = null;
  seek(frame);
});
player.addEventListener('play', () => {
  if (!tick) tick = requestAnimationFrame(playbackFrame);
  updateTransport();
});
player.addEventListener('pause', updateTransport);
player.addEventListener('timeupdate', paintCursor);
player.addEventListener('ended', () => {
  if (!looping) return;
  seek(range().start);
  playAudio();
});
player.addEventListener('error', () => tell('音频未能加载，请从原实验目录打开切片页。'));

get('play-selection').addEventListener('click', () => {
  if (looping && !player.paused) {
    player.pause();
    return;
  }
  looping = true;
  seek(range().start);
  playAudio();
});
get('play-full').addEventListener('click', () => {
  if (!looping && !player.paused) {
    player.pause();
    return;
  }
  looping = false;
  seek(0);
  playAudio();
});
get('zoom').addEventListener('click', () => {
  zoomed = !zoomed;
  updateView(true);
});
get('whole').addEventListener('click', () => {
  ranges.set(take.id, {start: 0, end: take.frames});
  zoomed = false;
  updateView(true);
});

for (const [type, canvas] of Object.entries(plots)) {
  canvas.addEventListener('pointerdown', event => {
    const box = canvas.getBoundingClientRect();
    const frame = Math.round(view.start + (view.end - view.start) * (event.clientX - box.left) / box.width);
    if (type !== track) selectTrack(take, type);
    if (frame < range().start || frame >= range().end) looping = false;
    seek(frame);
    updateTransport();
  });
}

for (const row of document.querySelectorAll('.boundary')) {
  const edge = row.dataset.edge;
  const slider = get(`${edge}-range`);
  const input = get(`${edge}-time`);
  const nudge = amount => setBoundary(edge, range()[edge] + Math.round(amount * take.rate / 100));
  slider.addEventListener('input', () => setBoundary(edge, slider.valueAsNumber));
  slider.addEventListener('keydown', event => {
    const delta = {ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1}[event.key];
    if (!delta) return;
    event.preventDefault();
    nudge(delta);
  });
  input.addEventListener('change', () => setBoundary(edge, input.valueAsNumber * take.rate));
  for (const button of row.querySelectorAll('[data-step]')) {
    button.addEventListener('click', () => nudge(Number(button.dataset.step)));
  }
  row.querySelector('[data-cursor]').addEventListener('click', () => setBoundary(edge, cursor()));
}

function saveMarks() {
  get('report').hidden = true;
  renderMarks();
  try {
    localStorage.setItem(storageKey, JSON.stringify(marks));
    return true;
  } catch {
    tell('浏览器无法留存标注。离开页面前请先复制。');
    return false;
  }
}

function describe(mark) {
  const item = takes.get(mark.take);
  const label = versions.find(version => version.side === item.side && version.track === mark.track).text;
  return `《${item.song}》 ${label} · ${seconds(mark.start, item)}–${seconds(mark.end, item)}s · ${grades[mark.grade]}`;
}

function renderMarks() {
  get('mark-count').textContent = `${marks.length} 条`;
  get('empty').hidden = marks.length > 0;
  get('copy').disabled = marks.length === 0;
  get('marks').replaceChildren(...marks.map(mark => {
    const row = document.createElement('li');
    const content = document.createElement('div');
    const title = document.createElement('strong');
    title.textContent = describe(mark);
    const note = document.createElement('p');
    note.textContent = mark.note;
    content.append(title, note);
    const actions = document.createElement('div');
    actions.className = 'mark-actions';
    actions.append(makeButton('定位试听', () => selectTrack(takes.get(mark.take), mark.track, mark)));
    actions.append(makeButton('移除', () => {
      marks = marks.filter(item => item !== mark);
      if (saveMarks()) tell('已移除这条标注。');
    }));
    row.append(content, actions);
    return row;
  }));
}

for (const button of document.querySelectorAll('[data-mark]')) {
  button.addEventListener('click', () => {
    const grade = button.dataset.mark;
    const {start, end} = grade === 'whole-mild' ? {start: 0, end: take.frames} : range();
    const note = get('note').value.trim();
    const mark = {take: take.id, track, hash: take[track].sha256, start, end, grade, note};
    const duplicate = marks.findIndex(item => item.take === mark.take && item.track === track
      && item.start === start && item.end === end && item.grade === grade);
    if (duplicate === -1) marks.push(mark);
    else marks[duplicate] = mark;
    get('note').value = '';
    if (saveMarks()) tell(`已记录${grades[grade]}，共 ${marks.length} 条。`);
  });
}

get('copy').addEventListener('click', async () => {
  const report = get('report');
  const lines = marks.flatMap(mark => {
    const t = takes.get(mark.take);
    const details = `文件 ${t[mark.track].file} | ${t.rate} Hz | 样本 [${mark.start}, ${mark.end})`;
    return [describe(mark), details, ...(mark.note ? [mark.note] : [])];
  });
  report.value = ['NeuralSVB 鼻音切片标注 v001', ...lines].join('\n');
  report.hidden = false;
  try {
    await navigator.clipboard.writeText(report.value);
    tell('已复制切片标注。');
  } catch {
    report.focus();
    report.select();
    tell('已选中切片标注，按 Ctrl+C 复制。');
  }
});

new ResizeObserver(paintWaves).observe(get('wave-original').parentElement);
selectTrack(songs[0], 'svb');
renderMarks();
