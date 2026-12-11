const DATA = JSON.parse(document.getElementById('map-data').textContent);
const MASK = DATA.mask;
const BUILT_IN = DATA.dataset;
const FOREST_THRESHOLD = 0.5;
const PICK_RADIUS_PX = 3;
const MOBILE = window.matchMedia('(max-width: 640px)');
const EXAMPLE_CSV = [
  'x,y,score_MA,score_KU,score_KS,score_HB,score_LV,score_LM,score_MUU',
  '659025,6474025,0.71,0.12,0.09,0.02,0.03,0.02,0.01',
  '659075,6474025,0.22,0.58,0.11,0.03,0.03,0.02,0.01',
  '659125,6474025,0.05,0.07,0.69,0.08,0.06,0.03,0.02',
].join('\n');

const forest = MASK ? new ForestShare(MASK.share) : null;
const forestReady = forest ? forest.load() : Promise.resolve();

const map = L.map('map').setView([58.65, 25.0], 7);
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}', {
  maxZoom: 16, attribution: 'Tiles &copy; Esri',
}).addTo(map);
L.tileLayer('https://tiles.maaamet.ee/tm/tms/1.0.0/hallkaart@GMC/{z}/{x}/{y}.png', {
  tms: true, minZoom: 6, maxZoom: 18, attribution: 'Base map &copy; Maa- ja Ruumiamet',
}).addTo(map);

const view = { opacity: 0.75, fadeUncertain: true };
const levels = DATA.levels.map((level, i) => {
  const name = `grid${i}`;
  const pane = map.createPane(name);
  pane.style.zIndex = 400 + i;
  pane.style.opacity = 0;
  pane.style.transition = 'opacity .6s ease';
  return { ...level, pane, renderer: L.canvas({ pane: name }), layer: null };
});
let active = null;
let dataset = null;
let maskLayer = null;
const ui = {};

const sizeLabel = cell => (cell >= 1000 ? `${cell / 1000} km` : `${cell} m`);
const plural = (n, word) => `${n.toLocaleString('en')} ${word}${n === 1 ? '' : 's'}`;

function topClass(probs) {
  return probs.reduce((best, v, i) => (v > probs[best] ? i : best), 0);
}

function cellStyle(probs) {
  const k = topClass(probs);
  const alpha = view.fadeUncertain ? view.opacity * Math.min(1, 0.35 + probs[k]) : view.opacity;
  return { color: SPECIES[k].color, fillColor: SPECIES[k].color, weight: 0.5, opacity: alpha, fillOpacity: alpha };
}

function popupHtml([ix, iy, n, probs], cell) {
  const k = topClass(probs);
  const share = forest ? forest.ofCell(ix, iy, cell) : null;
  const rows = SPECIES
    .map((s, i) => ({ s, v: probs[i] }))
    .sort((a, b) => b.v - a.v)
    .map(({ s, v }) => `<tr><td><div class="row">${Trees.icon(s.code, 0.75)}<span>${s.name}</span></div></td>` +
      `<td>${Math.round(v * 100)}%</td><td><span class="bar" style="width:${v * 80}px;background:${s.color}"></span></td></tr>`)
    .join('');
  const forestLine = share === null ? '' : `<br>forest: ${Math.round(share * 100)}% of the cell (ESA WorldCover 2021)`;
  return `<div class="popup">
    <div class="popup-head">${Trees.icon(SPECIES[k].code, MOBILE.matches ? 1 : 2)}<div><b>${SPECIES[k].name}</b> (${Math.round(probs[k] * 100)}%)</div></div>
    <div class="muted">${plural(n, dataset.unit)} in this ${sizeLabel(cell)} cell${forestLine}</div>
    <details class="popup-species"${MOBILE.matches ? '' : ' open'}><summary>all species</summary><table>${rows}</table></details>
  </div>`;
}

function buildLayer(level, rows) {
  const group = L.featureGroup();
  level.index = new Map();
  for (const row of rows) {
    const polygon = L.polygon(cellRing(row[0], row[1], level.cell), { ...cellStyle(row[3]), renderer: level.renderer, interactive: false });
    polygon.row = row;
    level.index.set(`${row[0]},${row[1]}`, row);
    group.addLayer(polygon);
  }
  return group;
}

function metresPerPixel() {
  const size = map.getSize();
  const [a, b] = [[0, size.y / 2], [size.x, size.y / 2]].map(point => {
    const { lat, lng } = map.containerPointToLatLng(point);
    return LEST97.fromLatLng(lat, lng);
  });
  return Math.hypot(b[0] - a[0], b[1] - a[1]) / size.x;
}

function cellNear(latlng) {
  if (!active) return null;
  const { cell, index } = active;
  const [x, y] = LEST97.fromLatLng(latlng.lat, latlng.lng);
  const ix = Math.floor(x / cell), iy = Math.floor(y / cell);
  const exact = index.get(`${ix},${iy}`);
  if (exact) return exact;
  const radius = PICK_RADIUS_PX * metresPerPixel();
  const reach = Math.ceil(radius / cell);
  let best = null, bestDistance = radius;
  for (let dx = -reach; dx <= reach; dx++) {
    for (let dy = -reach; dy <= reach; dy++) {
      const row = index.get(`${ix + dx},${iy + dy}`);
      if (!row) continue;
      const cx = Math.min(Math.max(x, row[0] * cell), (row[0] + 1) * cell);
      const cy = Math.min(Math.max(y, row[1] * cell), (row[1] + 1) * cell);
      const distance = Math.hypot(x - cx, y - cy);
      if (distance < bestDistance) { best = row; bestDistance = distance; }
    }
  }
  return best;
}

const highlight = L.polygon([], { color: '#111', weight: 2, fill: false, interactive: false, pane: 'highlight' });

function showHighlight(row) {
  if (!row) {
    map.removeLayer(highlight);
    map.getContainer().style.cursor = '';
    return;
  }
  highlight.setLatLngs(cellRing(row[0], row[1], active.cell));
  highlight.addTo(map);
  map.getContainer().style.cursor = 'pointer';
}

function openCell(row) {
  const cell = active.cell;
  const centre = LEST97.toLatLng((row[0] + 0.5) * cell, (row[1] + 0.5) * cell);
  L.popup({ maxWidth: 320 }).setLatLng(centre).setContent(popupHtml(row, cell)).openOn(map);
}

function enablePicking() {
  map.createPane('highlight').style.zIndex = 450;
  map.on('mousemove', e => showHighlight(cellNear(e.latlng)));
  map.on('mouseout zoomstart', () => showHighlight(null));
  map.on('click', e => {
    const row = cellNear(e.latlng);
    if (row) openCell(row);
  });
}

function restyle() {
  levels.forEach(level => level.layer && level.layer.eachLayer(p => p.setStyle(cellStyle(p.row[3]))));
}

function showLevel() {
  const zoom = map.getZoom();
  const next = levels.filter(level => zoom >= level.minZoom).pop() || levels[0];
  if (next === active) return;
  if (active) {
    const old = active, oldLayer = active.layer;
    old.pane.style.opacity = 0;
    setTimeout(() => { if (active !== old || old.layer !== oldLayer) map.removeLayer(oldLayer); }, 650);
  }
  active = next;
  active.layer.addTo(map);
  void active.pane.offsetWidth;
  active.pane.style.opacity = 1;
  updateInfo();
}

function showDataset(next) {
  dataset = next;
  for (const level of levels) {
    if (level.layer) map.removeLayer(level.layer);
    level.layer = buildLayer(level, next.cells[level.cell] || []);
    level.pane.style.opacity = 0;
  }
  active = null;
  showLevel();
  ui.label.textContent = next.label;
  ui.reset.hidden = next === BUILT_IN;
}

function updateInfo() {
  ui.info.textContent = `${sizeLabel(active.cell)} grid, ${plural(active.layer.getLayers().length, 'cell')} · ${plural(dataset.count, dataset.unit)}`;
}

function setStatus(text, isError = false) {
  ui.status.textContent = text;
  ui.status.classList.toggle('error', isError);
}

function fitToPoints(points) {
  const xs = points.map(p => p.x), ys = points.map(p => p.y);
  const corners = [[Math.min(...xs), Math.min(...ys)], [Math.max(...xs), Math.max(...ys)]];
  map.fitBounds(corners.map(([x, y]) => LEST97.toLatLng(x, y)), { padding: [40, 40], maxZoom: 12 });
}

async function loadFile(file) {
  setStatus(`reading ${file.name}…`);
  try {
    const { points, skipped, scores } = PredictionCsv.parse(await file.text());
    await forestReady;
    const onlyForest = forest && ui.onlyForest.checked;
    const kept = onlyForest ? points.filter(p => (forest.at(p.x, p.y) ?? 0) >= FOREST_THRESHOLD) : points;
    if (!kept.length) throw new Error('no points are inside the forest mask, try unticking "keep only points in forest"');
    const cells = Object.fromEntries(levels.map(level => [level.cell, aggregateCells(kept, level.cell, SPECIES.length)]));
    showDataset({ label: file.name, unit: 'point', count: kept.length, cells });
    fitToPoints(kept);
    const notes = [
      skipped && `${skipped.toLocaleString('en')} rows skipped`,
      points.length - kept.length && `${(points.length - kept.length).toLocaleString('en')} outside forest dropped`,
      !scores && 'predicted class only, no probabilities',
    ].filter(Boolean);
    setStatus(`${plural(kept.length, 'point')} loaded${notes.length ? `, ${notes.join(', ')}` : ''}`);
  } catch (err) {
    setStatus(`could not load ${file.name}: ${err.message}`, true);
  }
}

function toggleMask(on) {
  if (!maskLayer) {
    maskLayer = L.imageOverlay(MASK.overlay.image, MASK.overlay.bounds, { pane: 'mask', opacity: 0.45, attribution: MASK.attribution });
  }
  if (on) maskLayer.addTo(map);
  else map.removeLayer(maskLayer);
}

function panelHtml() {
  const species = SPECIES.map(s => `<div class="row">${Trees.icon(s.code)}<span>${s.name}</span></div>`).join('');
  const maskControls = MASK ? `
    <label><input id="mask" type="checkbox"> show forest mask</label>
    <div class="muted indent">source: <a href="${MASK.source.url}" target="_blank">${MASK.source.name}</a>, 10 m, class "tree cover",
      <a href="${MASK.source.licenseUrl}" target="_blank">${MASK.source.license}</a>${MASK.border ? `,
      clipped to the Estonian border from <a href="${MASK.border.url}" target="_blank">${MASK.border.name}</a>,
      <a href="${MASK.border.licenseUrl}" target="_blank">${MASK.border.license}</a>` : ''}</div>` : '';
  const forestFilter = MASK ? '<label><input id="only-forest" type="checkbox" checked> keep only points in forest</label>' : '';
  return `
    <button class="panel-head" id="panel-toggle" type="button">
      <h3>Predicted dominant species</h3><span class="chevron"></span>
    </button>
    <div class="panel-body">
    <div class="species">${species}</div>
    <hr>
    <label>Opacity <input id="opacity" type="range" min="0" max="100" value="${view.opacity * 100}"></label>
    <label><input id="fade" type="checkbox" checked> fade low confidence</label>
    ${maskControls}
    <hr>
    <div class="source">Showing: <b id="dataset-label"></b></div>
    <div class="muted" id="dataset-info"></div>
    <div class="buttons">
      <button class="primary" id="upload">Load your predictions</button>
      <button id="reset" hidden>Back to our model</button>
    </div>
    <input id="file" type="file" accept=".csv,.tsv,.txt" hidden>
    ${forestFilter}
    <div class="muted status" id="status"></div>
    <details>
      <summary>CSV format</summary>
      <ul class="muted">
        <li>one row per pixel or point, comma, semicolon or tab separated</li>
        <li>coordinates: <code>x</code>, <code>y</code> in L-EST97 (EPSG:3301) or <code>lon</code>, <code>lat</code></li>
        <li>prediction: probabilities <code>score_MA</code> … <code>score_MUU</code>, or one column <code>predicted</code> with the class</li>
        <li>classes: ${SPECIES.map(s => `<code>${s.code}</code> ${s.name.toLowerCase()}`).join(', ')}</li>
        <li>optional weight: <code>n_pixels</code> or <code>weight</code></li>
        <li>the file is read in your browser and never uploaded anywhere</li>
      </ul>
      <a id="example" class="muted" href="#">download an example file</a>
    </details>
    </div>`;
}

function addPanel() {
  const panel = L.control({ position: 'bottomright' });
  panel.onAdd = () => {
    const div = L.DomUtil.create('div', 'panel');
    div.innerHTML = panelHtml();
    div.classList.toggle('collapsed', MOBILE.matches);
    ui.panel = div;
    L.DomEvent.disableClickPropagation(div);
    L.DomEvent.disableScrollPropagation(div);
    return div;
  };
  panel.addTo(map);
  const $ = id => document.getElementById(id);
  $('panel-toggle').addEventListener('click', () => ui.panel.classList.toggle('collapsed'));
  map.on('popupopen', () => { if (MOBILE.matches) ui.panel.classList.add('collapsed'); });
  Object.assign(ui, {
    label: $('dataset-label'), info: $('dataset-info'), status: $('status'), reset: $('reset'),
    file: $('file'), onlyForest: $('only-forest'),
  });
  $('opacity').addEventListener('input', e => { view.opacity = e.target.value / 100; restyle(); });
  $('fade').addEventListener('change', e => { view.fadeUncertain = e.target.checked; restyle(); });
  if (MASK) $('mask').addEventListener('change', e => toggleMask(e.target.checked));
  $('upload').addEventListener('click', () => ui.file.click());
  ui.file.addEventListener('change', () => { if (ui.file.files[0]) loadFile(ui.file.files[0]); ui.file.value = ''; });
  ui.reset.addEventListener('click', () => { showDataset(BUILT_IN); setStatus(''); });
  $('example').addEventListener('click', e => {
    e.preventDefault();
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([EXAMPLE_CSV], { type: 'text/csv' }));
    link.download = 'species_predictions_example.csv';
    link.click();
    URL.revokeObjectURL(link.href);
  });
}

function enableDrop() {
  const hint = document.getElementById('drop-hint');
  let depth = 0;
  const hasFiles = e => [...(e.dataTransfer?.types || [])].includes('Files');
  window.addEventListener('dragenter', e => { if (hasFiles(e)) { depth += 1; hint.hidden = false; } });
  window.addEventListener('dragleave', () => { depth = Math.max(0, depth - 1); if (!depth) hint.hidden = true; });
  window.addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener('drop', e => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    hint.hidden = true;
    if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]);
  });
}

if (MASK) map.createPane('mask').style.zIndex = 350;
addPanel();
enableDrop();
showDataset(BUILT_IN);
enablePicking();
map.on('zoomend', showLevel);
