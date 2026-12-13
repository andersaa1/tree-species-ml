const MASK = DATA.mask;
const PICK_RADIUS_PX = 3;
const STAND_BUCKET = 1000;
const MOBILE = window.matchMedia('(max-width: 760px)');
const ESTONIA = [[57.5, 21.75], [59.7, 28.2]];
const IMAGERY_OPACITY = 0.35;
const SPLIT_COLUMNS = [0, 1, 2];

const N = DATA.stands.length;
const S = {
  rings: new Array(N), id: new Array(N), target: new Int8Array(N), age: new Array(N), area: new Float32Array(N),
  split: new Uint8Array(N), subregion: new Uint8Array(N), purity: new Array(N), dev: new Int8Array(N), code: new Array(N),
  pixels: new Array(N), ndvi: new Array(N), x: new Float64Array(N), y: new Float64Array(N), local: null, box: null,
};
DATA.stands.forEach(([rings, meta, ndvi, x, y], i) => {
  S.rings[i] = rings;
  [S.id[i], S.target[i], S.age[i], S.area[i], S.split[i], S.subregion[i], S.purity[i], S.dev[i], S.code[i], S.pixels[i]] = meta;
  S.ndvi[i] = ndvi;
  S.x[i] = x;
  S.y[i] = y;
});
DATA.stands = null;

const DATA_FACETS = makeFacets(S, DATA);
let FACETS = DATA_FACETS;
let FACET = {};
const state = { colour: 'species', measure: 'count', filters: new Map(), opacity: 0.8, fade: true, tab: 'data', registerOpen: false, lens: { data: 'species', models: 'check' } };
const pass = new Uint8Array(N);
const selection = { stands: 0, area: 0 };
const whole = { stands: N, area: S.area.reduce((sum, v) => sum + v, 0) };

const forest = MASK ? new ForestShare(MASK.share) : null;
if (forest) forest.load();

const fmt = v => Math.round(v).toLocaleString('en');
const plural = (count, word) => `${fmt(count)} ${word}${Math.round(count) === 1 ? '' : 's'}`;
const sizeLabel = cell => (cell >= 1000 ? `${cell / 1000} km` : `${cell} m`);
const weight = i => (state.measure === 'area' ? S.area[i] : 1);
const unit = () => (state.measure === 'area' ? 'ha' : 'stands');
const colourFacet = () => FACET[state.colour];
const share = (part, total) => (total ? `${part / total >= 0.1 || part === 0 ? Math.round(part / total * 100) : Math.round(part / total * 1000) / 10}%` : '');

const ADDED_FACETS = SESSION.source === 'added' ? sessionFacets() : [];

function setFacets() {
  FACETS = [...DATA_FACETS, ...ADDED_FACETS, ...modelFacets()];
  FACET = Object.fromEntries(FACETS.map(f => [f.key, f]));
  for (const key of [...state.filters.keys()]) if (!FACET[key]) state.filters.delete(key);
  for (const tab of ['data', 'models']) if (!FACET[state.lens[tab]]) state.lens[tab] = tab === 'models' && FACET.check ? 'check' : 'species';
  if (!FACET[state.colour]) state.colour = state.lens[state.tab];
}

function recompute() {
  const active = FACETS.filter(f => state.filters.get(f.key)?.size).map(f => [f, state.filters.get(f.key)]);
  for (const f of FACETS) f.counts = new Float64Array(f.categories.length);
  selection.stands = 0;
  selection.area = 0;
  for (let i = 0; i < N; i++) {
    let failed = null, fails = 0;
    for (const [f, chosen] of active) {
      if (chosen.has(f.of[i])) continue;
      fails += 1;
      failed = f;
      if (fails > 1) break;
    }
    pass[i] = fails === 0 ? 1 : 0;
    if (fails > 1) continue;
    const w = weight(i);
    if (fails === 1) {
      if (failed.of[i] !== NONE) failed.counts[failed.of[i]] += w;
      continue;
    }
    selection.stands += 1;
    selection.area += S.area[i];
    for (const f of FACETS) if (f.of[i] !== NONE) f.counts[f.of[i]] += w;
  }
}

function cellLook(facet, counts) {
  if (facet.cell) return facet.cell(counts);
  let total = 0, top = -1, weighted = 0;
  for (let k = 0; k < counts.length; k++) {
    if (facet.categories[k].quiet) continue;
    total += counts[k];
    weighted += counts[k] * k;
    if (counts[k] > 0 && (top < 0 || counts[k] > counts[top])) top = k;
  }
  if (!total) return { color: QUIET, strength: 0.15, quiet: true };
  if (facet.kind === 'ordered') return { color: facet.categories[Math.round(weighted / total)].color, strength: 1 };
  return { color: facet.categories[top].color, strength: counts[top] / total };
}

const map = L.map('map', { zoomSnap: 0.25 });
if (SESSION.view) {
  map.setView(SESSION.view.center, SESSION.view.zoom);
} else if (SESSION.source === 'added' && SESSION.stands && N) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < N; i++) {
    x0 = Math.min(x0, S.x[i]);
    y0 = Math.min(y0, S.y[i]);
    x1 = Math.max(x1, S.x[i]);
    y1 = Math.max(y1, S.y[i]);
  }
  map.fitBounds([LEST97.toLatLng(x0, y0), LEST97.toLatLng(x1, y1)], { padding: [30, 30] });
} else {
  map.fitBounds(ESTONIA, { padding: [10, 10] });
}
const BACKGROUNDS = {
  map: {
    label: 'map',
    layers: () => [
      L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}', {
        maxZoom: 16, attribution: 'Tiles &copy; Esri',
      }),
      L.tileLayer('https://tiles.maaamet.ee/tm/tms/1.0.0/hallkaart@GMC/{z}/{x}/{y}.png', {
        tms: true, minZoom: 6, maxZoom: 18, attribution: 'Base map &copy; Maa- ja Ruumiamet',
      }),
    ],
  },
  satellite: {
    label: 'Sentinel-2',
    title: 'Cloud-free Sentinel-2 mosaic of 2024, 10 m pixels: about what the models see',
    imagery: true,
    layers: () => [
      L.tileLayer('https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2024_3857/default/g/{z}/{y}/{x}.jpg', {
        maxZoom: 18, maxNativeZoom: 15,
        attribution: '<a href="https://s2maps.eu" target="_blank">Sentinel-2 cloudless 2024</a> by EOX IT Services GmbH '
          + '(contains modified Copernicus Sentinel data 2024), <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank">CC BY-NC-SA 4.0</a>',
      }),
    ],
  },
};
let background = null;
let maskLayer = null;
const ui = {};

const levels = DATA.levels.map((level, i) => {
  const name = `grid${i}`;
  const pane = map.createPane(name);
  pane.style.zIndex = 400 + i;
  pane.style.opacity = 0;
  pane.style.transition = 'opacity .6s ease';
  return { ...level, paneName: name, pane, renderer: L.canvas({ pane: name }), layer: null, cells: null, drawn: null };
});
let active = null;
let standIndex = null;
let ringsReady = !DATA.geometry;
let ringsAsked = false;
let disposed = false;

function setBackground(name) {
  const next = BACKGROUNDS[name];
  if (!next || next === background) return;
  const wasImagery = Boolean(background && background.imagery);
  if (background) background.group.remove();
  if (!next.group) next.group = L.layerGroup(next.layers());
  next.group.addTo(map);
  background = next;
  if (Boolean(next.imagery) !== wasImagery && ui.opacity) {
    state.opacity = next.imagery ? Math.min(state.opacity, IMAGERY_OPACITY) : Math.max(state.opacity, 0.8);
    ui.opacity.value = state.opacity * 100;
    restyle();
  }
}

function fillStyle(color, strength, quiet) {
  if (quiet) return { color, fillColor: color, weight: 0.5, opacity: 0.4 * state.opacity, fillOpacity: 0.15 * state.opacity };
  const alpha = state.opacity * strength;
  if (background && background.imagery) return { color, fillColor: color, weight: 1.5, opacity: 0.95, fillOpacity: alpha };
  return { color, fillColor: color, weight: 0.5, opacity: alpha, fillOpacity: alpha };
}

function cellStyle(cell) {
  const facet = colourFacet();
  const look = cellLook(facet, cell.counts);
  const fades = state.fade && facet.kind === 'nominal' && !facet.cell;
  return fillStyle(look.color, fades ? Math.min(1, 0.35 + look.strength) : 1, look.quiet);
}

function standStyle(i) {
  const facet = colourFacet();
  const category = facet.categories[facet.of[i]];
  if (!category) return fillStyle(QUIET, 1, true);
  return fillStyle(category.color, 1, category.quiet);
}

const cellKey = (ix, iy) => ix * 100000 + iy;

function gridCells(level) {
  if (level.cells) return level.cells;
  const facet = colourFacet();
  const size = level.cell, count = facet.categories.length;
  const cells = new Map();
  for (let i = 0; i < N; i++) {
    if (!pass[i]) continue;
    const ix = Math.floor(S.x[i] / size), iy = Math.floor(S.y[i] / size);
    const key = cellKey(ix, iy);
    let cell = cells.get(key);
    if (!cell) cells.set(key, (cell = { ix, iy, stands: 0, area: 0, counts: new Float32Array(count) }));
    cell.stands += 1;
    cell.area += S.area[i];
    if (facet.of[i] !== NONE) cell.counts[facet.of[i]] += weight(i);
  }
  level.cells = cells;
  return cells;
}

function requestGeometry() {
  if (ringsReady || ringsAsked) return;
  ringsAsked = true;
  loadGeometry(DATA.geometry).then(rings => {
    if (disposed) return;
    if (rings.length !== N) throw new Error('the stand outlines file does not match this page, reload the page');
    S.rings = rings;
    ringsReady = true;
    setStatus(SESSION.status, SESSION.failed);
    showLevel();
  }).catch(err => {
    if (disposed) return;
    ringsAsked = false;
    setStatus(err.message, true);
  });
}

function ensureGeometry() {
  if (standIndex) return;
  S.local = new Array(N);
  S.box = new Array(N);
  standIndex = new Map();
  for (let i = 0; i < N; i++) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    S.local[i] = S.rings[i].map(flat => {
      const ring = [];
      let x = 0, y = 0;
      for (let k = 0; k < flat.length; k += 2) {
        x += flat[k];
        y += flat[k + 1];
        ring.push([x, y]);
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
      return ring;
    });
    S.box[i] = [x0, y0, x1, y1];
    for (let bx = Math.floor(x0 / STAND_BUCKET); bx <= Math.floor(x1 / STAND_BUCKET); bx++) {
      for (let by = Math.floor(y0 / STAND_BUCKET); by <= Math.floor(y1 / STAND_BUCKET); by++) {
        const key = cellKey(bx, by);
        if (!standIndex.has(key)) standIndex.set(key, []);
        standIndex.get(key).push(i);
      }
    }
  }
  S.rings = null;
}

const standLatLngs = i => S.local[i].map(ring => ring.map(([x, y]) => LEST97.toLatLng(x, y)));

function insideStand(i, x, y) {
  let hit = false;
  for (const ring of S.local[i]) {
    for (let a = 0, b = ring.length - 1; a < ring.length; b = a++) {
      const [xa, ya] = ring[a], [xb, yb] = ring[b];
      if ((ya > y) !== (yb > y) && x < (xb - xa) * (y - ya) / (yb - ya) + xa) hit = !hit;
    }
  }
  return hit;
}

function buildLayer(level) {
  const group = L.featureGroup();
  if (level.stands) {
    ensureGeometry();
    level.drawn = new Uint8Array(N);
    return group;
  }
  for (const cell of gridCells(level).values()) {
    const polygon = L.polygon(cellRing(cell.ix, cell.iy, level.cell), { ...cellStyle(cell), renderer: level.renderer, interactive: false });
    polygon.cell = cell;
    group.addLayer(polygon);
  }
  return group;
}

function drawVisibleStands(level) {
  const b = map.getBounds().pad(0.2);
  const corners = [b.getSouthWest(), b.getNorthWest(), b.getNorthEast(), b.getSouthEast()].map(p => LEST97.fromLatLng(p.lat, p.lng));
  const [x0, x1] = [Math.min(...corners.map(c => c[0])), Math.max(...corners.map(c => c[0]))];
  const [y0, y1] = [Math.min(...corners.map(c => c[1])), Math.max(...corners.map(c => c[1]))];
  for (let bx = Math.floor(x0 / STAND_BUCKET); bx <= Math.floor(x1 / STAND_BUCKET); bx++) {
    for (let by = Math.floor(y0 / STAND_BUCKET); by <= Math.floor(y1 / STAND_BUCKET); by++) {
      for (const i of standIndex.get(cellKey(bx, by)) || []) {
        if (level.drawn[i] || !pass[i]) continue;
        level.drawn[i] = 1;
        const polygon = L.polygon(standLatLngs(i), { ...standStyle(i), renderer: level.renderer, interactive: false });
        polygon.stand = i;
        level.layer.addLayer(polygon);
      }
    }
  }
}

function showLevel() {
  const zoom = map.getZoom();
  let next = levels.filter(level => zoom >= level.minZoom).pop() || levels[0];
  if (!ringsReady) {
    const finest = levels[levels.length - 1];
    if (finest.stands && zoom >= finest.minZoom - 2) requestGeometry();
    if (next.stands) {
      if (ringsAsked) setStatus('loading stand outlines…');
      next = levels.filter(level => !level.stands && zoom >= level.minZoom).pop() || levels[0];
    }
  }
  if (next === active) return;
  if (active) {
    const old = active, oldLayer = active.layer;
    old.pane.style.opacity = 0;
    setTimeout(() => { if (active !== old && old.layer === oldLayer) map.removeLayer(oldLayer); }, 650);
  }
  active = next;
  if (!active.layer) active.layer = buildLayer(active);
  active.layer.addTo(map);
  if (active.stands) drawVisibleStands(active);
  void active.pane.offsetWidth;
  active.pane.style.opacity = 1;
  updateScale();
}

function redraw() {
  for (const level of levels) {
    if (level.layer) map.removeLayer(level.layer);
    level.layer = null;
    level.cells = null;
  }
  active = null;
  map.closePopup();
  showLevel();
}

function restyle() {
  for (const level of levels) {
    if (level.layer) level.layer.eachLayer(p => p.setStyle(p.cell ? cellStyle(p.cell) : standStyle(p.stand)));
  }
}

function metresPerPixel() {
  const size = map.getSize();
  const [a, b] = [[0, size.y / 2], [size.x, size.y / 2]].map(point => {
    const { lat, lng } = map.containerPointToLatLng(point);
    return LEST97.fromLatLng(lat, lng);
  });
  return Math.hypot(b[0] - a[0], b[1] - a[1]) / size.x;
}

function standAt(x, y) {
  const near = standIndex.get(cellKey(Math.floor(x / STAND_BUCKET), Math.floor(y / STAND_BUCKET))) || [];
  const i = near.find(k => pass[k] && insideStand(k, x, y));
  return i === undefined ? -1 : i;
}

function cellAt(x, y) {
  const size = active.cell, cells = active.cells;
  const ix = Math.floor(x / size), iy = Math.floor(y / size);
  const exact = cells.get(cellKey(ix, iy));
  if (exact) return exact;
  const radius = PICK_RADIUS_PX * metresPerPixel();
  const reach = Math.ceil(radius / size);
  let best = null, bestDistance = radius;
  for (let dx = -reach; dx <= reach; dx++) {
    for (let dy = -reach; dy <= reach; dy++) {
      const cell = cells.get(cellKey(ix + dx, iy + dy));
      if (!cell) continue;
      const cx = Math.min(Math.max(x, cell.ix * size), (cell.ix + 1) * size);
      const cy = Math.min(Math.max(y, cell.iy * size), (cell.iy + 1) * size);
      const distance = Math.hypot(x - cx, y - cy);
      if (distance < bestDistance) { best = cell; bestDistance = distance; }
    }
  }
  return best;
}

function decodeNdvi(text) {
  const points = [];
  for (let i = 0; i + 1 < text.length; i += 2) {
    points.push([(text.charCodeAt(i) - 40) * 2, (text.charCodeAt(i + 1) - 40) / 100 - 0.2]);
  }
  return points;
}

const MONTHS = ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'];

function ndviChart(i) {
  const series = decodeNdvi(S.ndvi[i]);
  if (series.length < 2) return '';
  const W = 250, H = 92, left = 24, bottom = 14, top = 6;
  const [d0, d1] = [60, 335];
  const px = d => left + (Math.min(Math.max(d, d0), d1) - d0) / (d1 - d0) * (W - left - 4);
  const py = v => top + (1 - Math.min(Math.max(v, 0), 1)) * (H - top - bottom);
  const line = pts => pts.map(([d, v]) => `${px(d).toFixed(1)},${py(v).toFixed(1)}`).join(' ');
  const typical = DATA.ndviTypical || [];
  const refs = [...new Set([S.target[i], modelState.a?.top?.[i] ?? -1])].filter(k => k >= 0 && typical[k] && typical[k].length > 1);
  const refLines = refs.map(k => `<polyline points="${line(typical[k])}" fill="none" stroke="${SPECIES[k].color}" stroke-width="1.5" stroke-dasharray="4 3"/>`).join('');
  const months = MONTHS.map((m, k) => {
    const d = Date.UTC(2025, k, 15) / 864e5 - Date.UTC(2025, 0, 1) / 864e5 + 1;
    return d < d0 || d > d1 ? '' : `<text x="${px(d)}" y="${H - 3}" text-anchor="middle">${m}</text>`;
  }).join('');
  const grid = [0, 0.5, 1].map(v => `<line x1="${left}" x2="${W - 4}" y1="${py(v)}" y2="${py(v)}" stroke="#eee"/><text x="${left - 4}" y="${py(v) + 3}" text-anchor="end">${v}</text>`).join('');
  const dots = series.map(([d, v]) => `<circle cx="${px(d).toFixed(1)}" cy="${py(v).toFixed(1)}" r="2"/>`).join('');
  const legend = refs.map(k => `<span><i style="border-color:${SPECIES[k].color}"></i>typical ${SPECIES[k].name.toLowerCase()}</span>`).join('');
  return `<div class="ndvi"><div class="ndvi-title">Greenness (NDVI) through 2025</div>
    <svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">${grid}${months}${refLines}
      <polyline points="${line(series)}" fill="none" stroke="#222" stroke-width="1.5"/><g fill="#222">${dots}</g></svg>
    <div class="ndvi-legend"><span><i class="solid"></i>this stand</span>${legend}</div></div>`;
}

const INVENTED_TAG = '<span class="invented" title="Made-up value: the real ones of the forest register are not public">invented</span>';

function standPopup(i) {
  const made = DATA.invented ? ` ${INVENTED_TAG}` : '';
  const species = SPECIES[S.target[i]];
  const split = SPLITS[S.split[i]];
  const dev = DEV_CLASSES[S.dev[i]];
  const raw = S.code[i] && species && S.code[i] !== species.code ? ` (${OTHER_SPECIES[S.code[i]] || S.code[i]})` : '';
  const facts = [
    ['age', S.age[i] === null ? null : plural(S.age[i], 'year') + made],
    ['area', `${S.area[i].toFixed(2)} ha`],
    ['purity', S.purity[i] === null ? null : `${S.purity[i]}% ${species ? species.name.toLowerCase() : ''}${made}`],
    ['stage', dev ? dev[1] + made : null],
    ['subregion', S.subregion[i] || null],
    ['pixels', DATA.hasPixels ? (S.pixels[i] === null ? 'none, the stand was dropped' : fmt(S.pixels[i])) : null],
    ['stand id', S.id[i]],
  ].filter(([, value]) => value !== null).map(([name, value]) => `<tr><td class="muted">${name}</td><td>${value}</td></tr>`).join('');
  return `<div class="popup">
    <div class="popup-head">${species ? Trees.icon(species.code, MOBILE.matches ? 1 : 2) : ''}<div><b>${species ? species.name : 'Unknown'}</b>${raw}
      <div class="muted">forest register</div></div></div>
    <div class="split-tag" style="border-color:${split.color}"><b>${split.label}</b>: ${split.note}</div>
    <table class="facts">${facts}</table>
    ${modelBlock(i)}
    ${S.ndvi[i] ? ndviChart(i) : ''}
  </div>`;
}

function cellPopup(cell, size) {
  const facet = colourFacet();
  let total = 0;
  for (const v of cell.counts) total += v;
  const present = facet.categories.map((category, k) => ({ category, v: cell.counts[k] })).filter(r => r.v > 0)
    .sort((a, b) => (facet.kind === 'ordered' ? 0 : b.v - a.v));
  const rows = present.map(({ category, v }) => `<tr><td><div class="row">${category.code ? Trees.icon(category.code, 0.75) : `<i class="swatch" style="background:${category.color}"></i>`}<span>${category.label}</span></div></td>
      <td>${fmt(v)}</td><td><span class="bar" style="width:${v / total * 80}px;background:${category.color}"></span></td></tr>`).join('');
  const lead = present.filter(r => r.category.code).sort((a, b) => b.v - a.v)[0];
  const tree = lead ? Trees.icon(lead.category.code, MOBILE.matches ? 1 : 2) : '';
  const leadLine = lead ? `<b>${lead.category.label}</b> (${Math.round(lead.v / total * 100)}%)<br>` : '';
  const forestShare = forest ? forest.ofCell(cell.ix, cell.iy, size) : null;
  const forestLine = forestShare === null ? '' : `<div class="muted">forest: ${Math.round(forestShare * 100)}% of the cell (ESA WorldCover 2021)</div>`;
  return `<div class="popup">
    <div class="popup-head">${tree}<div>${leadLine}${lead ? `${plural(cell.stands, 'stand')}` : `<b>${plural(cell.stands, 'stand')}</b>`} · ${fmt(cell.area)} ha</div></div>
    <div class="muted">in this ${sizeLabel(size)} cell, ${facet.label.toLowerCase()} in ${unit()}</div>
    <table class="facts">${rows}</table>${forestLine}
  </div>`;
}

function pick(latlng) {
  if (!active) return null;
  const [x, y] = LEST97.fromLatLng(latlng.lat, latlng.lng);
  if (active.stands) {
    const i = standAt(x, y);
    return i < 0 ? null : { outline: standLatLngs(i), popup: () => standPopup(i) };
  }
  const cell = cellAt(x, y);
  return cell && {
    outline: cellRing(cell.ix, cell.iy, active.cell),
    popup: () => cellPopup(cell, active.cell),
    centre: LEST97.toLatLng((cell.ix + 0.5) * active.cell, (cell.iy + 0.5) * active.cell),
  };
}

const highlight = L.polygon([], { color: '#111', weight: 2, fill: false, interactive: false, pane: 'highlight' });
const selected = L.polygon([], { color: '#111', weight: 3, dashArray: '6 4', fill: false, interactive: false, pane: 'highlight' });

function showHighlight(target) {
  if (!target) {
    map.removeLayer(highlight);
    map.getContainer().style.cursor = '';
    return;
  }
  highlight.setLatLngs(target.outline);
  highlight.addTo(map);
  map.getContainer().style.cursor = 'pointer';
}

function enablePicking() {
  map.createPane('highlight').style.zIndex = 450;
  map.on('mousemove', e => showHighlight(pick(e.latlng)));
  map.on('mouseout zoomstart', () => showHighlight(null));
  map.on('popupclose', () => map.removeLayer(selected));
  map.on('click', e => {
    const target = pick(e.latlng);
    if (target) L.popup({ maxWidth: 320 }).setLatLng(target.centre || e.latlng).setContent(target.popup()).openOn(map);
  });
}

function toggleMask(on) {
  if (!maskLayer) {
    maskLayer = L.imageOverlay(MASK.overlay.image, MASK.overlay.bounds, { pane: 'mask', opacity: 0.45, attribution: MASK.attribution });
  }
  if (on) maskLayer.addTo(map);
  else map.removeLayer(maskLayer);
}

function facetHtml(facet) {
  const chosen = state.filters.get(facet.key);
  const painted = facet.key === state.colour;
  let total = 0, most = 0;
  for (const v of facet.counts) {
    total += v;
    if (v > most) most = v;
  }
  const rows = facet.categories.map((category, k) => {
    if (!facet.everSeen[k]) return '';
    const v = facet.counts[k];
    const off = chosen && chosen.size && !chosen.has(k);
    const mark = category.code ? Trees.icon(category.code, 0.5)
      : `<i class="swatch" style="background:${painted ? category.color : '#c9d3c9'}"></i>`;
    return `<button type="button" class="bar-row${off ? ' off' : ''}${chosen && chosen.has(k) ? ' on' : ''}" data-facet="${facet.key}" data-category="${k}">
      ${mark}<span class="bar-label">${category.label}</span>
      <span class="track"><span class="fill" style="width:${most ? v / most * 100 : 0}%;background:${painted ? category.color : '#9db89d'}"></span></span>
      <span class="num">${fmt(v)}</span><span class="pct">${share(v, total)}</span></button>`;
  }).join('');
  return `<section class="facet${painted ? ' painted' : ''}">
    <header><span class="facet-name">${facet.label}${facet.invented ? INVENTED_TAG : ''}</span>
      ${chosen && chosen.size ? `<button type="button" class="link" data-clear="${facet.key}">clear</button>` : ''}
      <button type="button" class="paint" data-paint="${facet.key}" title="Colour the map by ${facet.label.toLowerCase()}">${painted ? 'on the map' : 'show on map'}</button></header>
    <div class="muted">${facet.invented ? 'made-up numbers, the real ones of the forest register are not public' : facet.hint}</div>
    ${rows}
  </section>`;
}

function splitTableHtml() {
  const rowsOf = state.colour === 'split' ? FACET.species : colourFacet();
  const columns = SPLIT_COLUMNS.filter(k => FACET.split.everSeen[k]);
  const sums = rowsOf.categories.map(() => new Float64Array(SPLITS.length));
  const totals = new Float64Array(SPLITS.length);
  for (let i = 0; i < N; i++) {
    if (!pass[i] || rowsOf.of[i] === NONE) continue;
    sums[rowsOf.of[i]][S.split[i]] += weight(i);
    totals[S.split[i]] += weight(i);
  }
  const body = rowsOf.categories.map((category, k) => {
    if (!rowsOf.everSeen[k]) return '';
    const cells = columns.map(c => {
      const part = totals[c] ? sums[k][c] / totals[c] : 0;
      return `<td style="background:rgba(46,125,50,${(part * 0.7).toFixed(3)})" title="${fmt(sums[k][c])} ${unit()}">${share(sums[k][c], totals[c])}</td>`;
    }).join('');
    return `<tr><th>${category.label}</th>${cells}</tr>`;
  }).join('');
  return `<section class="facet">
    <header><span class="facet-name">${rowsOf.label} within each split</span></header>
    <div class="muted">share of the ${unit()} of a split, the three columns should look alike</div>
    <table class="split-table"><tr><th></th>${columns.map(c => `<th>${SPLITS[c].label}</th>`).join('')}</tr>
      ${body}<tr class="sum"><th>${unit()}</th>${columns.map(c => `<td>${fmt(totals[c])}</td>`).join('')}</tr></table>
  </section>`;
}

function renderSummary() {
  const filtered = selection.stands !== whole.stands;
  ui.totals.innerHTML = `<b>${fmt(selection.stands)}</b> stands · <b>${fmt(selection.area)}</b> ha`
    + (filtered ? `<span class="muted"> · ${share(selection.stands, whole.stands)} of ${fmt(whole.stands)}</span>` : '');
  ui.reset.hidden = !filtered && ![...state.filters.values()].some(set => set.size);
  ui.filters.innerHTML = filterChips();
  ui.tabs.querySelectorAll('[data-tab]').forEach(tab => tab.classList.toggle('on', tab.dataset.tab === state.tab));
  ui.source.innerHTML = sourceChips();
  ui.runCount.textContent = RUNS.length || '';
  ui.body.innerHTML = state.tab === 'models' ? modelsHtml() : dataHtml();
}

function dataHtml() {
  const register = DATA_FACETS.map(facetHtml).join('') + splitTableHtml();
  if (SESSION.source !== 'added' || SESSION.stands || SESSION.subregions.length || (!ADDED_FACETS.length && !RUNS.length)) {
    return ADDED_FACETS.map(facetHtml).join('') + register;
  }
  const added = ADDED_FACETS.length ? ADDED_FACETS.map(facetHtml).join('')
    : '<div class="muted">The uploaded files have only predictions, see the Models tab.</div>';
  return `${added}<details class="facet register-facets"${state.registerOpen ? ' open' : ''}><summary>Filter by the forest register</summary>${register}</details>`;
}

function filterChips() {
  return FACETS.filter(f => state.filters.get(f.key)?.size).map(f => {
    const labels = [...state.filters.get(f.key)].sort((p, q) => p - q).map(k => f.categories[k].label).join(', ');
    return `<button type="button" class="chip" data-clear="${f.key}" title="Remove this filter">${f.label}: ${labels} ✕</button>`;
  }).join('');
}

function selectRuns(a, b) {
  const second = b === a ? null : b;
  if (second && second !== modelState.b) state.lens.models = 'compare';
  if (!second && state.lens.models === 'compare') state.lens.models = 'check';
  modelState.a = a;
  modelState.b = second;
  setFacets();
  if (state.tab === 'models') state.colour = state.lens.models;
  update();
}

function setStatus(text, isError = false) {
  for (const box of [ui.status, document.getElementById('upload-status')]) {
    box.textContent = text;
    box.classList.toggle('error', isError);
  }
}

function showConfusionCell(r, c) {
  state.filters.set('species', new Set([r]));
  state.filters.set('predicted', new Set([c]));
  update();
}

function updateScale() {
  if (!active) return;
  ui.scale.textContent = active.stands
    ? 'stand outlines from the forest register'
    : `${sizeLabel(active.cell)} cells: ${colourFacet().cellHint || `${colourFacet().kind === 'ordered' ? 'average' : 'most common'} ${colourFacet().label.toLowerCase()}`} · zoom in for single stands`;
}

function update() {
  recompute();
  renderSummary();
  redraw();
}

function toggleCategory(key, k) {
  const chosen = state.filters.get(key) || new Set();
  if (chosen.has(k)) chosen.delete(k);
  else chosen.add(k);
  state.filters.set(key, chosen);
  update();
}

function sideHtml() {
  const maskControls = MASK ? `<label><input id="mask" type="checkbox"> forest mask
      <span class="muted">(<a href="${MASK.source.url}" target="_blank">${MASK.source.name}</a>)</span></label>` : '';
  return `
    <button class="side-toggle" id="side-toggle" type="button">Data and models <span class="chevron"></span></button>
    <div class="side-body">
      <h1 id="title"></h1>
      <div class="muted note" id="note" hidden></div>
      <div id="source"></div>
      <div class="totals"><span id="totals"></span> <button type="button" class="link" id="reset" hidden>clear filters</button></div>
      <div id="filters"></div>
      <div class="muted" id="scale"></div>
      <div class="controls">
        <span class="segment" id="measure">count
          <label><input type="radio" name="measure" value="count" checked> stands</label>
          <label><input type="radio" name="measure" value="area"> hectares</label></span>
        <button type="button" class="add" id="add" title="Show your own stands, model predictions, pixel counts, columns or subregions on the map">＋ add your data</button>
      </div>
      <div class="muted status" id="status"></div>
      <div class="tabs" id="tabs">
        <button type="button" data-tab="data">Data</button>
        <button type="button" data-tab="models">Models <span class="count" id="run-count"></span></button>
      </div>
      <div class="muted">Click a bar to keep only those stands. Everything else follows the filter.</div>
      <div id="body"></div>
      <section class="facet settings">
        <header><span class="facet-name">Map</span></header>
        <span class="segment">background
          ${Object.entries(BACKGROUNDS).map(([key, b], i) => `<label${b.title ? ` title="${b.title}"` : ''}><input type="radio" name="background" value="${key}"${i ? '' : ' checked'}> ${b.label}</label>`).join('')}</span>
        <label>opacity <input id="opacity" type="range" min="0" max="100" value="${state.opacity * 100}"></label>
        <label><input id="fade" type="checkbox" checked> fade mixed cells</label>
        ${maskControls}
      </section>
    </div>`;
}

function addSide() {
  const side = document.getElementById('side');
  side.innerHTML = sideHtml();
  const $ = id => document.getElementById(id);
  Object.assign(ui, {
    totals: $('totals'), reset: $('reset'), body: $('body'), scale: $('scale'), opacity: $('opacity'),
    filters: $('filters'), tabs: $('tabs'), status: $('status'), source: $('source'), runCount: $('run-count'),
  });
  addUploadDialog();
  SESSION.say = setStatus;
  setStatus(SESSION.status, SESSION.failed);
  $('title').textContent = DATA.title;
  $('note').textContent = DATA.note || '';
  $('note').hidden = !DATA.note;
  side.classList.toggle('collapsed', MOBILE.matches);
  $('side-toggle').addEventListener('click', () => { side.classList.toggle('collapsed'); map.invalidateSize(); });
  side.addEventListener('click', e => {
    const pick = name => e.target.closest(`[data-${name}]`);
    const [tab, clear, paint, run, cell, row, source] = ['tab', 'clear', 'paint', 'run', 'cell', 'category', 'source'].map(pick);
    if (source) {
      if (source.dataset.source === 'clear') clearUploads();
      else if (source.dataset.source !== SESSION.source) {
        SESSION.status = '';
        startMap(source.dataset.source);
      }
    } else if (tab) {
      state.tab = tab.dataset.tab;
      state.colour = state.lens[state.tab];
      renderSummary();
      redraw();
    } else if (clear) {
      state.filters.delete(clear.dataset.clear);
      update();
    } else if (paint) {
      state.colour = state.lens[state.tab] = paint.dataset.paint;
      renderSummary();
      redraw();
    } else if (run) {
      selectRuns(runByKey(run.dataset.run), modelState.b);
    } else if (cell) {
      showConfusionCell(...cell.dataset.cell.split(',').map(Number));
    } else if (row) {
      toggleCategory(row.dataset.facet, Number(row.dataset.category));
    }
  });
  side.addEventListener('change', e => {
    if (e.target.id === 'run-a') selectRuns(runByKey(e.target.value), modelState.b);
    else if (e.target.id === 'run-b') selectRuns(modelState.a, runByKey(e.target.value));
    else if (e.target.id === 'metric') { modelState.metric = e.target.value; renderSummary(); }
    else if (e.target.name === 'model-split') { modelState.split = e.target.value; setFacets(); update(); }
  });
  side.addEventListener('toggle', e => {
    if (e.target.classList.contains('matrix')) modelState.matrix = e.target.open;
    if (e.target.classList.contains('register-facets')) state.registerOpen = e.target.open;
  }, true);
  ui.reset.addEventListener('click', () => { state.filters.clear(); update(); });
  document.querySelectorAll('input[name="measure"]').forEach(input => input.addEventListener('change', e => { state.measure = e.target.value; update(); }));
  document.querySelectorAll('input[name="background"]').forEach(input => input.addEventListener('change', e => setBackground(e.target.value)));
  ui.opacity.addEventListener('input', e => { state.opacity = e.target.value / 100; restyle(); });
  $('fade').addEventListener('change', e => { state.fade = e.target.checked; restyle(); });
  if (MASK) $('mask').addEventListener('change', e => toggleMask(e.target.checked));
}

initRuns();
setFacets();
const kept = SESSION.next || SESSION.keep[SESSION.source] || { tab: 'data' };
SESSION.next = null;
state.tab = kept.tab === 'models' ? 'models' : 'data';
if (kept.split) modelState.split = kept.split;
if (kept.metric) modelState.metric = kept.metric;
if (kept.a && runByKey(kept.a)) {
  modelState.a = runByKey(kept.a);
  modelState.b = kept.b && kept.b !== kept.a ? runByKey(kept.b) : null;
}
setFacets();
if (kept.colour && FACET[kept.colour]) state.lens[state.tab] = kept.colour;
else if (state.tab === 'models' && modelState.b) state.lens.models = 'compare';
state.colour = state.lens[state.tab];
SESSION.teardown = () => {
  disposed = true;
  SESSION.view = { center: map.getCenter(), zoom: map.getZoom() };
  SESSION.viewOf = SESSION.source === 'added' && SESSION.stands ? SESSION.stands : null;
  SESSION.keep[SESSION.source] = {
    tab: state.tab, colour: state.colour, split: modelState.split, metric: modelState.metric,
    a: modelState.a && modelState.a.key, b: modelState.b && modelState.b.key,
  };
  map.remove();
};
if (MASK) map.createPane('mask').style.zIndex = 350;
setBackground('map');
addSide();
recompute();
renderSummary();
showLevel();
enablePicking();
map.on('zoomend', showLevel);
map.on('moveend', () => { if (active && active.stands) drawVisibleStands(active); });
