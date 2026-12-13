const SQL_JS = 'https://unpkg.com/sql.js@1.13.0/dist/';
const NOT_COLUMNS = new Set(['id', 'x', 'y', 'lon', 'lat', 'target', 'predicted', 'n_pixels', 'fid']);
const MAX_NEW_COLUMNS = 8;
const TABLE_FILE = /\.(csv|tsv|txt)$/i;
const TEST_FILE = /_test(_\w+)?\.[a-z]+$/i;
const VAL_FILE = /_val(_\w+)?\.[a-z]+$/i;

const SESSION = {
  source: 'ours', stands: null, subregions: [], runs: [], columns: [], pixels: new Map(),
  splitIds: { test: new Set(), val: new Set() }, files: [], view: null, keep: {}, next: null,
  status: '', failed: false, teardown: null, say: null, viewOf: null,
};

const GEOMETRY = { rings: null, waiting: null };

function standGeometry(rings) {
  GEOMETRY.rings = rings;
}

function loadGeometry(file) {
  if (GEOMETRY.rings) return Promise.resolve(GEOMETRY.rings);
  if (!GEOMETRY.waiting) {
    GEOMETRY.waiting = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = file;
      script.onload = () => (GEOMETRY.rings ? resolve(GEOMETRY.rings) : reject(new Error(`${file} holds no stand outlines`)));
      script.onerror = () => reject(new Error(`could not load the stand outlines: ${file.split('?')[0]} must lie next to the page`));
      document.head.appendChild(script);
    }).catch(err => {
      GEOMETRY.waiting = null;
      throw err;
    });
  }
  return GEOMETRY.waiting;
}

const embeddedData = () => JSON.parse(document.getElementById('map-data').textContent);
const subregionNumber = name => Number(String(name).replace(/\D+/g, '')) || 0;
const nextFrame = () => new Promise(resolve => setTimeout(resolve, 30));

function say(text, isError = false) {
  SESSION.status = text;
  SESSION.failed = isError;
  if (SESSION.say) SESSION.say(text, isError);
}

function sessionData(source) {
  const data = embeddedData();
  if (source !== 'added') return data;
  data.runs = [];
  data.evaluated = [];
  if (SESSION.stands) {
    try {
      data.splitSource = assignSplits(SESSION.stands, SESSION.splitIds);
    } catch (err) {
      data.splitSource = assignSplits(SESSION.stands, { test: [], val: [] });
      SESSION.status += ` The split of the stands file is kept: ${err.message}.`;
    }
    assignSubregions(SESSION.stands, SESSION.subregions);
    data.stands = SESSION.stands.map(stand => standRecord(stand, SESSION.pixels.get(stand.id) ?? null));
    data.hasPixels = SESSION.pixels.size > 0;
    data.ndviTypical = null;
    data.invented = false;
    data.geometry = null;
    return data;
  }
  const outlines = [...SESSION.subregions].sort((p, q) => p.name.localeCompare(q.name));
  for (const row of data.stands) {
    const meta = row[1];
    const pixels = SESSION.pixels.get(meta[0]);
    if (pixels !== undefined) meta[9] = pixels;
    const home = outlines.find(outline => insideRings([outline.ring], row[3], row[4]));
    if (home) meta[5] = subregionNumber(home.name);
  }
  data.hasPixels = data.hasPixels || SESSION.pixels.size > 0;
  return data;
}

function startMap(source = SESSION.source) {
  if (SESSION.teardown) SESSION.teardown();
  SESSION.teardown = null;
  SESSION.say = null;
  SESSION.source = source;
  if (SESSION.viewOf !== (source === 'added' && SESSION.stands ? SESSION.stands : null)) SESSION.view = null;
  document.getElementById('app').innerHTML = '<div id="map"></div><aside id="side"></aside><dialog id="upload" aria-labelledby="upload-title"></dialog>';
  try {
    bootMap(sessionData(source));
  } catch (err) {
    if (source !== 'added') throw err;
    SESSION.status = `could not show the uploaded files: ${err.message}`;
    SESSION.failed = true;
    startMap('ours');
  }
}

function clearUploads() {
  Object.assign(SESSION, {
    stands: null, subregions: [], runs: [], columns: [], pixels: new Map(), splitIds: { test: new Set(), val: new Set() },
    files: [], next: null, status: '', failed: false,
  });
  delete SESSION.keep.added;
  startMap('ours');
}

function parseTable(text) {
  const lines = text.replace(/^﻿/, '').split(/\r?\n/).filter(l => l.trim());
  if (lines.length < 2) throw new Error('the file has no data rows');
  const sep = [',', ';', '\t'].reduce((best, s) => (lines[0].split(s).length > lines[0].split(best).length ? s : best), ',');
  const clean = v => v.trim().replace(/^"|"$/g, '');
  const head = lines[0].split(sep).map(h => clean(h).toLowerCase());
  if (!head.includes('id') && !(head.includes('x') && head.includes('y'))) {
    throw new Error('no id column: the file needs the stand id of the forest register in a column named id, or x and y in EPSG:3301');
  }
  return { head, rows: lines.slice(1).map(l => l.split(sep).map(clean)) };
}

function decodeRings(encoded) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  const rings = encoded.map(flat => {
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
  return { rings, box: [x0, y0, x1, y1] };
}

async function sessionLocator() {
  let rows;
  if (SESSION.stands) {
    rows = SESSION.stands.map(s => [s.encoded, [s.id], null, s.point[0], s.point[1]]);
  } else {
    const data = embeddedData();
    const rings = data.geometry ? await loadGeometry(data.geometry) : null;
    rows = data.stands.map((row, i) => [rings ? rings[i] : row[0], row[1], null, row[3], row[4]]);
  }
  const stands = rows.map(([encoded, meta, , x, y]) => ({ id: meta[0], point: [x, y], ...decodeRings(encoded) }));
  return { stands, locator: standLocator(stands) };
}

async function tableIds({ head, rows }) {
  const id = head.indexOf('id');
  if (id >= 0) return Float64Array.from(rows, row => parseFloat(row[id]));
  const cx = head.indexOf('x'), cy = head.indexOf('y');
  const { stands, locator } = await sessionLocator();
  const found = locatePoints(rows.map(row => [parseFloat(row[cx]), parseFloat(row[cy])]), stands, locator, new Set());
  return Float64Array.from(found, i => (i < 0 ? NaN : stands[i].id));
}

function tablePredictions({ head, rows }, ids) {
  const label = head.indexOf('predicted');
  const scores = SPECIES.map(s => head.indexOf(`score_${s.code.toLowerCase()}`));
  const hasScores = scores.some(c => c >= 0);
  if (!hasScores && label < 0) return null;
  const out = { ids: [], probs: [] };
  rows.forEach((row, r) => {
    if (!Number.isFinite(ids[r])) return;
    let p;
    if (hasScores) {
      const raw = scores.map(c => (c >= 0 ? parseFloat(row[c]) || 0 : 0));
      const total = raw.reduce((s, v) => s + v, 0);
      if (!(total > 0)) return;
      const top = raw.indexOf(Math.max(...raw));
      p = raw.map(v => Math.round(v / total * 100));
      const rival = Math.max(...p.filter((_, k) => k !== top));
      if (p[top] <= rival) p[top] = rival + 1;
    } else {
      const code = SPECIES_ALIASES[String(row[label]).toLowerCase()];
      const k = SPECIES.findIndex(s => s.code === code);
      if (k < 0) return;
      p = SPECIES.map((_, c) => (c === k ? 100 : 0));
    }
    out.ids.push(ids[r]);
    out.probs.push(...p);
  });
  return out.ids.length ? out : null;
}

function runPlace(path) {
  const parts = path.split('/');
  const file = parts.pop();
  const stem = file.replace(/\.[a-z]+$/i, '').replace(/_stand_predictions_\w+$/, '').replace(/_mean_proba$/, '');
  const folder = parts.pop();
  if (!folder || !stem.startsWith(folder)) return { stage: 'uploaded', name: stem, folderPath: null };
  const above = parts.pop();
  if (!above) return { stage: 'uploaded', name: folder, folderPath: null };
  const seed = above.match(/_seed(\d+)$/);
  return {
    stage: seed ? above.slice(0, seed.index) : above,
    name: seed ? `${folder} seed ${seed[1]}` : folder,
    folderPath: `${above}/${folder}/`,
  };
}

async function loadSqlJs() {
  if (!window.initSqlJs) {
    await new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = `${SQL_JS}sql-wasm.js`;
      script.onload = resolve;
      script.onerror = () => reject(new Error('could not load the SQLite reader from unpkg.com, a .gpkg file needs the internet for it'));
      document.head.append(script);
    });
  }
  return window.initSqlJs({ locateFile: file => SQL_JS + file });
}

async function readGpkg(file) {
  const SQL = await loadSqlJs();
  const db = new SQL.Database(new Uint8Array(await file.arrayBuffer()));
  try {
    const geometry = db.exec('SELECT table_name, column_name FROM gpkg_geometry_columns')[0];
    if (!geometry) throw new Error('the file has no table with geometry');
    const [table, column] = geometry.values[0];
    const present = new Set(db.exec(`PRAGMA table_info("${table}")`)[0].values.map(v => v[1]));
    const statement = db.prepare(standsSelect(table, column, present));
    const rows = { *[Symbol.iterator]() { while (statement.step()) yield statement.getAsObject(); } };
    const stands = standsFromRows(rows, false);
    statement.free();
    if (!stands.length) throw new Error('the file has no stands');
    return stands;
  } finally {
    db.close();
  }
}

async function addFiles(items) {
  if (!items.length) return;
  const count = n => n.toLocaleString('en');
  const title = items.length > 3 ? `${items.length} files` : items.map(i => i.file.name).join(', ');
  say(`reading ${title}…`);
  await nextFrame();
  try {
    const notes = [], used = [], skipped = [];
    let next = null, firstError = null;

    const manifest = items.find(i => /(^|\/)manifest\.json$/i.test(i.path));
    const times = manifest ? JSON.parse(await manifest.file.text()) : [];

    for (const item of items.filter(i => /\.gpkg$/i.test(i.path))) {
      SESSION.stands = await readGpkg(item.file);
      used.push(item.path);
      notes.push(`${count(SESSION.stands.length)} stands from ${item.file.name}`);
      next = { tab: 'data', colour: 'species' };
    }

    const outlines = [];
    for (const item of items.filter(i => /\.shp$/i.test(i.path))) {
      const outline = parseShp(new Uint8Array(await item.file.arrayBuffer()), item.file.name, (lat, lng) => LEST97.fromLatLng(lat, lng));
      SESSION.subregions = [...SESSION.subregions.filter(o => o.name !== outline.name), outline];
      outlines.push(outline.name);
      used.push(item.path);
    }
    if (outlines.length) {
      notes.push(`${outlines.length === 1 ? 'subregion outline' : `${outlines.length} subregion outlines`}: ${outlines.join(', ')}`);
      next = next || { tab: 'data', colour: 'subregion' };
    }

    const runs = new Map(), columns = [];
    const pixelStands = new Set();
    let lost = 0;
    for (const item of items.filter(i => TABLE_FILE.test(i.path))) {
      let table, ids;
      try {
        table = parseTable(await item.file.text());
        ids = await tableIds(table);
      } catch (err) {
        skipped.push(item.file.name);
        firstError = firstError || err;
        continue;
      }
      let useful = false;
      lost += ids.filter(id => !Number.isFinite(id)).length;

      const cn = table.head.indexOf('n_pixels');
      if (cn >= 0) {
        table.rows.forEach((row, r) => {
          const v = parseFloat(row[cn]);
          if (!Number.isFinite(ids[r]) || !Number.isFinite(v)) return;
          SESSION.pixels.set(ids[r], Math.round(v));
          pixelStands.add(ids[r]);
          useful = true;
        });
      }

      const predictions = tablePredictions(table, ids);
      if (predictions) {
        const place = runPlace(item.path);
        const key = `${place.stage}/${place.name}`;
        if (!runs.has(key)) runs.set(key, { key, stage: place.stage, name: place.name, time: 0, ids: [], probs: [] });
        const run = runs.get(key);
        for (const id of predictions.ids) run.ids.push(id);
        for (const v of predictions.probs) run.probs.push(v);
        const listed = place.folderPath && times.find(f => f.path.startsWith(place.folderPath));
        run.time = Math.max(run.time, listed ? listed.mtime : Math.round(item.file.lastModified / 1000));
        const split = TEST_FILE.test(item.file.name) ? 'test' : VAL_FILE.test(item.file.name) ? 'val' : null;
        if (split) for (const id of predictions.ids) SESSION.splitIds[split].add(id);
        useful = true;
      }

      let taken = 0;
      table.head.forEach((name, c) => {
        if (NOT_COLUMNS.has(name) || name.startsWith('score_') || taken >= MAX_NEW_COLUMNS) return;
        const column = { key: `added:${name}`, name, file: item.file.name, ids: [], values: [] };
        table.rows.forEach((row, r) => {
          if (!Number.isFinite(ids[r]) || row[c] === undefined || row[c] === '') return;
          column.ids.push(ids[r]);
          column.values.push(row[c]);
        });
        if (!column.ids.length) return;
        columns.push(column);
        taken += 1;
      });
      useful = useful || taken > 0;

      if (useful) used.push(item.path);
      else skipped.push(item.file.name);
    }

    if (pixelStands.size) {
      notes.push(`pixel counts of ${count(pixelStands.size)} stands`);
      next = next || { tab: 'data', colour: 'pixels' };
    }
    if (columns.length) {
      for (const column of columns) SESSION.columns = [...SESSION.columns.filter(c => c.key !== column.key), column];
      notes.push(`${columns.length === 1 ? 'new colouring' : `${columns.length} new colourings`} on the Data tab: ${columns.map(c => c.name).join(', ')}`);
      if (!runs.size) next = { tab: 'data', colour: columns[0].key };
    }
    if (runs.size) {
      for (const run of runs.values()) {
        const stored = { ...run, ids: Float64Array.from(run.ids), probs: Uint8Array.from(run.probs) };
        SESSION.runs = [...SESSION.runs.filter(r => r.key !== run.key), stored];
      }
      const names = [...runs.values()].map(r => r.name.replace(/_/g, ' '));
      notes.push(runs.size === 1 ? `model ${names[0]}: ${count(runs.values().next().value.ids.length)} stands` : `${runs.size} models`);
      next = { tab: 'models', colour: 'check' };
    }

    if (!used.length) {
      throw firstError || new Error('nothing to show: add a .gpkg with stands, .shp subregion outlines, or a CSV with stand ids');
    }
    if (lost) notes.push(`${count(lost)} rows not matched to a stand`);
    if (skipped.length) notes.push(`skipped ${skipped.length === 1 ? skipped[0] : `${skipped.length} files`} without stand ids`);
    SESSION.files = [...new Set([...SESSION.files, ...used])];
    SESSION.next = next;
    SESSION.status = `${notes.join(' · ')}. Kept until the page is reloaded.`;
    SESSION.failed = false;
    startMap('added');
  } catch (err) {
    say(`could not add ${title}: ${err.message}`, true);
  }
}

function droppedItems(dataTransfer) {
  const entries = [...(dataTransfer.items || [])].map(item => (item.webkitGetAsEntry ? item.webkitGetAsEntry() : null)).filter(Boolean);
  if (!entries.length) return Promise.resolve([...dataTransfer.files].map(file => ({ file, path: file.name })));
  const out = [];
  const walk = async (entry, path) => {
    if (entry.isFile) {
      out.push({ file: await new Promise((resolve, reject) => entry.file(resolve, reject)), path: path + entry.name });
      return;
    }
    const reader = entry.createReader();
    for (;;) {
      const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
      if (!batch.length) break;
      for (const child of batch) await walk(child, `${path}${entry.name}/`);
    }
  };
  return entries.reduce((done, entry) => done.then(() => walk(entry, '')), Promise.resolve()).then(() => out);
}

const pickedItems = files => [...files].map(file => ({ file, path: file.webkitRelativePath || file.name }));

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
    droppedItems(e.dataTransfer).then(addFiles);
  });
}
