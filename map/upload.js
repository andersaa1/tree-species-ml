const EXTRA_COLOURS = [...SUBREGION_COLOURS, '#b2df8a', '#fdbf6f', '#cab2d6', '#ffff99'];
const MAX_CATEGORIES = EXTRA_COLOURS.length;
let idIndex = null;

function standIndexOf(id) {
  if (!idIndex) {
    idIndex = new Map();
    for (let i = 0; i < N; i++) idIndex.set(S.id[i], i);
  }
  return idIndex.get(id) ?? -1;
}

function sessionRuns() {
  const classes = SPECIES.length;
  return SESSION.runs.map(stored => {
    const run = {
      key: stored.key, stage: stored.stage, name: stored.name, time: stored.time, metrics: {}, settings: null,
      at: new Int32Array(N).fill(-1), p: stored.probs, top: new Int8Array(N).fill(-1), confidence: new Uint8Array(N),
    };
    stored.ids.forEach((id, r) => {
      const i = standIndexOf(id);
      if (i < 0) return;
      let best = 0;
      for (let k = 1; k < classes; k++) if (stored.probs[r * classes + k] > stored.probs[r * classes + best]) best = k;
      run.at[i] = r;
      run.top[i] = best;
      run.confidence[i] = Math.min(100, stored.probs[r * classes + best]);
    });
    for (const [split, code] of Object.entries(SPLIT_CODE)) {
      const matrix = Array.from({ length: classes }, () => new Array(classes).fill(0));
      for (let i = 0; i < N; i++) if (run.top[i] >= 0 && S.split[i] === code && S.target[i] >= 0) matrix[S.target[i]][run.top[i]] += 1;
      const scored = scoreMatrix(matrix, SPECIES.findIndex(s => s.code === 'MUU'));
      if (scored.n_stands) run.metrics[split] = scored;
    }
    return run;
  });
}

const compact = v => (Math.abs(v) >= 100 ? String(Math.round(v)) : String(Number(v.toPrecision(3))));

function sessionFacets() {
  return SESSION.columns.map(column => {
    const stands = Array.from(column.ids, standIndexOf);
    const filled = column.values.map((v, r) => [stands[r], v]).filter(([i]) => i >= 0);
    if (!filled.length) return null;
    const numbers = filled.map(([, v]) => Number(v));
    const numeric = numbers.filter(Number.isFinite).length >= filled.length * 0.9;
    const hint = `column ${column.name} of ${column.file}, ${fmt(filled.length)} stands`;
    const value = new Map();
    if (numeric) {
      const sorted = numbers.filter(Number.isFinite).sort((p, q) => p - q);
      const edges = [...new Set([0.2, 0.4, 0.6, 0.8].map(q => sorted[Math.floor(q * (sorted.length - 1))]))].filter(e => e > sorted[0]);
      const bin = binOf(edges);
      filled.forEach(([i], r) => { if (Number.isFinite(numbers[r])) value.set(i, bin(numbers[r])); });
      const labels = [`under ${compact(edges[0] ?? sorted[0])}`, ...edges.map((e, k) => (k === edges.length - 1 ? `${compact(e)} and over` : `${compact(e)} to ${compact(edges[k + 1])}`))];
      return makeFacet(N, column.key, column.name, 'ordered', hint, ordered(edges.length ? labels : [compact(sorted[0])]), i => value.get(i) ?? -1, { added: true });
    }
    const names = [...new Set(filled.map(([, v]) => v))].sort();
    if (names.length > MAX_CATEGORIES) return null;
    filled.forEach(([i, v]) => value.set(i, names.indexOf(v)));
    return makeFacet(N, column.key, column.name, 'nominal', hint, names.map((label, k) => ({ label, color: EXTRA_COLOURS[k] })), i => value.get(i) ?? -1, { added: true });
  }).filter(Boolean);
}

function sourceChips() {
  if (!SESSION.files.length) return '<span class="muted">showing</span><button type="button" class="source on" data-source="ours">our data</button>';
  const short = SESSION.files.map(path => path.split('/').pop());
  const names = short.length > 2 ? `${short.length} files` : short.join(', ');
  const listed = short.length > 12 ? `${short.slice(0, 12).join(', ')} and ${short.length - 12} more` : short.join(', ');
  return `<span class="muted">showing</span>
    <button type="button" class="source${SESSION.source === 'ours' ? ' on' : ''}" data-source="ours">our data</button>
    <button type="button" class="source${SESSION.source === 'added' ? ' on' : ''}" data-source="added" title="${listed}">uploaded: ${names}</button>
    <button type="button" class="link" data-source="clear" title="Remove the uploaded files from the page">remove</button>`;
}

function uploadKinds() {
  const code = text => `<code>${text}</code>`;
  const classes = SPECIES.map(s => `${code(s.code)} ${s.name.toLowerCase()}`).join(', ');
  const others = Object.values(STAND_COLUMNS).filter(name => name !== STAND_COLUMNS.id).map(code).join(', ');
  return [
    {
      kind: 'stands', name: 'Stands', file: '.gpkg',
      inside: `Stand polygons of the forest register in EPSG:3301. ${code(STAND_COLUMNS.id)} (the stand number) is a must, the map also reads ${others}.`,
      shows: 'Replaces every stand on the map. Outlines, species, age, area, purity, development class and split on the Data tab all come from this file, and the map moves to these stands.',
    },
    {
      kind: 'run', name: 'Model predictions', file: '.csv',
      inside: `One row per stand: ${code('id')} and ${code('score_MA')} … ${code('score_MUU')} with the probability of each class, or one column ${code('predicted')}. Classes: ${classes}. Files ending in ${code('_test.csv')} and ${code('_val.csv')} with the same name are one model. A folder with all runs from the cluster gives every stage and run at once.`,
      shows: 'A model on the Models tab. The map shows where it is right or wrong, the species it predicts and how sure it is. Accuracy and F1 are counted on the validation and test stands of the file.',
    },
    {
      kind: 'pixels', name: 'Pixel counts', file: '.csv',
      inside: `${code('id')} and ${code('n_pixels')}: how many Sentinel-2 pixels of the stand reached the models. Prediction files usually have this column too.`,
      shows: 'The Sentinel-2 pixels colouring on the Data tab. Stands missing from the file keep the count they had.',
    },
    {
      kind: 'columns', name: 'Your own columns', file: '.csv',
      inside: `${code('id')} and any other columns, up to ${MAX_NEW_COLUMNS} per file. Numbers or text with up to ${MAX_CATEGORIES} different values.`,
      shows: 'Each column becomes a new colouring and filter at the top of the Data tab. Numbers are cut into five groups with the same number of stands.',
    },
    {
      kind: 'points', name: 'Points without stand ids', file: '.csv',
      inside: `${code('x')} and ${code('y')} in EPSG:3301 instead of ${code('id')}, then the same columns as in the three rows above.`,
      shows: 'Each point goes to the stand it falls in, then the file works like any other CSV.',
    },
    {
      kind: 'subregion', name: 'Subregion outlines', file: '.shp',
      inside: `One outline per file, named like ${code('Subregion3.shp')}. Only the .shp is read, the files next to it are skipped.`,
      shows: 'The Subregion colouring on the Data tab: each stand goes to the outline that holds its centre.',
    },
  ];
}

function uploadDialogHtml() {
  const rows = uploadKinds().map(k => `<tr>
      <th><b>${k.name}</b><span class="file-type">${k.file}</span></th>
      <td>${k.inside}</td>
      <td>${k.shows}</td>
      <td><a href="#" data-example="${k.kind}">example</a></td>
    </tr>`).join('');
  return `<div class="upload-head"><h2 id="upload-title">Add your data</h2><button type="button" class="upload-close" data-close title="Close">✕</button></div>
    <p>Files are read in your browser and are not sent anywhere. The map then shows your files instead of our data, until the page is reloaded.
      The buttons under the map title switch between the two.</p>
    <div class="drop-zone" id="drop-zone">
      <div><b>Drop files or a folder here</b></div>
      <div class="drop-buttons">
        <button type="button" class="add" data-choose="file">choose files</button>
        <button type="button" class="add" data-choose="folder">choose a folder</button>
      </div>
      <input id="file" type="file" accept=".csv,.tsv,.txt,.gpkg,.shp,.json" multiple hidden>
      <input id="folder" type="file" webkitdirectory hidden>
    </div>
    <div class="status" id="upload-status"></div>
    <table class="upload-kinds">
      <tr><th>File</th><th>What is inside</th><th>What you will see on the map</th><th></th></tr>
      ${rows}
    </table>
    <p class="muted">Several files of different kinds can be added at once. The stands example is invented: 400 made-up stands with made-up species, age and outlines. The other examples are made from the stands on the map now, so they can be added back as they are.</p>`;
}

function addUploadDialog() {
  const dialog = document.getElementById('upload');
  dialog.innerHTML = uploadDialogHtml();
  const inputs = { file: document.getElementById('file'), folder: document.getElementById('folder') };
  const zone = document.getElementById('drop-zone');
  document.getElementById('add').addEventListener('click', () => {
    const box = document.getElementById('upload-status');
    box.textContent = '';
    box.classList.remove('error');
    dialog.showModal();
  });
  dialog.addEventListener('click', e => {
    const example = e.target.closest('[data-example]'), choose = e.target.closest('[data-choose]');
    if (example) {
      e.preventDefault();
      exampleFile(example.dataset.example);
    } else if (choose) {
      inputs[choose.dataset.choose].click();
    } else if (e.target === dialog || e.target.closest('[data-close]')) {
      dialog.close();
    }
  });
  for (const input of Object.values(inputs)) {
    input.addEventListener('change', () => {
      addFiles(pickedItems(input.files));
      input.value = '';
    });
  }
  zone.addEventListener('dragenter', () => zone.classList.add('over'));
  zone.addEventListener('dragleave', e => { if (!zone.contains(e.relatedTarget)) zone.classList.remove('over'); });
  zone.addEventListener('drop', () => zone.classList.remove('over'));
}

const EXAMPLE_RADIUS = 12000;
const EXAMPLE_STANDS = 400;
const SPLIT_WORDS = ['train', 'val', 'test', 'test', 'train'];

function saveFile(name, parts, type) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob(parts, { type }));
  link.download = name;
  link.click();
  URL.revokeObjectURL(link.href);
}

function exampleCluster() {
  const picked = [];
  for (let i = 0; i < N && picked.length < EXAMPLE_STANDS; i++) {
    if (Math.hypot(S.x[i] - S.x[0], S.y[i] - S.y[0]) < EXAMPLE_RADIUS) picked.push(i);
  }
  return picked;
}

function geometryBlob(rings) {
  const size = 8 + 9 + rings.reduce((sum, ring) => sum + 4 + ring.length * 16, 0);
  const view = new DataView(new ArrayBuffer(size));
  view.setUint8(0, 71);
  view.setUint8(1, 80);
  view.setUint8(3, 1);
  view.setInt32(4, 3301, true);
  view.setUint8(8, 1);
  view.setUint32(9, 3, true);
  view.setUint32(13, rings.length, true);
  let o = 17;
  for (const ring of rings) {
    view.setUint32(o, ring.length, true);
    o += 4;
    for (const [x, y] of ring) {
      view.setFloat64(o, x, true);
      view.setFloat64(o + 8, y, true);
      o += 16;
    }
  }
  return new Uint8Array(view.buffer);
}

const INVENTED = { seed: 2026, side: 20, step: 420, x: 540000, y: 6490000, firstId: 9000001 };
const INVENTED_SHARES = { MA: 0.34, KU: 0.17, KS: 0.28, HB: 0.04, LV: 0.08, LM: 0.05, MUU: 0.04 };
const INVENTED_SPLITS = ['train', 'val', 'test', 'train'];

function inventedStands() {
  const random = seeded(INVENTED.seed);
  const stands = [], groups = [];
  for (let gx = 0; gx < INVENTED.side; gx++) {
    for (let gy = 0; gy < INVENTED.side; gy++) {
      const cx = INVENTED.x + gx * INVENTED.step + (random() - 0.5) * 120;
      const cy = INVENTED.y + gy * INVENTED.step + (random() - 0.5) * 120;
      const radius = 70 + random() * 70;
      const ring = [];
      for (let k = 0; k < 9; k++) {
        const r = radius * (0.75 + random() * 0.5), angle = k * 2 * Math.PI / 9;
        ring.push([Math.round(cx + r * Math.cos(angle)), Math.round(cy + r * Math.sin(angle))]);
      }
      ring.push(ring[0]);
      let twice = 0;
      for (let k = 0; k + 1 < ring.length; k++) twice += ring[k][0] * ring[k + 1][1] - ring[k + 1][0] * ring[k][1];
      let pick = random(), target = 'MUU';
      for (const [code, part] of Object.entries(INVENTED_SHARES)) {
        if (pick < part) { target = code; break; }
        pick -= part;
      }
      const group = `${Math.floor(cx / 5000)}_${Math.floor(cy / 5000)}`;
      if (!groups.includes(group)) groups.push(group);
      stands.push({
        id: INVENTED.firstId + stands.length, ring, target, code: target === 'MUU' ? 'TA' : target,
        area: Math.round(Math.abs(twice) / 2 / 100) / 100, group,
        split: INVENTED_SPLITS[groups.indexOf(group) % INVENTED_SPLITS.length], ...inventedFacts(random),
      });
    }
  }
  return stands;
}

async function exampleStandsFile() {
  const SQL = await loadSqlJs();
  const db = new SQL.Database();
  db.run(`PRAGMA application_id = 1196444487;
    PRAGMA user_version = 10200;
    CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY, organization TEXT NOT NULL,
      organization_coordsys_id INTEGER NOT NULL, definition TEXT NOT NULL, description TEXT);
    INSERT INTO gpkg_spatial_ref_sys VALUES ('Undefined Cartesian SRS', -1, 'NONE', -1, 'undefined', NULL),
      ('Undefined geographic SRS', 0, 'NONE', 0, 'undefined', NULL),
      ('WGS 84 geodetic', 4326, 'EPSG', 4326, 'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]', NULL),
      ('Estonian Coordinate System of 1997', 3301, 'EPSG', 3301, 'PROJCS["Estonian Coordinate System of 1997",GEOGCS["EST97",DATUM["Estonia_1997",SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["latitude_of_origin",57.5175539305556],PARAMETER["central_meridian",24],PARAMETER["standard_parallel_1",59.3333333333333],PARAMETER["standard_parallel_2",58],PARAMETER["false_easting",500000],PARAMETER["false_northing",6375000],UNIT["metre",1]]', NULL);
    CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL, identifier TEXT UNIQUE, description TEXT DEFAULT '',
      last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER);
    CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL, geometry_type_name TEXT NOT NULL,
      srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL, CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name));
    CREATE TABLE example_stands (fid INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, geom BLOB, id_left INTEGER, target TEXT, peapuuliik TEXT,
      vanus INTEGER, pindala REAL, osakaal INTEGER, arengukl_k TEXT, "group" TEXT, dataset_split TEXT, subregion TEXT);`);
  const insert = db.prepare('INSERT INTO example_stands (geom, id_left, target, peapuuliik, vanus, pindala, osakaal, arengukl_k, "group", dataset_split, subregion) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)');
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const stand of inventedStands()) {
    for (const [x, y] of stand.ring) {
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x);
      y1 = Math.max(y1, y);
    }
    insert.run([
      geometryBlob([stand.ring]), stand.id, stand.target, stand.code, stand.age, stand.area, stand.purity, stand.dev,
      stand.group, stand.split, 'Subregion1',
    ]);
  }
  insert.free();
  db.run("INSERT INTO gpkg_contents (table_name, data_type, identifier, min_x, min_y, max_x, max_y, srs_id) VALUES ('example_stands', 'features', 'example_stands', ?, ?, ?, ?, 3301)", [x0, y0, x1, y1]);
  db.run("INSERT INTO gpkg_geometry_columns VALUES ('example_stands', 'geom', 'POLYGON', 3301, 0, 0)");
  const bytes = db.export();
  db.close();
  saveFile('example_stands.gpkg', [bytes], 'application/geopackage+sqlite3');
}

function exampleOutline() {
  const cluster = exampleCluster();
  const number = S.subregion[cluster[0]] >= 1 && S.subregion[cluster[0]] <= SUBREGION_COLOURS.length ? S.subregion[cluster[0]] : 1;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const i of cluster) {
    x0 = Math.min(x0, S.x[i]);
    y0 = Math.min(y0, S.y[i]);
    x1 = Math.max(x1, S.x[i]);
    y1 = Math.max(y1, S.y[i]);
  }
  const ring = [[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]];
  const content = 44 + 4 + ring.length * 16;
  const view = new DataView(new ArrayBuffer(100 + 8 + content));
  view.setInt32(0, 9994);
  view.setInt32(24, (100 + 8 + content) / 2);
  view.setInt32(28, 1000, true);
  view.setInt32(32, 5, true);
  [x0, y0, x1, y1].forEach((v, k) => view.setFloat64(36 + k * 8, v, true));
  view.setInt32(100, 1);
  view.setInt32(104, content / 2);
  view.setInt32(108, 5, true);
  [x0, y0, x1, y1].forEach((v, k) => view.setFloat64(112 + k * 8, v, true));
  view.setInt32(144, 1, true);
  view.setInt32(148, ring.length, true);
  view.setInt32(152, 0, true);
  ring.forEach(([x, y], k) => {
    view.setFloat64(156 + k * 16, x, true);
    view.setFloat64(164 + k * 16, y, true);
  });
  saveFile(`Subregion${number}.shp`, [view.buffer], 'application/octet-stream');
}

function exampleFile(kind) {
  if (kind === 'stands') {
    setStatus('making the example stands file…');
    exampleStandsFile().then(() => setStatus(''), err => setStatus(`could not make the example: ${err.message}`, true));
    return;
  }
  if (kind === 'subregion') {
    exampleOutline();
    return;
  }
  const lines = [];
  let name;
  if (kind === 'run') {
    name = 'example_model_stand_predictions_test.csv';
    const run = decodeRun(modelState.a);
    lines.push(['id', 'predicted', ...SPECIES.map(s => `score_${s.code}`)].join(','));
    let seen = 0;
    for (let i = 0; i < N; i++) {
      if (S.split[i] !== SPLIT_CODE.test || S.target[i] < 0) continue;
      if (seen++ % 10) continue;
      const probs = (run && runProbs(run, i)) || SPECIES.map((_, k) => (k === S.target[i] ? 100 : 0));
      const top = probs.indexOf(Math.max(...probs));
      lines.push([S.id[i], SPECIES[top].code, ...probs.map(v => (v / 100).toFixed(2))].join(','));
    }
  } else if (kind === 'pixels') {
    name = 'example_pixel_counts.csv';
    lines.push('id,n_pixels');
    for (let i = 0; i < N; i += 10) lines.push(`${S.id[i]},${S.pixels[i] ?? Math.round(S.area[i] * 100)}`);
  } else if (kind === 'points') {
    name = 'example_points.csv';
    lines.push('x,y,hectares');
    for (let i = 0; i < N; i += 20) lines.push(`${S.x[i]},${S.y[i]},${S.area[i].toFixed(2)}`);
  } else {
    name = 'example_extra_columns.csv';
    lines.push('id,km_from_south,part_of_country');
    let south = Infinity, west = Infinity, east = -Infinity;
    const north = i => Math.max(S.x[i], S.y[i]), across = i => Math.min(S.x[i], S.y[i]);
    for (let i = 0; i < N; i++) {
      south = Math.min(south, north(i));
      west = Math.min(west, across(i));
      east = Math.max(east, across(i));
    }
    for (let i = 0; i < N; i += 20) {
      const along = (across(i) - west) / (east - west);
      lines.push([S.id[i], Math.round((north(i) - south) / 1000), along < 1 / 3 ? 'west' : along < 2 / 3 ? 'middle' : 'east'].join(','));
    }
  }
  saveFile(name, [lines.join('\n')], 'text/csv');
}
