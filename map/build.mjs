import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { parseArgs } from 'node:util';
import { HERE, loadBrowserCode } from './shared.mjs';
import { readStands, readSubregions } from './stands.mjs';

const PAGE_SCRIPTS = ['species.js', 'grid.js', 'trees.js', 'metrics.js', 'geo.js', 'session.js'];
const MAP_SCRIPTS = ['facets.js', 'models.js', 'upload.js', 'app.js'];
const METRIC_KEYS = ['n_stands', 'accuracy', 'balanced_accuracy', 'kappa', 'macro_f1', 'macro_f1_no_muu', 'weighted_f1'];
const CHAR_BASE = 35;
const CHAR_STEPS = 90;
const DEFAULT_LEVELS = '10000:0,5000:8,2500:9,1000:10';
const DEFAULT_STANDS_ZOOM = 12;
const DEFAULT_TITLE = 'Estonian tree species: data and models';
const USAGE = `usage: node build.mjs --stands FILE [--runs DIR] [PREDICTIONS.csv ...] [options]

  --stands FILE      GeoPackage with the register stands (the split file); every stand is on the map
  --runs DIR         model runs as they lie on the cluster: DIR/<stage>/<run>/ with *_stand_metrics.json,
                     *_stand_predictions_test.csv, *_stand_predictions_val*.csv and, if there, best_settings.json
                     or settings.json; manifest.json in DIR gives the run dates
  --stages A,B       keep only these stages of --runs on the page (folder names, tt_s1 covers tt_s1_seed0 …)
  PREDICTIONS.csv    stand predictions of one more model: an id column (or x, y in EPSG:3301), plus
                     score_MA … score_MUU or predicted; it is scored here against the register
  --model TEXT       name of that model (default: the first file name)
  --test FILE        CSV with an id column of test stands; every 5 km cell with such a stand is a test cell (repeatable)
  --val FILE         same for the validation set (repeatable)
                     both default to the prediction files of --runs
                     with test or val stands the split is rebuilt the way the training does it: the thesis test set
                     of Subregion2 and the cells around it are set apart, the other cells are train
                     without them the split column of the stands file is used as it is
  --pixels FILE      CSV with an id column (or x, y) and n_pixels: Sentinel-2 pixels per stand
                     (default: n_pixels of the prediction files)
  --subregions DIR   folder with the subregion shapefiles, to give each stand one subregion
  --real             keep the real stand age, development class and purity of the register. Without it they are
                     replaced by invented values (the same on every build) and the page says so. Never publish
                     a page built with --real
  --ndvi FILE        stand NDVI time series (columns id, date, ndvi), shown in the popups
  --mask DIR         forest mask assets from forest-mask.mjs (default assets/, skipped if missing)
  --stands-zoom N    zoom from which stand outlines replace the grid (default ${DEFAULT_STANDS_ZOOM})
  --levels LIST      grid sizes and the zoom they start at (default ${DEFAULT_LEVELS})
  --title TEXT       page title
  --note TEXT        short explanation shown under the title
  --out FILE         output page (default index.html next to this script)`;

const GEO = loadBrowserCode();
const { SPECIES, LEST97, scoreMatrix, SPLIT } = GEO;
const CODES = SPECIES.map(s => s.code);

function readTable(path) {
  const lines = readFileSync(path, 'utf8').replace(/^﻿/, '').split(/\r?\n/).filter(l => l.trim());
  const sep = [',', ';', '\t'].reduce((best, s) => (lines[0].split(s).length > lines[0].split(best).length ? s : best), ',');
  const head = lines[0].split(sep).map(h => h.trim().replace(/^"|"$/g, '').toLowerCase());
  return { head, rows: lines.slice(1).map(l => l.split(sep)) };
}

function readIds(paths) {
  const ids = new Set();
  for (const path of paths) {
    const { head, rows } = readTable(path);
    const col = head.indexOf('id');
    if (col < 0) throw new Error(`${path} has no id column`);
    for (const row of rows) ids.add(parseFloat(row[col]));
  }
  return ids;
}

function readStandValues(paths, stands, indexById, locator) {
  const values = new Map();
  let missing = 0;
  for (const path of paths) {
    const { head, rows } = readTable(path);
    const [ci, cx, cy, cn, cp] = ['id', 'x', 'y', 'n_pixels', 'predicted'].map(name => head.indexOf(name));
    const scoreCols = CODES.map(code => head.indexOf(`score_${code.toLowerCase()}`));
    const hasScores = scoreCols.some(c => c >= 0);
    if (ci < 0 && (cx < 0 || cy < 0)) throw new Error(`${path} needs an id column or x and y`);
    const valueOf = row => {
      let p = null;
      if (hasScores) {
        p = scoreCols.map(c => (c >= 0 ? parseFloat(row[c]) || 0 : 0));
        const total = p.reduce((s, v) => s + v, 0);
        p = total > 0 ? p.map(v => v / total) : null;
      } else if (cp >= 0) {
        const k = CODES.indexOf(String(row[cp]).trim().toUpperCase());
        p = k < 0 ? null : CODES.map((_, c) => (c === k ? 1 : 0));
      }
      const pixels = cn >= 0 && Number.isFinite(parseFloat(row[cn])) ? Math.round(parseFloat(row[cn])) : null;
      return { p, pixels };
    };
    if (ci >= 0) {
      for (const row of rows) {
        const i = indexById.get(parseFloat(row[ci])) ?? -1;
        if (i < 0) missing += 1;
        else values.set(i, valueOf(row));
      }
      continue;
    }
    const points = rows.map(row => [parseFloat(row[cx]), parseFloat(row[cy])]);
    GEO.locatePoints(points, stands, locator, new Set(values.keys())).forEach((i, r) => {
      if (i < 0) missing += 1;
      else values.set(i, valueOf(rows[r]));
    });
  }
  return { values, missing };
}

const NDVI_MIN = -0.2;
const CHAR_ZERO = 40;
const TYPICAL_BIN_DAYS = 15;

const dayOfYear = date => {
  const d = new Date(`${date.slice(0, 10)}T00:00:00Z`);
  return Math.round((d - Date.UTC(d.getUTCFullYear(), 0, 1)) / 864e5) + 1;
};

function readNdvi(path) {
  const { head, rows } = readTable(path);
  const [ci, cd, cv] = ['id', 'date', 'ndvi'].map(name => head.indexOf(name));
  if (ci < 0 || cd < 0 || cv < 0) throw new Error(`${path} needs columns id, date, ndvi`);
  const series = new Map();
  for (const cells of rows) {
    const id = parseFloat(cells[ci]), value = parseFloat(cells[cv]);
    if (!Number.isFinite(id) || !Number.isFinite(value)) continue;
    if (!series.has(id)) series.set(id, []);
    series.get(id).push([dayOfYear(cells[cd].trim()), value]);
  }
  const encoded = new Map();
  for (const [id, pairs] of series) {
    pairs.sort((a, b) => a[0] - b[0]);
    encoded.set(id, pairs.map(([doy, v]) => String.fromCharCode(
      CHAR_ZERO + Math.round(doy / 2),
      CHAR_ZERO + Math.max(0, Math.min(120, Math.round((v - NDVI_MIN) * 100))),
    )).join(''));
  }
  return { series, encoded };
}

function typicalNdvi(series, stands) {
  const bins = CODES.map(() => new Map());
  for (const stand of stands) {
    const target = CODES.indexOf(stand.target);
    if (target < 0 || !series.has(stand.id)) continue;
    for (const [doy, v] of series.get(stand.id)) {
      const bin = Math.floor(doy / TYPICAL_BIN_DAYS);
      if (!bins[target].has(bin)) bins[target].set(bin, []);
      bins[target].get(bin).push(v);
    }
  }
  const median = list => {
    const sorted = [...list].sort((a, b) => a - b);
    const mid = sorted.length >> 1;
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  };
  return bins.map(byBin => [...byBin].filter(([, v]) => v.length >= 5).sort((a, b) => a[0] - b[0])
    .map(([bin, v]) => [bin * TYPICAL_BIN_DAYS + TYPICAL_BIN_DAYS / 2, Math.round(median(v) * 1000) / 1000]));
}

function readMask(dir) {
  const info = JSON.parse(readFileSync(join(dir, 'forest_mask.json'), 'utf8'));
  const asDataUrl = file => `data:image/png;base64,${readFileSync(join(dir, file)).toString('base64')}`;
  return {
    attribution: info.attribution,
    source: info.source,
    border: info.border,
    overlay: { ...info.overlay, image: asDataUrl(info.overlay.image) },
    share: { ...info.share, image: asDataUrl(info.share.image) },
  };
}

function render(data, title) {
  const read = file => readFileSync(join(HERE, file), 'utf8');
  const json = JSON.stringify(data).replace(/<\//g, '<\\/');
  return read('template.html')
    .replace('{{title}}', () => title)
    .replace('{{style}}', () => read('style.css').trim())
    .replace('{{page}}', () => PAGE_SCRIPTS.map(read).join('\n'))
    .replace('{{map}}', () => MAP_SCRIPTS.map(read).join('\n'))
    .replace('{{data}}', () => json);
}

function keepStages(found, list) {
  if (!list) return found;
  const wanted = list.split(',').map(name => name.trim()).filter(Boolean);
  const known = new Set(found.map(run => run.stage));
  const unknown = wanted.filter(name => !known.has(name));
  if (unknown.length) throw new Error(`--stages: no such stage: ${unknown.join(', ')} (there are ${[...known].join(', ')})`);
  return found.filter(run => wanted.includes(run.stage));
}

function findRuns(dir) {
  if (!dir) return [];
  const manifest = existsSync(join(dir, 'manifest.json')) ? JSON.parse(readFileSync(join(dir, 'manifest.json'), 'utf8')) : [];
  const times = new Map(manifest.map(f => [f.path, f.mtime]));
  const folders = path => readdirSync(path, { withFileTypes: true }).filter(d => d.isDirectory()).map(d => d.name).sort();
  const found = [];
  for (const stage of folders(dir)) {
    for (const run of folders(join(dir, stage))) {
      const folder = join(dir, stage, run);
      const files = readdirSync(folder);
      const metrics = files.find(f => f.endsWith('_stand_metrics.json'));
      if (!metrics) continue;
      const seed = stage.match(/_seed(\d+)$/);
      found.push({
        stage: seed ? stage.slice(0, seed.index) : stage,
        name: seed ? `${run} seed ${seed[1]}` : run,
        folder,
        metrics: join(folder, metrics),
        time: times.get(`${stage}/${run}/${metrics}`) ?? Math.round(statSync(join(folder, metrics)).mtimeMs / 1000),
        test: files.filter(f => /_stand_predictions_test\.csv$/.test(f)).map(f => join(folder, f)),
        val: files.filter(f => /_stand_predictions_val\w*\.csv$/.test(f)).map(f => join(folder, f)),
        settings: ['best_settings.json', 'settings.json'].map(f => join(folder, f)).find(existsSync) ?? null,
      });
    }
  }
  return found;
}

const round = (v, digits = 4) => Math.round(v * 10 ** digits) / 10 ** digits;

function officialMetrics(path) {
  const raw = JSON.parse(readFileSync(path, 'utf8'));
  const metrics = {};
  for (const [key, m] of Object.entries(raw)) {
    const split = key.startsWith('val') ? 'val' : key;
    metrics[split] = Object.fromEntries(METRIC_KEYS.map(k => [k, k === 'n_stands' ? m[k] : round(m[k])]));
    metrics[split].per_class = CODES.map(code => {
      const c = m.per_class?.[code];
      return c ? [round(c.precision), round(c.recall), round(c['f1-score']), c.support] : [0, 0, 0, 0];
    });
  }
  return metrics;
}

function scoredMetrics(stands, values) {
  const metrics = {};
  for (const [split, code] of [['val', SPLIT.val], ['test', SPLIT.test]]) {
    const matrix = CODES.map(() => CODES.map(() => 0));
    for (const [i, { p }] of values) {
      const target = CODES.indexOf(stands[i].target);
      if (!p || target < 0 || stands[i].splitCode !== code) continue;
      matrix[target][p.indexOf(Math.max(...p))] += 1;
    }
    const scored = scoreMatrix(matrix, CODES.indexOf('MUU'));
    if (!scored.n_stands) continue;
    metrics[split] = Object.fromEntries(METRIC_KEYS.map(k => [k, k === 'n_stands' ? scored[k] : round(scored[k])]));
    metrics[split].per_class = scored.per_class.map(([precision, recall, f1, support]) => [round(precision), round(recall), round(f1), support]);
  }
  return metrics;
}

function runSettings(path) {
  if (!path) return null;
  const raw = JSON.parse(readFileSync(path, 'utf8'));
  return { model: raw.model_name ?? null, balancing: raw.balancing ?? null, members: raw.members ?? null };
}

function encodeRun(values, evaluated) {
  const blank = ' '.repeat(CODES.length);
  return evaluated.map(i => {
    const p = values.get(i)?.p;
    if (!p) return blank;
    const steps = p.map(v => Math.round(v * CHAR_STEPS));
    const top = p.indexOf(Math.max(...p));
    const rival = Math.max(...steps.filter((_, k) => k !== top));
    if (steps[top] <= rival) steps[top] = rival + 1;
    return steps.map(v => String.fromCharCode(CHAR_BASE + v)).join('');
  }).join('');
}

function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      stands: { type: 'string' },
      runs: { type: 'string' },
      stages: { type: 'string' },
      model: { type: 'string' },
      test: { type: 'string', multiple: true, default: [] },
      val: { type: 'string', multiple: true, default: [] },
      pixels: { type: 'string' },
      subregions: { type: 'string' },
      real: { type: 'boolean', default: false },
      ndvi: { type: 'string' },
      mask: { type: 'string', default: join(HERE, 'assets') },
      levels: { type: 'string', default: DEFAULT_LEVELS },
      'stands-zoom': { type: 'string', default: String(DEFAULT_STANDS_ZOOM) },
      title: { type: 'string', default: DEFAULT_TITLE },
      note: { type: 'string' },
      out: { type: 'string', default: join(HERE, 'index.html') },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (values.help || !values.stands) {
    console.log(USAGE);
    return;
  }

  const stands = readStands(values.stands, GEO);
  if (!values.real) for (const stand of stands) Object.assign(stand, GEO.inventedFacts(GEO.seeded(stand.id)));
  const indexById = new Map(stands.map((s, i) => [s.id, i]));
  const locator = GEO.standLocator(stands);
  const found = keepStages(findRuns(values.runs), values.stages);
  const splitSource = GEO.assignSplits(stands, {
    test: readIds(values.test.length ? values.test : found.flatMap(r => r.test)),
    val: readIds(values.val.length ? values.val : found.flatMap(r => r.val)),
  });
  GEO.assignSubregions(stands, values.subregions ? readSubregions(values.subregions, GEO, (lat, lng) => LEST97.fromLatLng(lat, lng)) : []);

  let unmatched = 0;
  const runs = found.map(run => {
    const read = readStandValues([...run.val, ...run.test], stands, indexById, locator);
    unmatched += read.missing;
    return {
      key: `${run.stage}/${run.name}`, stage: run.stage, name: run.name, time: run.time, metrics: officialMetrics(run.metrics),
      settings: runSettings(run.settings), values: read.values,
    };
  });
  if (positionals.length) {
    const read = readStandValues(positionals, stands, indexById, locator);
    unmatched += read.missing;
    const name = values.model || basename(positionals[0]).replace(/\.csv$/, '');
    runs.push({
      key: `files/${name}`, stage: 'files', name, time: Math.round(statSync(positionals[0]).mtimeMs / 1000),
      metrics: scoredMetrics(stands, read.values), settings: null, values: read.values,
    });
  }
  const evaluated = [...new Set(runs.flatMap(run => [...run.values].filter(([, v]) => v.p).map(([i]) => i)))].sort((a, b) => a - b);

  const pixels = values.pixels ? readStandValues([values.pixels], stands, indexById, locator) : null;
  const fallbackPixels = new Map();
  for (const run of runs) {
    for (const [i, v] of run.values) if (v.pixels !== null && !fallbackPixels.has(i)) fallbackPixels.set(i, v.pixels);
  }
  const hasPixels = Boolean(pixels) || fallbackPixels.size > 0;
  const ndvi = values.ndvi ? readNdvi(values.ndvi) : null;

  const levels = values.levels.split(',').map(spec => {
    const [cell, minZoom] = spec.split(':').map(Number);
    return { cell, minZoom };
  });
  levels.push({ cell: levels[levels.length - 1].cell, minZoom: Number(values['stands-zoom']), stands: true });

  const rows = stands.map((stand, i) => GEO.standRecord(stand, pixels?.values.get(i)?.pixels ?? fallbackPixels.get(i) ?? null, ndvi?.encoded.get(stand.id) ?? null));

  const mask = existsSync(join(values.mask, 'forest_mask.json')) ? readMask(values.mask) : null;
  mkdirSync(dirname(values.out), { recursive: true });
  const outlines = JSON.stringify(rows.map(row => row[0]));
  const outlineFile = `${basename(values.out).replace(/\.[^.]+$/, '')}-outlines.js`;
  writeFileSync(join(dirname(values.out), outlineFile), `standGeometry(JSON.parse('${outlines}'));\n`);
  for (const row of rows) row[0] = null;
  const geometry = `${outlineFile}?v=${createHash('sha1').update(outlines).digest('hex').slice(0, 8)}`;
  writeFileSync(values.out, render({
    title: values.title, note: values.note ?? null, invented: !values.real, levels, geometry, stands: rows, hasPixels, splitSource, evaluated,
    runs: runs.map(({ values: predictions, ...run }) => ({ ...run, pred: encodeRun(predictions, evaluated) })),
    ndviTypical: ndvi ? typicalNdvi(ndvi.series, stands) : null, mask,
  }, values.title));

  const bySplit = Object.keys(SPLIT).map(name => `${name} ${stands.filter(s => s.splitCode === SPLIT[name]).length.toLocaleString('en')}`).join(', ');
  console.log(`${stands.length.toLocaleString('en')} stands: ${bySplit}`);
  console.log(`split: ${splitSource}`);
  console.log(values.real ? 'private page: age, development class and purity are the real register values, do not publish it' : 'public page: age, development class and purity are invented');
  if (runs.length) console.log(`${runs.length} runs in ${new Set(runs.map(r => r.stage)).size} stages, ${evaluated.length.toLocaleString('en')} stands with a prediction, ${unmatched} rows not matched to a stand`);
  if (pixels) console.log(`pixel counts: ${pixels.values.size.toLocaleString('en')} stands, ${pixels.missing} rows not matched to a stand`);
  if (ndvi) console.log(`NDVI series: ${ndvi.encoded.size.toLocaleString('en')} stands in the file`);
  console.log(`-> ${values.out} and ${outlineFile} next to it: the page needs both files`);
}

main();
