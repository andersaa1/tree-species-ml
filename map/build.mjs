import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { parseArgs } from 'node:util';
import { decodePng } from './png.mjs';
import { HERE, NO_DATA, loadBrowserCode } from './shared.mjs';

const BROWSER_SCRIPTS = ['species.js', 'grid.js', 'trees.js', 'app.js'];
const DEFAULT_LEVELS = '10000:0,5000:8,2500:9,1000:10,500:11,250:12';
const FOREST_THRESHOLD = 0.5;
const USAGE = `usage: node build.mjs PREDICTIONS.csv [...] [options]

  PREDICTIONS.csv    pixel predictions (x, y, score_*) or, with --stands, stand predictions (id, n_pixels, score_*)
  --stands FILE      GeoPackage with the stand polygons, to place stand predictions at the stand centres
  --id-column NAME   stand id column in the GeoPackage (default id_left)
  --mask DIR         forest mask assets from forest-mask.mjs (default assets/, skipped if missing)
  --levels LIST      grid sizes and the zoom they start at (default ${DEFAULT_LEVELS})
  --label TEXT       name of the dataset shown on the map (default: model name from the file name)
  --out FILE         output page (default index.html next to this script)`;

const { SPECIES, SPECIES_CODES, aggregateCells, PredictionCsv } = loadBrowserCode();

function readCsv(path) {
  const [head, ...lines] = readFileSync(path, 'utf8').split(/\r?\n/).filter(Boolean);
  const columns = head.split(',');
  return lines.map(line => Object.fromEntries(line.split(',').map((v, i) => [columns[i], v])));
}

function standCentres(gpkg, idColumn) {
  const db = new DatabaseSync(gpkg, { readOnly: true });
  const { table, column } = db.prepare("SELECT table_name AS 'table', column_name AS 'column' FROM gpkg_geometry_columns").get();
  const rows = db.prepare(
    `SELECT f."${idColumn}" AS id, (r.minx + r.maxx) / 2 AS x, (r.miny + r.maxy) / 2 AS y
     FROM "rtree_${table}_${column}" r JOIN "${table}" f ON f.fid = r.id`,
  ).all();
  db.close();
  return new Map(rows.map(r => [Math.round(Number(r.id)), [r.x, r.y]]));
}

function standPoints(paths, centres) {
  const points = [];
  let missing = 0;
  for (const path of paths) {
    for (const row of readCsv(path)) {
      const centre = centres.get(Math.round(Number(row.id)));
      if (!centre) { missing += 1; continue; }
      const p = SPECIES_CODES.map(code => Number(row[`score_${code}`]) || 0);
      points.push({ x: centre[0], y: centre[1], w: Number(row.n_pixels) || 1, p });
    }
  }
  return { points, missing };
}

function pixelPoints(paths) {
  const points = [];
  let missing = 0;
  for (const path of paths) {
    const parsed = PredictionCsv.parse(readFileSync(path, 'utf8'));
    points.push(...parsed.points);
    missing += parsed.skipped;
  }
  return { points, missing };
}

function readMask(dir) {
  const info = JSON.parse(readFileSync(join(dir, 'forest_mask.json'), 'utf8'));
  const asDataUrl = file => `data:image/png;base64,${readFileSync(join(dir, file)).toString('base64')}`;
  const share = decodePng(readFileSync(join(dir, info.share.image)));
  const shareAt = (x, y) => {
    const col = Math.floor((x - info.share.origin[0]) / info.share.step);
    const row = Math.floor((info.share.origin[1] - y) / info.share.step);
    if (col < 0 || row < 0 || col >= share.width || row >= share.height) return null;
    const v = share.data[row * share.width + col];
    return v === NO_DATA ? null : v / 250;
  };
  const embedded = {
    attribution: info.attribution,
    source: info.source,
    border: info.border,
    overlay: { ...info.overlay, image: asDataUrl(info.overlay.image) },
    share: { ...info.share, image: asDataUrl(info.share.image) },
  };
  return { embedded, shareAt };
}

function render(data) {
  const read = file => readFileSync(join(HERE, file), 'utf8');
  const json = JSON.stringify(data).replace(/<\//g, '<\\/');
  return read('template.html')
    .replace('{{style}}', () => read('style.css').trim())
    .replace('{{script}}', () => BROWSER_SCRIPTS.map(read).join('\n'))
    .replace('{{data}}', () => json);
}

function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      stands: { type: 'string' },
      'id-column': { type: 'string', default: 'id_left' },
      mask: { type: 'string', default: join(HERE, 'assets') },
      levels: { type: 'string', default: DEFAULT_LEVELS },
      label: { type: 'string' },
      out: { type: 'string', default: join(HERE, 'index.html') },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (values.help || !positionals.length) {
    console.log(USAGE);
    process.exit(values.help ? 0 : 2);
  }

  const byStand = Boolean(values.stands);
  let { points, missing } = byStand
    ? standPoints(positionals, standCentres(values.stands, values['id-column']))
    : pixelPoints(positionals);

  const mask = existsSync(join(values.mask, 'forest_mask.json')) ? readMask(values.mask) : null;
  let outside = 0;
  if (mask && !byStand) {
    const kept = points.filter(p => (mask.shareAt(p.x, p.y) ?? 0) >= FOREST_THRESHOLD);
    outside = points.length - kept.length;
    points = kept;
  }

  const levels = values.levels.split(',').map(spec => {
    const [cell, minZoom] = spec.split(':').map(Number);
    return { cell, minZoom };
  });
  const cells = Object.fromEntries(levels.map(({ cell }) => [cell, aggregateCells(points, cell, SPECIES.length)]));
  const label = values.label || basename(positionals[0]).replace(/_mean_proba.*|\.csv$/g, '');

  mkdirSync(dirname(values.out), { recursive: true });
  writeFileSync(values.out, render({
    levels,
    dataset: { label, unit: byStand ? 'stand' : 'pixel', count: points.length, cells },
    mask: mask?.embedded ?? null,
  }));

  const sizes = levels.map(({ cell }) => `${cell} m: ${cells[cell].length}`).join(', ');
  console.log(`${points.length} ${byStand ? 'stands' : 'pixels'} used, ${missing} skipped, ${outside} outside forest`);
  console.log(`cells ${sizes}`);
  console.log(`-> ${values.out}`);
}

main();
