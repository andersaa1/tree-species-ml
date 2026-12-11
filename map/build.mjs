import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { parseArgs } from 'node:util';
import { decodePng } from './png.mjs';
import { HERE, NO_DATA, loadBrowserCode } from './shared.mjs';

const BROWSER_SCRIPTS = ['species.js', 'grid.js', 'trees.js', 'app.js'];
const DEFAULT_LEVELS = '10000:0,5000:8,2500:9,1000:10,500:11,250:12';
const FOREST_THRESHOLD = 0.5;
const EMPTY_LABEL = 'no predictions yet';
const USAGE = `usage: node build.mjs [PREDICTIONS.csv ...] [options]

  PREDICTIONS.csv    pixel predictions: x, y (EPSG:3301) or lon, lat, plus score_MA … score_MUU or predicted
                     without a file the page only has the forest mask and the upload button
  --mask DIR         forest mask assets from forest-mask.mjs (default assets/, skipped if missing)
  --keep-all         do not drop points outside the forest mask
  --unit WORD        what one row is, shown in the popups (default pixel)
  --levels LIST      grid sizes and the zoom they start at (default ${DEFAULT_LEVELS})
  --label TEXT       name of the dataset shown on the map (default: the first file name)
  --out FILE         output page (default index.html next to this script)`;

const { SPECIES, aggregateCells, PredictionCsv } = loadBrowserCode();

function readPoints(paths) {
  const points = [];
  let skipped = 0;
  for (const path of paths) {
    const parsed = PredictionCsv.parse(readFileSync(path, 'utf8'));
    points.push(...parsed.points);
    skipped += parsed.skipped;
  }
  return { points, skipped };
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
      mask: { type: 'string', default: join(HERE, 'assets') },
      levels: { type: 'string', default: DEFAULT_LEVELS },
      label: { type: 'string' },
      'keep-all': { type: 'boolean', default: false },
      unit: { type: 'string', default: 'pixel' },
      out: { type: 'string', default: join(HERE, 'index.html') },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (values.help) {
    console.log(USAGE);
    return;
  }

  let { points, skipped } = readPoints(positionals);
  const mask = existsSync(join(values.mask, 'forest_mask.json')) ? readMask(values.mask) : null;
  let outside = 0;
  if (mask && !values['keep-all']) {
    const kept = points.filter(p => (mask.shareAt(p.x, p.y) ?? 0) >= FOREST_THRESHOLD);
    outside = points.length - kept.length;
    points = kept;
  }

  const levels = values.levels.split(',').map(spec => {
    const [cell, minZoom] = spec.split(':').map(Number);
    return { cell, minZoom };
  });
  const cells = Object.fromEntries(levels.map(({ cell }) => [cell, aggregateCells(points, cell, SPECIES.length)]));
  const label = values.label || (positionals.length ? basename(positionals[0]).replace(/\.csv$/, '') : EMPTY_LABEL);

  mkdirSync(dirname(values.out), { recursive: true });
  writeFileSync(values.out, render({
    levels,
    dataset: { label, unit: values.unit, count: points.length, cells },
    mask: mask?.embedded ?? null,
  }));

  const sizes = levels.map(({ cell }) => `${cell} m: ${cells[cell].length}`).join(', ');
  console.log(`${points.length} ${values.unit}s used, ${skipped} rows skipped, ${outside} outside forest`);
  console.log(`cells ${sizes}`);
  console.log(`-> ${values.out}`);
}

main();
