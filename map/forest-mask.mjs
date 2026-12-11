import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { fromFile } from 'geotiff';
import { encodePng } from './png.mjs';
import { FRAME, HERE, NO_DATA, SHARE_STEP, loadBrowserCode } from './shared.mjs';

const TREE_COVER = 10;
const MAX_SOURCE_DEGREES = 0.0004;
const ESTONIA = { south: 57.2, north: 60.0, west: 21.3, east: 28.6 };
const OVERLAY_STEP = 120;
const OVERLAY_COLOR = [46, 125, 50];
const EARTH_RADIUS = 6378137;
const ATTRIBUTION = 'Forest mask &copy; ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021); ' +
  'Estonian border &copy; OpenStreetMap contributors via geoBoundaries';

const { LEST97 } = loadBrowserCode();

async function readTile(path) {
  const tiff = await fromFile(path);
  const base = await tiff.getImage(0);
  const [west, north] = base.getOrigin();
  let image = base;
  for (let i = 1; i < await tiff.getImageCount(); i++) {
    const candidate = await tiff.getImage(i);
    if (base.getResolution()[0] * base.getWidth() / candidate.getWidth() > MAX_SOURCE_DEGREES) break;
    image = candidate;
  }
  const res = base.getResolution()[0] * base.getWidth() / image.getWidth();
  const col0 = Math.max(0, Math.floor((ESTONIA.west - west) / res));
  const col1 = Math.min(image.getWidth(), Math.ceil((ESTONIA.east - west) / res));
  const row0 = Math.max(0, Math.floor((north - ESTONIA.north) / res));
  const row1 = Math.min(image.getHeight(), Math.ceil((north - ESTONIA.south) / res));
  const [data] = await image.readRasters({ window: [col0, row0, col1, row1], samples: [0] });
  console.log(`${path}: ${col1 - col0}x${row1 - row0} px at ${(res * 111320).toFixed(0)} m`);
  return { data, res, west: west + col0 * res, north: north - row0 * res, width: col1 - col0, height: row1 - row0 };
}

function sample(tiles, lat, lng) {
  for (const t of tiles) {
    const col = Math.floor((lng - t.west) / t.res), row = Math.floor((t.north - lat) / t.res);
    if (col >= 0 && row >= 0 && col < t.width && row < t.height) return t.data[row * t.width + col];
  }
  return 0;
}

function buildMask(tiles) {
  const { minX, maxY, step, width, height } = FRAME;
  const mask = new Uint8Array(width * height);
  for (let row = 0; row < height; row++) {
    const y = maxY - (row + .5) * step;
    for (let col = 0; col < width; col++) {
      const [lat, lng] = LEST97.toLatLng(minX + (col + .5) * step, y);
      const cls = sample(tiles, lat, lng);
      mask[row * width + col] = cls === 0 ? NO_DATA : cls === TREE_COVER ? 1 : 0;
    }
  }
  return mask;
}

function borderRings(path) {
  const { features } = JSON.parse(readFileSync(path, 'utf8'));
  return features.flatMap(({ geometry }) => (geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates))
    .flat()
    .map(ring => ring.map(([lng, lat]) => LEST97.fromLatLng(lat, lng)));
}

function rasterizeInside(rings) {
  const { minX, maxY, step, width, height } = FRAME;
  const crossings = Array.from({ length: height }, () => []);
  for (const ring of rings) {
    for (let i = 0; i < ring.length - 1; i++) {
      const [x1, y1] = ring[i], [x2, y2] = ring[i + 1];
      if (y1 === y2) continue;
      const low = Math.min(y1, y2), high = Math.max(y1, y2);
      const first = Math.max(0, Math.floor((maxY - high) / step - 0.5));
      const last = Math.min(height - 1, Math.ceil((maxY - low) / step - 0.5));
      for (let row = first; row <= last; row++) {
        const y = maxY - (row + 0.5) * step;
        if (y < low || y >= high) continue;
        crossings[row].push(x1 + (y - y1) / (y2 - y1) * (x2 - x1));
      }
    }
  }
  const inside = new Uint8Array(width * height);
  crossings.forEach((xs, row) => {
    xs.sort((a, b) => a - b);
    for (let i = 0; i + 1 < xs.length; i += 2) {
      const from = Math.max(0, Math.ceil((xs[i] - minX) / step - 0.5));
      const to = Math.min(width - 1, Math.floor((xs[i + 1] - minX) / step - 0.5));
      inside.fill(1, row * width + from, row * width + to + 1);
    }
  });
  return inside;
}

function clipToBorder(mask, path) {
  const inside = rasterizeInside(borderRings(path));
  for (let i = 0; i < mask.length; i++) if (!inside[i]) mask[i] = NO_DATA;
  console.log(`clipped to ${path}: ${(inside.reduce((s, v) => s + v, 0) * FRAME.step ** 2 / 1e6).toFixed(0)} km² inside`);
}

function buildShare(mask) {
  const k = SHARE_STEP / FRAME.step;
  const width = FRAME.width / k, height = FRAME.height / k;
  const share = new Uint8Array(width * height);
  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      let forest = 0, known = 0;
      for (let r = row * k; r < (row + 1) * k; r++) {
        for (let c = col * k; c < (col + 1) * k; c++) {
          const v = mask[r * FRAME.width + c];
          if (v === NO_DATA) continue;
          known += 1;
          forest += v;
        }
      }
      share[row * width + col] = known ? Math.round(forest / known * 250) : NO_DATA;
    }
  }
  return { width, height, data: share };
}

const mercX = lng => EARTH_RADIUS * lng * Math.PI / 180;
const mercY = lat => EARTH_RADIUS * Math.log(Math.tan(Math.PI / 4 + lat * Math.PI / 360));
const latOf = y => (2 * Math.atan(Math.exp(y / EARTH_RADIUS)) - Math.PI / 2) * 180 / Math.PI;
const lngOf = x => x / EARTH_RADIUS * 180 / Math.PI;

function frameBounds() {
  const { minX, maxY, step, width, height } = FRAME;
  const maxX = minX + width * step, minY = maxY - height * step;
  const edge = [];
  for (let i = 0; i <= 100; i++) {
    const fx = minX + (maxX - minX) * i / 100, fy = minY + (maxY - minY) * i / 100;
    edge.push([fx, minY], [fx, maxY], [minX, fy], [maxX, fy]);
  }
  const ll = edge.map(([x, y]) => LEST97.toLatLng(x, y));
  return {
    south: Math.min(...ll.map(p => p[0])), north: Math.max(...ll.map(p => p[0])),
    west: Math.min(...ll.map(p => p[1])), east: Math.max(...ll.map(p => p[1])),
  };
}

function buildOverlay(mask) {
  const b = frameBounds();
  const x0 = mercX(b.west), y1 = mercY(b.north);
  const width = Math.ceil((mercX(b.east) - x0) / OVERLAY_STEP);
  const height = Math.ceil((y1 - mercY(b.south)) / OVERLAY_STEP);
  const pixels = new Uint8Array(width * height);
  for (let row = 0; row < height; row++) {
    const lat = latOf(y1 - (row + .5) * OVERLAY_STEP);
    for (let col = 0; col < width; col++) {
      const [x, y] = LEST97.fromLatLng(lat, lngOf(x0 + (col + .5) * OVERLAY_STEP));
      const c = Math.floor((x - FRAME.minX) / FRAME.step), r = Math.floor((FRAME.maxY - y) / FRAME.step);
      if (c >= 0 && r >= 0 && c < FRAME.width && r < FRAME.height && mask[r * FRAME.width + c] === 1) pixels[row * width + col] = 1;
    }
  }
  const bounds = [[latOf(y1 - height * OVERLAY_STEP), b.west], [b.north, lngOf(x0 + width * OVERLAY_STEP)]];
  return { width, height, data: pixels, bounds };
}

async function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      out: { type: 'string', default: join(HERE, 'assets') },
      border: { type: 'string' },
    },
  });
  if (!positionals.length) {
    console.error('usage: node forest-mask.mjs ESA_WorldCover_*.tif [--border estonia.geojson] [--out assets]');
    process.exit(2);
  }
  const tiles = [];
  for (const path of positionals) tiles.push(await readTile(path));

  const mask = buildMask(tiles);
  if (values.border) clipToBorder(mask, values.border);
  const share = buildShare(mask);
  const overlay = buildOverlay(mask);

  mkdirSync(values.out, { recursive: true });
  writeFileSync(join(values.out, 'forest_share.png'), encodePng({ ...share, colorType: 0 }));
  writeFileSync(join(values.out, 'forest_overlay.png'), encodePng({
    ...overlay, colorType: 3, palette: [[0, 0, 0], OVERLAY_COLOR], transparency: [0, 255],
  }));
  writeFileSync(join(values.out, 'forest_mask.json'), JSON.stringify({
    attribution: ATTRIBUTION,
    source: { name: 'ESA WorldCover 2021', url: 'https://esa-worldcover.org', license: 'CC BY 4.0', licenseUrl: 'https://creativecommons.org/licenses/by/4.0/' },
    border: values.border ? { name: 'OpenStreetMap via geoBoundaries', url: 'https://www.geoboundaries.org', license: 'ODbL', licenseUrl: 'https://opendatacommons.org/licenses/odbl/' } : null,
    overlay: { image: 'forest_overlay.png', bounds: overlay.bounds },
    share: { image: 'forest_share.png', origin: [FRAME.minX, FRAME.maxY], step: SHARE_STEP },
  }, null, 2));

  const known = mask.filter(v => v !== NO_DATA).length;
  const forest = mask.filter(v => v === 1).length;
  console.log(`tree cover ${(forest / known * 100).toFixed(1)}% of the frame -> ${values.out}`);
}

await main();
