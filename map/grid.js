const LEST97 = (() => {
  const a = 6378137;
  const f = 1 / 298.257222101;
  const e = Math.sqrt(2 * f - f * f);
  const rad = d => d * Math.PI / 180;
  const deg = r => r * 180 / Math.PI;
  const lat1 = rad(59 + 1 / 3), lat2 = rad(58), lat0 = rad(57.517553930555555), lon0 = rad(24);
  const x0 = 500000, y0 = 6375000;
  const m = p => Math.cos(p) / Math.sqrt(1 - (e * Math.sin(p)) ** 2);
  const t = p => {
    const s = e * Math.sin(p);
    return Math.tan(Math.PI / 4 - p / 2) / ((1 - s) / (1 + s)) ** (e / 2);
  };
  const n = (Math.log(m(lat1)) - Math.log(m(lat2))) / (Math.log(t(lat1)) - Math.log(t(lat2)));
  const F = m(lat1) / (n * t(lat1) ** n);
  const rho0 = a * F * t(lat0) ** n;

  function toLatLng(x, y) {
    const dx = x - x0, dy = rho0 - (y - y0);
    const ts = (Math.hypot(dx, dy) / (a * F)) ** (1 / n);
    let phi = Math.PI / 2 - 2 * Math.atan(ts);
    for (let i = 0; i < 8; i++) {
      const s = e * Math.sin(phi);
      phi = Math.PI / 2 - 2 * Math.atan(ts * ((1 - s) / (1 + s)) ** (e / 2));
    }
    return [deg(phi), deg(Math.atan2(dx, dy) / n + lon0)];
  }

  function fromLatLng(lat, lng) {
    const rho = a * F * t(rad(lat)) ** n;
    const theta = n * (rad(lng) - lon0);
    return [x0 + rho * Math.sin(theta), y0 + rho0 - rho * Math.cos(theta)];
  }

  return { toLatLng, fromLatLng };
})();

function aggregateCells(points, cell, nClasses) {
  const cells = new Map();
  for (const { x, y, w, p } of points) {
    const ix = Math.floor(x / cell), iy = Math.floor(y / cell);
    const key = `${ix},${iy}`;
    let c = cells.get(key);
    if (!c) cells.set(key, (c = { ix, iy, n: 0, w: 0, sum: new Array(nClasses).fill(0) }));
    c.n += 1;
    c.w += w;
    for (let i = 0; i < nClasses; i++) c.sum[i] += p[i] * w;
  }
  return [...cells.values()].map(c => [c.ix, c.iy, c.n, c.sum.map(v => Math.round(v / c.w * 1000) / 1000)]);
}

function cellRing(ix, iy, cell) {
  const x = ix * cell, y = iy * cell;
  return [[x, y], [x + cell, y], [x + cell, y + cell], [x, y + cell]].map(([px, py]) => LEST97.toLatLng(px, py));
}

class ForestShare {
  constructor(info) {
    this.info = info;
    this.values = null;
  }

  async load() {
    const img = new Image();
    img.src = this.info.image;
    await img.decode();
    const canvas = document.createElement('canvas');
    canvas.width = img.width;
    canvas.height = img.height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    const rgba = ctx.getImageData(0, 0, img.width, img.height).data;
    this.values = new Uint8Array(img.width * img.height);
    for (let i = 0; i < this.values.length; i++) this.values[i] = rgba[i * 4];
    this.width = img.width;
    this.height = img.height;
  }

  value(col, row) {
    if (!this.values || col < 0 || row < 0 || col >= this.width || row >= this.height) return 255;
    return this.values[row * this.width + col];
  }

  index(x, y) {
    const { origin, step } = this.info;
    return [Math.floor((x - origin[0]) / step), Math.floor((origin[1] - y) / step)];
  }

  at(x, y) {
    const v = this.value(...this.index(x, y));
    return v === 255 ? null : v / 250;
  }

  ofCell(ix, iy, cell) {
    const step = this.info.step;
    const [col0, row1] = this.index(ix * cell, iy * cell);
    const k = Math.max(1, Math.round(cell / step));
    let sum = 0, count = 0;
    for (let r = row1 - k + 1; r <= row1; r++) {
      for (let c = col0; c < col0 + k; c++) {
        const v = this.value(c, r);
        if (v !== 255) { sum += v / 250; count += 1; }
      }
    }
    return count ? sum / count : null;
  }
}

const PredictionCsv = (() => {
  const normalize = s => s.trim().replace(/^"|"$/g, '').toLowerCase().replace(/[_-]+/g, ' ').replace(/\s+/g, ' ');
  const SCORE_PREFIX = /^(score|scores|prob|proba|probability|p) /;
  const COORDS = [
    { x: ['x', 'easting', 'x 3301'], y: ['y', 'northing', 'y 3301'] },
    { x: ['lon', 'lng', 'long', 'longitude'], y: ['lat', 'latitude'] },
  ];
  const LABEL_COLUMNS = ['predicted', 'prediction', 'pred', 'species', 'class', 'label', 'predicted class', 'predicted species'];
  const WEIGHT_COLUMNS = ['n pixels', 'pixels', 'weight', 'w'];

  function splitter(header) {
    return [',', ';', '\t'].reduce((best, s) => (header.split(s).length > header.split(best).length ? s : best), ',');
  }

  function parse(text) {
    const codes = SPECIES_CODES;
    const lines = text.split(/\r?\n/).filter(l => l.trim());
    if (lines.length < 2) throw new Error('the file has no data rows');
    const sep = splitter(lines[0]);
    const head = lines[0].split(sep).map(normalize);
    const num = v => parseFloat(sep === ';' ? v.replace(',', '.') : v);
    const col = names => head.findIndex(h => names.includes(h));
    const classOf = name => SPECIES_ALIASES[normalize(name)];

    const coords = COORDS.map(c => [col(c.x), col(c.y)]).find(([x, y]) => x >= 0 && y >= 0);
    if (!coords) {
      throw new Error(head.includes('id')
        ? 'the file has stand ids but no coordinates: add x, y (EPSG:3301) or lon, lat columns'
        : 'no coordinate columns found: use x, y (EPSG:3301) or lon, lat');
    }

    const scoreCols = codes.map(code => head.findIndex(h => classOf(h.replace(SCORE_PREFIX, '')) === code && !LABEL_COLUMNS.includes(h)));
    const hasScores = scoreCols.some(i => i >= 0);
    const labelCol = col(LABEL_COLUMNS);
    if (!hasScores && labelCol < 0) {
      throw new Error('no prediction columns found: add score_MA … score_MUU or a predicted column');
    }
    const weightCol = col(WEIGHT_COLUMNS);

    const points = [];
    let skipped = 0;
    for (let r = 1; r < lines.length; r++) {
      const cells = lines[r].split(sep);
      let x = num(cells[coords[0]]), y = num(cells[coords[1]]);
      if (!Number.isFinite(x) || !Number.isFinite(y)) { skipped += 1; continue; }
      if (Math.abs(x) <= 180 && Math.abs(y) <= 90) [x, y] = LEST97.fromLatLng(y, x);

      let p;
      if (hasScores) {
        p = scoreCols.map(i => (i >= 0 ? num(cells[i]) || 0 : 0));
        const total = p.reduce((s, v) => s + v, 0);
        if (!(total > 0)) { skipped += 1; continue; }
        p = p.map(v => v / total);
      } else {
        const k = codes.indexOf(classOf(cells[labelCol] || ''));
        if (k < 0) { skipped += 1; continue; }
        p = codes.map((_, i) => (i === k ? 1 : 0));
      }
      const w = weightCol >= 0 ? num(cells[weightCol]) : 1;
      points.push({ x, y, w: Number.isFinite(w) && w > 0 ? w : 1, p });
    }
    if (!points.length) throw new Error('no usable rows in the file');
    return { points, skipped, scores: hasScores };
  }

  return { parse };
})();
