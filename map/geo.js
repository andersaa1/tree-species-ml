const GEO_BUCKET = 1000;
const SIMPLIFY_TOLERANCE = 3;
const SPLIT = { train: 0, val: 1, test: 2, thesis: 3, buffer: 4 };
const DEV_CODES = 'SANLKVY';
const THESIS_SUBREGION = 'Subregion2';
const STAND_COLUMNS = {
  id: 'id_left', target: 'target', code: 'peapuuliik', age: 'vanus', area: 'pindala', purity: 'osakaal',
  dev: 'arengukl_k', group: 'group', split: 'dataset_split', subregion: 'subregion',
};

function readWkbRings(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const envelope = [0, 32, 48, 48, 64][(bytes[3] >> 1) & 7];
  let o = 8 + envelope;
  const rings = [];
  const readGeometry = () => {
    const le = bytes[o] === 1;
    const u32 = () => { const v = view.getUint32(o, le); o += 4; return v; };
    const f64 = () => { const v = view.getFloat64(o, le); o += 8; return v; };
    o += 1;
    const type = u32() % 1000;
    if (type === 6) {
      const parts = u32();
      for (let i = 0; i < parts; i++) readGeometry();
      return;
    }
    if (type !== 3) throw new Error(`unsupported geometry type ${type}`);
    const count = u32();
    for (let r = 0; r < count; r++) {
      const n = u32();
      const ring = [];
      for (let k = 0; k < n; k++) ring.push([f64(), f64()]);
      if (r === 0) rings.push(ring);
    }
  };
  readGeometry();
  return rings;
}

function simplifyRing(ring, tolerance) {
  if (ring.length <= 4) return ring;
  const keep = new Uint8Array(ring.length);
  const last = ring.length - 1;
  let split = 1;
  ring.forEach(([x, y], i) => {
    if (Math.hypot(x - ring[0][0], y - ring[0][1]) > Math.hypot(ring[split][0] - ring[0][0], ring[split][1] - ring[0][1])) split = i;
  });
  keep[0] = keep[split] = keep[last] = 1;
  const stack = [[0, split], [split, last]];
  while (stack.length) {
    const [a, z] = stack.pop();
    const [ax, ay] = ring[a], [zx, zy] = ring[z];
    const len = Math.hypot(zx - ax, zy - ay) || 1;
    let worst = -1, far = 0;
    for (let i = a + 1; i < z; i++) {
      const d = Math.abs((zx - ax) * (ay - ring[i][1]) - (ax - ring[i][0]) * (zy - ay)) / len;
      if (d > far) { far = d; worst = i; }
    }
    if (far > tolerance) {
      keep[worst] = 1;
      stack.push([a, worst], [worst, z]);
    }
  }
  const out = ring.filter((_, i) => keep[i]);
  return out.length >= 4 ? out : ring;
}

function insideRings(rings, x, y) {
  let hit = false;
  for (const ring of rings) {
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [xi, yi] = ring[i], [xj, yj] = ring[j];
      if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) hit = !hit;
    }
  }
  return hit;
}

function interiorPoint(rings) {
  const ring = rings[0];
  let a = 0, cx = 0, cy = 0;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const cross = ring[j][0] * ring[i][1] - ring[i][0] * ring[j][1];
    a += cross;
    cx += (ring[j][0] + ring[i][0]) * cross;
    cy += (ring[j][1] + ring[i][1]) * cross;
  }
  if (a !== 0) {
    cx /= 3 * a;
    cy /= 3 * a;
    if (insideRings(rings, cx, cy)) return [cx, cy];
  } else {
    [cx, cy] = ring[0];
  }
  const xs = [];
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > cy) !== (yj > cy)) xs.push((xj - xi) * (cy - yi) / (yj - yi) + xi);
  }
  xs.sort((p, q) => p - q);
  let best = null;
  for (let k = 0; k + 1 < xs.length; k += 2) {
    if (!best || xs[k + 1] - xs[k] > best[1] - best[0]) best = [xs[k], xs[k + 1]];
  }
  return best ? [(best[0] + best[1]) / 2, cy] : ring[0];
}

function encodeRings(rings) {
  return rings.map(ring => {
    const flat = [];
    let px = 0, py = 0;
    for (const [x, y] of simplifyRing(ring, SIMPLIFY_TOLERANCE)) {
      const rx = Math.round(x), ry = Math.round(y);
      flat.push(rx - px, ry - py);
      px = rx;
      py = ry;
    }
    return flat;
  });
}

function standsSelect(table, column, present) {
  if (!present.has(STAND_COLUMNS.id)) throw new Error(`the stands file has no ${STAND_COLUMNS.id} column`);
  const fields = Object.entries(STAND_COLUMNS).filter(([, name]) => present.has(name));
  return `SELECT ${[`"${column}" AS geom`, ...fields.map(([key, name]) => `"${name}" AS "${key}"`)].join(', ')} FROM "${table}" ORDER BY rowid`;
}

function standsFromRows(rows, keepRings = true) {
  const byId = new Map();
  for (const { geom, split = null, subregion = null, ...attributes } of rows) {
    if (attributes.id === null || attributes.id === undefined) continue;
    let stand = byId.get(attributes.id);
    if (!stand) {
      const rings = readWkbRings(geom);
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (const ring of rings) {
        for (const [x, y] of ring) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
      }
      stand = {
        ...attributes, rings: keepRings ? rings : null, encoded: keepRings ? null : encodeRings(rings),
        box: [x0, y0, x1, y1], point: interiorPoint(rings), rows: [],
      };
      byId.set(attributes.id, stand);
    }
    stand.rows.push({ split, subregion });
  }
  return [...byId.values()];
}

function standLocator(stands) {
  const buckets = new Map();
  stands.forEach((stand, i) => {
    const [x0, y0, x1, y1] = stand.box;
    for (let bx = Math.floor(x0 / GEO_BUCKET); bx <= Math.floor(x1 / GEO_BUCKET); bx++) {
      for (let by = Math.floor(y0 / GEO_BUCKET); by <= Math.floor(y1 / GEO_BUCKET); by++) {
        const key = `${bx},${by}`;
        if (!buckets.has(key)) buckets.set(key, []);
        buckets.get(key).push(i);
      }
    }
  });
  const boxed = (x, y) => (buckets.get(`${Math.floor(x / GEO_BUCKET)},${Math.floor(y / GEO_BUCKET)}`) || []).filter(k => {
    const [x0, y0, x1, y1] = stands[k].box;
    return x >= x0 && x <= x1 && y >= y0 && y <= y1;
  });
  const at = (x, y) => {
    const i = boxed(x, y).find(k => insideRings(stands[k].rings, x, y));
    return i === undefined ? -1 : i;
  };
  return { at, boxed };
}

function locatePoints(points, stands, locator, taken) {
  const distance = (i, x, y) => Math.hypot(stands[i].point[0] - x, stands[i].point[1] - y);
  const found = new Int32Array(points.length).fill(-1);
  const claims = new Map();
  const loose = [];
  points.forEach(([x, y], r) => {
    const i = locator.at(x, y);
    const far = i < 0 ? 0 : distance(i, x, y);
    if (i < 0 || taken.has(i)) loose.push(r);
    else if (!claims.has(i)) claims.set(i, { r, far });
    else if (claims.get(i).far > far) { loose.push(claims.get(i).r); claims.set(i, { r, far }); }
    else loose.push(r);
  });
  for (const [i, { r }] of claims) {
    found[r] = i;
    taken.add(i);
  }
  for (const r of loose) {
    const [x, y] = points[r];
    const free = locator.boxed(x, y).filter(k => !taken.has(k));
    if (!free.length) continue;
    const i = free.reduce((best, k) => (distance(k, x, y) < distance(best, x, y) ? k : best));
    found[r] = i;
    taken.add(i);
  }
  return found;
}

function parseShp(bytes, name, toProjected) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const start = 108;
  const type = view.getInt32(start, true);
  if (type !== 5 && type !== 15 && type !== 25) throw new Error(`${name} is not a polygon shapefile`);
  const parts = view.getInt32(start + 36, true), count = view.getInt32(start + 40, true);
  const ring = [];
  for (let k = 0; k < count; k++) {
    const o = start + 44 + parts * 4 + k * 16;
    const x = view.getFloat64(o, true), y = view.getFloat64(o + 8, true);
    ring.push(Math.abs(x) <= 180 && Math.abs(y) <= 90 ? toProjected(y, x) : [x, y]);
  }
  return { name: name.replace(/\.shp$/i, ''), ring };
}

function assignSplits(stands, ids) {
  const sets = { val: new Set(ids.val), test: new Set(ids.test) };
  if (!sets.val.size && !sets.test.size) {
    for (const stand of stands) stand.splitCode = SPLIT[stand.rows[0].split] ?? SPLIT.train;
    return 'split column of the stands file';
  }
  const cellKey = stand => stand.group ?? `stand ${stand.id}`;
  const thesisCells = new Set();
  for (const stand of stands) {
    stand.thesis = stand.rows.some(r => r.split === 'test' && r.subregion === THESIS_SUBREGION);
    if (stand.thesis) thesisCells.add(cellKey(stand));
  }
  const cellOf = new Map(stands.map(s => [s.id, cellKey(s)]));
  const cellSplit = new Map();
  for (const name of ['val', 'test']) {
    for (const id of sets[name]) {
      const cell = cellOf.get(id);
      if (cell === undefined) continue;
      if (cellSplit.has(cell) && cellSplit.get(cell) !== SPLIT[name]) throw new Error(`5 km cell ${cell} has both val and test stands`);
      if (thesisCells.has(cell)) throw new Error(`5 km cell ${cell} has ${name} stands and thesis test stands`);
      cellSplit.set(cell, SPLIT[name]);
    }
  }
  for (const stand of stands) {
    stand.splitCode = stand.thesis ? SPLIT.thesis : thesisCells.has(cellKey(stand)) ? SPLIT.buffer : cellSplit.get(cellKey(stand)) ?? SPLIT.train;
  }
  return 'rebuilt from the 5 km cells of the val and test stands';
}

function assignSubregions(stands, outlines) {
  const ringOf = new Map(outlines.map(o => [o.name, o.ring]));
  for (const stand of stands) {
    const names = [...new Set(stand.rows.map(r => r.subregion).filter(Boolean))];
    const home = [...names].sort().find(name => ringOf.has(name) && insideRings([ringOf.get(name)], ...stand.point));
    const name = home ?? names[0] ?? '';
    stand.subregionNumber = Number(name.replace(/\D+/g, '')) || 0;
  }
}

function standRecord(stand, pixels = null, ndvi = null) {
  return [
    stand.encoded || encodeRings(stand.rings),
    [
      stand.id, SPECIES.findIndex(s => s.code === String(stand.target ?? '').toUpperCase()), stand.age ?? null,
      Number.isFinite(stand.area) ? Math.round(stand.area * 100) / 100 : null,
      stand.splitCode, stand.subregionNumber, stand.purity ?? null, (stand.dev ? DEV_CODES.indexOf(stand.dev) : -1),
      stand.code ?? null, pixels,
    ],
    ndvi,
    Math.round(stand.point[0]), Math.round(stand.point[1]),
  ];
}

function seeded(seed) {
  let a = Math.floor(seed) >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function inventedFacts(random) {
  const age = 1 + Math.floor(random() * 120);
  const dev = age < 5 ? 'S' : age < 15 ? 'N' : age < 30 ? 'L' : age < 60 ? 'K' : age < 80 ? 'V' : 'Y';
  return { age, dev, purity: 81 + Math.floor(random() * 20) };
}
