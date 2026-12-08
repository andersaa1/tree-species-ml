const Trees = (() => {
  const W = 32, H = 40, FRAMES = 4;
  const WIND = [0, 1, 0, -1];
  const BARK = { o: '#2e1c0e', d: '#4a2e17', m: '#6b4423', l: '#8a5a32' };
  const BIRCH_BARK = { o: '#5d5950', d: '#b3ad9e', m: '#e2ded2', l: '#f7f5ef', k: '#2b2b2b' };
  const GREY_BARK = { o: '#34322d', d: '#64615a', m: '#86837a', l: '#a8a59b' };
  const SHADOW = 'rgba(0,0,0,0.16)';

  function mix(hex, to, a) {
    const rgb = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
    return '#' + rgb.map(v => Math.round(v + (to - v) * a).toString(16).padStart(2, '0')).join('');
  }

  function tones(base) {
    return { o: mix(base, 0, .58), d: mix(base, 0, .32), m: base, l: mix(base, 255, .3), h: mix(base, 255, .58) };
  }

  function hash(x, y, s) {
    let h = (x * 374761393 + y * 668265263 + s * 1442695041) | 0;
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }

  class Sprite {
    constructor(frame) {
      this.frame = frame;
      this.color = Array.from({ length: H }, () => Array(W).fill(null));
      this.foliage = Array.from({ length: H }, () => Array(W).fill(null));
    }

    inside(x, y) {
      return x >= 0 && x < W && y >= 0 && y < H;
    }

    put(x, y, color) {
      if (!this.inside(x, y)) return;
      this.color[y][x] = color;
      this.foliage[y][x] = null;
    }

    leaf(x, y, palette, tone) {
      if (!this.inside(x, y)) return;
      this.color[y][x] = palette[tone];
      this.foliage[y][x] = { palette, tone };
    }

    wind(y, top) {
      return y < top ? WIND[this.frame] : 0;
    }

    shimmer(tone, x, y, rate) {
      const r = hash(x, y, this.frame * 31 + 5);
      if (tone === 'l' && r < rate) return 'h';
      if (tone === 'h' && r < rate) return 'l';
      if (tone === 'm' && r < rate / 2) return 'l';
      return tone;
    }

    shadow(x0, x1) {
      for (let x = x0; x <= x1; x++) this.put(x, H - 1, SHADOW);
    }

    line(xa, ya, xb, yb, color) {
      const n = Math.max(Math.abs(xb - xa), Math.abs(yb - ya)) || 1;
      for (let i = 0; i <= n; i++) this.put(Math.round(xa + (xb - xa) * i / n), Math.round(ya + (yb - ya) * i / n), color);
    }

    trunk(x0, x1, y0, y1, bark, marks = false) {
      for (let y = y0; y <= y1; y++) {
        const flare = y === y1 ? 2 : y === y1 - 1 ? 1 : 0;
        const left = x0 - flare, right = x1 + flare;
        for (let x = left; x <= right; x++) {
          let color = x === left ? bark.l : x === right ? bark.d : bark.m;
          if (marks && hash(x0, y, 11) < .24 && x <= left + (hash(x0, y, 12) < .5 ? 1 : 0)) color = bark.k;
          if (marks && hash(x1, y, 13) < .12 && x === right) color = bark.k;
          this.put(x, y, color);
        }
        this.put(left - 1, y, bark.o);
        this.put(right + 1, y, bark.o);
      }
    }

    crown(blobs, palette, { windTop, shimmer }) {
      blobs.map((b, i) => ({ ...b, i })).sort((p, q) => p.y - q.y).forEach(b => {
        for (let y = Math.floor(b.y - b.r - 1); y <= b.y + b.r + 1; y++) {
          for (let x = Math.floor(b.x - b.r - 1); x <= b.x + b.r + 1; x++) {
            const dx = x + .5 - b.x, dy = y + .5 - b.y, d = Math.hypot(dx, dy) / b.r;
            if (d > 1 + (hash(x, y, b.i + 17) - .5) * .38) continue;
            const nz = Math.sqrt(Math.max(0, 1 - d * d));
            const light = (-dx / b.r) * .42 + (-dy / b.r) * .62 + nz * .34 + (hash(x, y, b.i + 3) - .5) * .18;
            const tone = light > .66 ? 'h' : light > .34 ? 'l' : light > -.02 ? 'm' : light > -.38 ? 'd' : 'o';
            this.leaf(x + this.wind(y, windTop), y, palette, this.shimmer(tone, x, y, shimmer));
          }
        }
      });
    }

    conifer({ cx, top, seed, overlap = 0, droop = false, windTop, tiers }, palette) {
      let y = top;
      tiers.forEach((tier, i) => {
        for (let r = 0; r < tier.h; r++) {
          const f = tier.h > 1 ? r / (tier.h - 1) : 1;
          const row = y + r;
          const half = Math.round(tier.w0 + (tier.w - tier.w0) * f) + (r > 0 && hash(i, r, seed) < .35 ? 1 : 0);
          for (let x = -half; x <= half; x++) {
            let light = (-x / (half + 1)) * .55 + (1 - f) * .45 + (hash(x, row, seed) - .5) * .32;
            if (r === tier.h - 1) light -= .55;
            const tone = light > .62 ? 'h' : light > .28 ? 'l' : light > -.1 ? 'm' : light > -.45 ? 'd' : 'o';
            this.leaf(cx + x + this.wind(row, windTop), row, palette, this.shimmer(tone, x, row, .1));
          }
          if (droop && r === tier.h - 1 && half > 2) {
            this.leaf(cx - half + this.wind(row + 1, windTop), row + 1, palette, 'o');
            this.leaf(cx + half + this.wind(row + 1, windTop), row + 1, palette, 'o');
          }
        }
        y += tier.h - overlap;
      });
      return y;
    }

    outline() {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const leaf = this.foliage[y][x];
          if (!leaf || leaf.tone === 'o') continue;
          const open = [[1, 0], [-1, 0], [0, 1], [0, -1]].some(([a, b]) => !this.inside(x + a, y + b) || this.color[y + b][x + a] === null);
          if (open) this.color[y][x] = y > 0 && this.color[y - 1][x] === null ? leaf.palette.d : leaf.palette.o;
        }
      }
    }
  }

  const DRAW = {
    MA(s, c) {
      s.shadow(9, 22);
      s.trunk(15, 16, 28, 38, BARK);
      s.conifer({ cx: 16, top: 2, seed: 1, overlap: 2, windTop: 14, tiers: [
        { w0: 0, w: 2, h: 5 }, { w0: 1, w: 5, h: 6 }, { w0: 2, w: 8, h: 7 }, { w0: 3, w: 11, h: 8 }, { w0: 4, w: 13, h: 8 },
      ] }, c);
    },
    KU(s, c) {
      s.shadow(10, 21);
      s.trunk(15, 16, 33, 38, BARK);
      const bottom = s.conifer({ cx: 16, top: 1, seed: 2, overlap: 1, droop: true, windTop: 12, tiers: [
        { w0: 0, w: 1, h: 4 }, { w0: 1, w: 3, h: 4 }, { w0: 1, w: 4, h: 5 }, { w0: 2, w: 6, h: 5 },
        { w0: 2, w: 7, h: 5 }, { w0: 3, w: 9, h: 5 }, { w0: 3, w: 10, h: 5 }, { w0: 4, w: 12, h: 5 },
      ] }, c);
      for (let y = 5; y < bottom; y++) {
        if (hash(16, y, 3) <= .22) continue;
        s.put(16, y, y % 5 === 0 ? BARK.m : BARK.d);
        if (hash(17, y, 3) < .55) s.put(17, y, BARK.o);
      }
    },
    KS(s, c) {
      s.shadow(11, 20);
      s.trunk(15, 16, 10, 38, BIRCH_BARK, true);
      [[16, 20, 10, 23], [16, 19, 22, 22], [16, 25, 12, 28], [16, 24, 20, 28], [15, 14, 11, 11], [16, 13, 21, 10]]
        .forEach(([xa, ya, xb, yb]) => s.line(xa, ya, xb, yb, BIRCH_BARK.d));
      s.crown([
        { x: 16, y: 5, r: 5 }, { x: 11.5, y: 9, r: 4.5 }, { x: 20.5, y: 9, r: 4.5 }, { x: 15.5, y: 12, r: 4 },
        { x: 10.5, y: 14.5, r: 3.8 }, { x: 21.5, y: 14, r: 4 }, { x: 9.5, y: 21.5, r: 3.6 }, { x: 22.5, y: 21, r: 3.6 },
        { x: 11.5, y: 27.5, r: 3 }, { x: 20.5, y: 27.5, r: 3 },
      ], c, { windTop: 17, shimmer: .14 });
    },
    HB(s, c) {
      s.shadow(9, 22);
      s.trunk(15, 16, 22, 38, BARK);
      s.crown([
        { x: 16, y: 7, r: 6.5 }, { x: 10, y: 11, r: 5.5 }, { x: 22, y: 11, r: 5.5 }, { x: 16, y: 13, r: 5.5 },
        { x: 6.5, y: 17.5, r: 4.5 }, { x: 25.5, y: 17.5, r: 4.5 }, { x: 12, y: 19, r: 5 }, { x: 20, y: 19, r: 5 },
      ], c, { windTop: 15, shimmer: .3 });
    },
    LV(s, c) {
      s.shadow(9, 22);
      [[15, 38, 10, 18], [16, 38, 16, 15], [17, 38, 22, 19]].forEach(([xa, ya, xb, yb]) => {
        s.line(xa, ya, xb, yb, GREY_BARK.m);
        s.line(xa + 1, ya, xb + 1, yb, GREY_BARK.d);
      });
      s.trunk(15, 16, 34, 38, GREY_BARK);
      s.crown([
        { x: 16, y: 7, r: 5 }, { x: 10.5, y: 11, r: 4.8 }, { x: 21.5, y: 11, r: 4.8 }, { x: 16, y: 14, r: 4.5 },
        { x: 8, y: 18, r: 4 }, { x: 24, y: 18, r: 4 }, { x: 14, y: 20, r: 3.8 }, { x: 19.5, y: 21, r: 3.5 },
      ], c, { windTop: 15, shimmer: .12 });
    },
    LM(s, c) {
      s.shadow(10, 21);
      s.trunk(15, 16, 26, 38, BARK);
      s.crown([
        { x: 16, y: 5, r: 4.5 }, { x: 13, y: 9, r: 4.8 }, { x: 19.5, y: 9, r: 4.8 }, { x: 16, y: 13, r: 5.5 },
        { x: 11, y: 16, r: 4.6 }, { x: 21, y: 16, r: 4.6 }, { x: 16, y: 20, r: 5 }, { x: 12.5, y: 23, r: 3.8 },
        { x: 19.5, y: 23, r: 3.8 },
      ], c, { windTop: 15, shimmer: .1 });
    },
    MUU(s, c) {
      s.shadow(3, 28);
      s.trunk(15, 16, 25, 38, BARK);
      s.crown([{ x: 16, y: 16, r: 6 }, { x: 11, y: 20, r: 4.2 }, { x: 21, y: 20, r: 4.2 }, { x: 16, y: 22, r: 4 }],
        c, { windTop: 20, shimmer: .12 });
      s.frame = 0;
      s.crown([{ x: 6.5, y: 36, r: 3.2 }, { x: 25.5, y: 36, r: 3.2 }, { x: 9, y: 37, r: 2.5 }], c, { windTop: 0, shimmer: 0 });
    },
  };

  const sheets = {};

  function sheet(code) {
    if (sheets[code]) return sheets[code];
    const canvas = document.createElement('canvas');
    canvas.width = W * FRAMES;
    canvas.height = H;
    const ctx = canvas.getContext('2d');
    const palette = tones(SPECIES_BY_CODE[code].color);
    for (let frame = 0; frame < FRAMES; frame++) {
      const sprite = new Sprite(frame);
      DRAW[code](sprite, palette);
      sprite.outline();
      sprite.color.forEach((row, y) => row.forEach((color, x) => {
        if (!color) return;
        ctx.fillStyle = color;
        ctx.fillRect(frame * W + x, y, 1, 1);
      }));
    }
    return (sheets[code] = canvas.toDataURL());
  }

  function icon(code, scale = 1) {
    const w = W * scale, h = H * scale;
    const delay = (-Math.random() * 2).toFixed(2);
    return `<span class="tree tree-${code}" style="width:${w}px;height:${h}px;background-image:url(${sheet(code)});` +
      `background-size:${w * FRAMES}px ${h}px;animation-delay:${delay}s"></span>`;
  }

  return { icon };
})();
