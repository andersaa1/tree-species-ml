const METRICS = [
  { key: 'macro_f1_no_muu', label: 'macro F1 without "other"', hint: 'average F1 of the six main species, each counts the same' },
  { key: 'accuracy', label: 'accuracy', hint: 'share of stands with the right species' },
  { key: 'macro_f1', label: 'macro F1', hint: 'average F1 of all seven classes' },
  { key: 'balanced_accuracy', label: 'balanced accuracy', hint: 'average share of each species that is found' },
  { key: 'kappa', label: 'kappa', hint: 'agreement with the register beyond chance' },
];
const SPLIT_CODE = { val: 1, test: 2 };
const SPLIT_NAME = { val: 'validation', test: 'test' };
const PRED_BASE = 35;
const PRED_STEPS = 90;
const MONTH_NAMES = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

const modelState = { a: null, b: null, metric: 'macro_f1_no_muu', split: 'test', matrix: false };
let RUNS = [];
let STAGES = [];
let evalIndex = null;

const runByKey = key => RUNS.find(run => run.key === key) || null;
const metricOf = (run, split = modelState.split, key = modelState.metric) => run.metrics[split]?.[key] ?? null;
const metricInfo = () => METRICS.find(m => m.key === modelState.metric);
const fixed = v => (v === null || v === undefined ? '–' : v.toFixed(3));
const spaced = name => name.replace(/_/g, ' ');
const STAGE_NAMES = { tt_s1: 'Sentinel-1 + Sentinel-2', tt_s2: 'Sentinel-2 only', est_final_ensemble: 'stacking ensemble' };
const stageName = name => STAGE_NAMES[name] || spaced(name);
const dayLabel = time => {
  const d = new Date(time * 1000);
  return `${d.getDate()} ${MONTH_NAMES[d.getMonth()]}`;
};

function initRuns() {
  RUNS = SESSION.source === 'added' ? sessionRuns() : DATA.runs || [];
  evalIndex = new Int32Array(N).fill(-1);
  (DATA.evaluated || []).forEach((i, e) => { evalIndex[i] = e; });
  groupStages();
  const ranked = [...RUNS].sort((p, q) => (metricOf(q, 'val') ?? metricOf(q, 'test') ?? 0) - (metricOf(p, 'val') ?? metricOf(p, 'test') ?? 0));
  modelState.a = ranked[0] || null;
}

function groupStages() {
  const byStage = new Map();
  for (const run of RUNS) {
    if (!byStage.has(run.stage)) byStage.set(run.stage, { name: run.stage, time: run.time, runs: [] });
    const stage = byStage.get(run.stage);
    stage.runs.push(run);
    stage.time = Math.max(stage.time, run.time);
  }
  STAGES = [...byStage.values()].sort((p, q) => p.time - q.time);
}

function decodeRun(run) {
  if (!run || run.top) return run;
  const classes = SPECIES.length;
  run.top = new Int8Array(N).fill(-1);
  run.confidence = new Uint8Array(N);
  DATA.evaluated.forEach((i, e) => {
    const o = e * classes;
    if (run.pred.charCodeAt(o) < PRED_BASE) return;
    let best = 0, most = -1;
    for (let k = 0; k < classes; k++) {
      const v = run.pred.charCodeAt(o + k) - PRED_BASE;
      if (v > most) { most = v; best = k; }
    }
    run.top[i] = best;
    run.confidence[i] = Math.round(most / PRED_STEPS * 100);
  });
  return run;
}

function runProbs(run, i) {
  if (run && run.at) {
    const r = run.at[i];
    return r < 0 ? null : Array.from(run.p.subarray(r * SPECIES.length, (r + 1) * SPECIES.length), v => Math.min(100, v));
  }
  const e = evalIndex[i];
  if (!run || e < 0 || run.pred.charCodeAt(e * SPECIES.length) < PRED_BASE) return null;
  return SPECIES.map((_, k) => Math.round((run.pred.charCodeAt(e * SPECIES.length + k) - PRED_BASE) / PRED_STEPS * 100));
}

function modelFacets() {
  const a = decodeRun(modelState.a), b = decodeRun(modelState.b);
  if (!a) return [];
  const code = SPLIT_CODE[modelState.split];
  const none = { label: `not a ${SPLIT_NAME[modelState.split]} stand`, color: QUIET, quiet: true };
  const name = spaced(a.name);
  const seen = (run, i) => run.top[i] >= 0 && S.split[i] === code;
  const facets = [];
  facets.push(makeFacet(N, 'check', 'Right or wrong', 'nominal', `is the top species of ${name} the one in the forest register`,
    [{ label: 'right', color: CHECK.right }, { label: 'wrong', color: CHECK.wrong }, none],
    i => (!seen(a, i) ? 2 : a.top[i] === S.target[i] ? 0 : 1),
    {
      model: true,
      cellHint: 'share of stands the run gets right',
      cell: counts => {
        const checked = counts[0] + counts[1];
        if (!checked) return { color: QUIET, strength: 0.15, quiet: true };
        return { color: ACCURACY_STEPS.find(([min]) => counts[0] / checked >= min)[1], strength: 1 };
      },
    }));
  facets.push(makeFacet(N, 'predicted', 'Predicted species', 'nominal', `top species of ${name}`,
    [...SPECIES.map(s => ({ label: s.name, color: s.color, code: s.code })), none],
    i => (seen(a, i) ? a.top[i] : SPECIES.length), { model: true }));
  const steps = ordered(['90–100%', '70–89%', '50–69%', 'under 50%']).reverse();
  facets.push(makeFacet(N, 'confidence', 'Confidence', 'ordered', `how sure ${name} is of its top species`,
    [...steps, none], i => (!seen(a, i) ? 4 : a.confidence[i] < 50 ? 0 : a.confidence[i] < 70 ? 1 : a.confidence[i] < 90 ? 2 : 3), { model: true }));
  if (b) {
    facets.push(makeFacet(N, 'compare', 'A against B', 'nominal', `A is ${name}, B is ${spaced(b.name)}`,
      [{ label: 'both right', color: COMPARE.both }, { label: 'only A right', color: COMPARE.first },
        { label: 'only B right', color: COMPARE.second }, { label: 'both wrong', color: COMPARE.neither }, none],
      i => {
        if (!seen(a, i) || !seen(b, i)) return 4;
        const first = a.top[i] === S.target[i], second = b.top[i] === S.target[i];
        return first && second ? 0 : first ? 1 : second ? 2 : 3;
      },
      {
        model: true,
        cellHint: 'the run that gets more stands right: blue A, orange B',
        cell: counts => {
          if (!(counts[0] + counts[1] + counts[2] + counts[3])) return { color: QUIET, strength: 0.15, quiet: true };
          const net = counts[1] - counts[2];
          return { color: net > 0 ? COMPARE.first : net < 0 ? COMPARE.second : counts[3] ? COMPARE.neither : COMPARE.both, strength: 1 };
        },
      }));
  }
  return facets;
}

function metricRange() {
  const all = RUNS.map(run => metricOf(run)).filter(v => v !== null);
  if (!all.length) return [0, 1];
  const low = Math.floor(Math.min(...all) * 50) / 50, high = Math.ceil(Math.max(...all) * 50) / 50;
  return [low, high > low ? high : low + 0.02];
}

function progressChart() {
  const W = 344, H = 150, left = 34, right = 8, top = 14, bottom = 26;
  const [low, high] = metricRange();
  const column = (W - left - right) / Math.max(1, STAGES.length);
  const py = v => top + (1 - (v - low) / (high - low)) * (H - top - bottom);
  const ticks = Array.from({ length: 5 }, (_, i) => low + (high - low) * i / 4);
  const grid = ticks.map(v => `<line x1="${left}" x2="${W - right}" y1="${py(v)}" y2="${py(v)}" stroke="#eee"/>
    <text x="${left - 5}" y="${py(v) + 3}" text-anchor="end">${v.toFixed(2)}</text>`).join('');
  const best = [];
  let dots = '', labels = '';
  STAGES.forEach((stage, s) => {
    const cx = left + (s + 0.5) * column;
    const scored = stage.runs.map(run => ({ run, v: metricOf(run) })).filter(r => r.v !== null).sort((p, q) => p.v - q.v);
    const step = Math.min(9, column * 0.7 / Math.max(1, scored.length));
    scored.forEach(({ run, v }, j) => {
      const x = cx + (j - (scored.length - 1) / 2) * step;
      const mark = run === modelState.a ? ' a' : run === modelState.b ? ' b' : '';
      dots += `<circle class="run-dot${mark}" data-run="${run.key}" cx="${x.toFixed(1)}" cy="${py(v).toFixed(1)}" r="${mark ? 5 : 3.5}"><title>${spaced(run.name)}: ${fixed(v)}</title></circle>`;
    });
    if (scored.length) {
      const peak = scored[scored.length - 1];
      best.push([cx + (scored.length - 1) / 2 * step, py(peak.v), peak.v]);
    }
    labels += `<text x="${cx}" y="${H - 12}" text-anchor="middle">${stageName(stage.name)}</text>`;
    labels += `<text class="faint" x="${cx}" y="${H - 2}" text-anchor="middle">${dayLabel(stage.time)}</text>`;
  });
  const line = best.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
  const peaks = best.map(([x, y, v]) => `<text class="peak" x="${x}" y="${y - 8}" text-anchor="middle">${fixed(v)}</text>`).join('');
  return `<svg class="progress" viewBox="0 0 ${W} ${H}" width="100%">${grid}
    <polyline points="${line}" fill="none" stroke="#2e7d32" stroke-width="1.5" stroke-dasharray="4 3"/>${dots}${peaks}${labels}</svg>`;
}

function runSelect(id, chosen, empty) {
  const groups = [...STAGES].reverse().map(stage => {
    const options = stage.runs.map(run => ({ run, v: metricOf(run) })).sort((p, q) => (q.v ?? -1) - (p.v ?? -1))
      .map(({ run, v }) => `<option value="${run.key}"${run === chosen ? ' selected' : ''}>${spaced(run.name)} · ${fixed(v)}</option>`).join('');
    return `<optgroup label="${stageName(stage.name)}, ${dayLabel(stage.time)}">${options}</optgroup>`;
  }).join('');
  return `<select id="${id}">${empty ? `<option value="">${empty}</option>` : ''}${groups}</select>`;
}

function liveScores(run) {
  const k = SPECIES.length, code = SPLIT_CODE[modelState.split];
  const matrix = Array.from({ length: k }, () => new Array(k).fill(0));
  for (let i = 0; i < N; i++) {
    if (!pass[i] || S.split[i] !== code || run.top[i] < 0 || S.target[i] < 0) continue;
    matrix[S.target[i]][run.top[i]] += 1;
  }
  return scoreMatrix(matrix, SPECIES.findIndex(s => s.code === 'MUU'));
}

function speciesBars(live, other) {
  const chosen = state.filters.get('species');
  return SPECIES.map((s, k) => {
    const [, , f1, support] = live.per_class[k];
    if (!support) return '';
    const delta = other ? f1 - other.per_class[k][2] : null;
    const change = delta === null ? '' : `<span class="pct ${delta > 0.0005 ? 'up' : delta < -0.0005 ? 'down' : ''}">${delta > 0 ? '+' : ''}${delta.toFixed(2)}</span>`;
    const off = chosen && chosen.size && !chosen.has(k);
    return `<button type="button" class="bar-row${off ? ' off' : ''}" data-facet="species" data-category="${k}" title="${fmt(support)} stands: keep only ${s.name.toLowerCase()}">
      ${Trees.icon(s.code, 0.5)}<span class="bar-label">${s.name}</span>
      <span class="track"><span class="fill" style="width:${f1 * 100}%;background:${s.color}"></span></span>
      <span class="num">${f1.toFixed(2)}</span>${change || '<span class="pct"></span>'}</button>`;
  }).join('');
}

function confusionTable(live) {
  const head = SPECIES.map(s => `<th title="${s.name}">${SHORT_NAMES[s.code]}</th>`).join('');
  const rows = SPECIES.map((s, r) => {
    const total = live.per_class[r][3];
    if (!total) return '';
    const cells = SPECIES.map((_, c) => {
      const v = live.matrix[r][c];
      const part = v / total;
      const tint = r === c ? `rgba(26,152,80,${(part * 0.75).toFixed(3)})` : `rgba(215,48,39,${Math.min(0.85, part * 3).toFixed(3)})`;
      return `<td><button type="button" data-cell="${r},${c}" style="background:${v ? tint : 'none'}" title="register ${s.name.toLowerCase()}, predicted ${SPECIES[c].name.toLowerCase()}: show these stands">${v || ''}</button></td>`;
    }).join('');
    return `<tr><th>${s.name}</th>${cells}</tr>`;
  }).join('');
  return `<table class="confusion"><tr><th class="corner">register ↓ predicted →</th>${head}</tr>${rows}</table>`;
}

function lensKey(facet) {
  if (facet.key === 'check') {
    const steps = [...ACCURACY_STEPS].reverse().map(([min, color], i, all) => `<span><i class="swatch" style="background:${color}"></i>${i === all.length - 1 ? `${min * 100}%+` : `under ${all[i + 1][0] * 100}%`}</span>`).join('');
    return `<div class="stack-key">${steps}</div><div class="muted">zoomed out: share of right stands in a cell · zoomed in: green right, red wrong</div>`;
  }
  const key = facet.categories.filter(c => !c.quiet).map(c => `<span><i class="swatch" style="background:${c.color}"></i>${c.label}</span>`).join('');
  return `<div class="stack-key">${key}</div>${facet.cellHint ? `<div class="muted">zoomed out: ${facet.cellHint}</div>` : ''}`;
}

function modelsHtml() {
  if (!RUNS.length) {
    return `<div class="muted">${SESSION.source === 'added' ? 'The uploaded files have no predictions, so there is no model to show. Add a CSV with stand predictions.' : 'No model runs in this page. Add a CSV with stand predictions to see one.'}</div>`;
  }
  const a = decodeRun(modelState.a), b = decodeRun(modelState.b);
  const lens = FACET[state.colour] && FACET[state.colour].model ? FACET[state.colour] : null;
  const lenses = FACETS.filter(f => f.model).map(f => `<button type="button" class="lens${f === lens ? ' on' : ''}" data-paint="${f.key}">${f.label.toLowerCase()}</button>`).join('');
  const splits = ['test', 'val'].map(split => `<label><input type="radio" name="model-split" value="${split}"${split === modelState.split ? ' checked' : ''}> ${SPLIT_NAME[split]}</label>`).join('');
  const options = METRICS.map(m => `<option value="${m.key}"${m.key === modelState.metric ? ' selected' : ''}>${m.label}</option>`).join('');
  const live = liveScores(a);
  const other = b ? liveScores(b) : null;
  const filtered = selection.stands !== whole.stands;
  const versus = other ? ` · B ${fixed(other.accuracy)} / ${fixed(other.macro_f1_no_muu)}` : '';
  return `<div class="pick"><span class="badge on">A</span>${runSelect('run-a', a)}</div>
    <div class="pick"><span class="badge second">B</span>${runSelect('run-b', b, 'compare with…')}</div>
    <div class="lenses">${lenses}<span class="segment">${splits}</span></div>
    ${lens ? lensKey(lens) : '<div class="muted">Pick what the map shows for run A</div>'}
    <div class="score"><b>${fixed(live.accuracy)}</b> accuracy · <b>${fixed(live.macro_f1_no_muu)}</b> macro F1${versus}
      <span class="muted">· ${fmt(live.n_stands)} ${SPLIT_NAME[modelState.split]} stands${filtered ? ' in the filter' : ''}</span></div>
    <section class="facet">
      <header><span class="facet-name">Progress</span><select id="metric">${options}</select></header>
      <div class="muted">A dot is a run, click it to put it on the map. Dashed: best run of each stage</div>
      ${progressChart()}
    </section>
    <section class="facet">
      <header><span class="facet-name">F1 by species</span>${other ? '<span class="muted">last column: A minus B</span>' : ''}</header>
      ${live.n_stands ? speciesBars(live, other) : '<div class="muted">no predicted stands in the filter</div>'}
    </section>
    ${lens ? facetHtml(lens) : ''}
    <details class="facet matrix"${modelState.matrix ? ' open' : ''}><summary>Which species get mixed up</summary>
      <div class="muted">Rows: register species, columns: what run A says. Click a number to see those stands</div>
      ${live.n_stands ? confusionTable(live) : ''}</details>`;
}

function modelBlock(i) {
  const lines = [['A', modelState.a], ['B', modelState.b]].filter(([, run]) => run).map(([tag, run]) => {
    const probs = runProbs(run, i);
    if (!probs) return null;
    const k = probs.indexOf(Math.max(...probs));
    const agrees = k === S.target[i];
    return `<div class="register ${agrees ? 'right' : 'wrong'}"><div class="verdict">${agrees ? '✓' : '✗'} ${modelState.b ? `${tag}: ` : ''}${spaced(run.name)}
      says ${SPECIES[k].name.toLowerCase()} (${probs[k]}%)</div></div>`;
  }).filter(Boolean);
  if (!lines.length) return RUNS.length ? '<div class="muted model-none">no prediction for this stand</div>' : '';
  const probs = runProbs(modelState.a, i);
  const rows = !probs ? '' : SPECIES.map((s, c) => ({ s, v: probs[c] })).sort((p, q) => q.v - p.v)
    .map(({ s, v }) => `<tr><td><div class="row">${Trees.icon(s.code, 0.75)}<span>${s.name}</span></div></td><td>${v}%</td><td><span class="bar" style="width:${v * 0.8}px;background:${s.color}"></span></td></tr>`).join('');
  return `${lines.join('')}${rows ? `<details class="popup-species"><summary>all species${modelState.b ? ' (A)' : ''}</summary><table>${rows}</table></details>` : ''}`;
}
