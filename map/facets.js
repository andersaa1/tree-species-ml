const NONE = 255;
const QUIET = '#bdbdbd';
const SEQUENCE = ['#fde725', '#b5de2b', '#6ece58', '#35b779', '#1f9e89', '#26828e', '#31688e', '#3e4989', '#482878', '#440154'];
const SUBREGION_COLOURS = ['#1f78b4', '#33a02c', '#e31a1c', '#ff7f00', '#6a3d9a', '#b15928', '#a6cee3', '#fb9a99'];
const CHECK = { right: '#1a9850', wrong: '#d73027' };
const COMPARE = { both: '#b7d8bd', first: '#2166ac', second: '#e66101', neither: '#67001f' };
const SHORT_NAMES = { MA: 'pine', KU: 'spr', KS: 'bir', HB: 'asp', LV: 'g.al', LM: 'b.al', MUU: 'oth' };
const ACCURACY_STEPS = [[0.95, '#1a9850'], [0.85, '#91cf60'], [0.75, '#fee08b'], [0.6, '#fc8d59'], [0, '#d73027']];

const SPLITS = [
  { label: 'train', color: '#6baed6', note: 'the models learn from these stands' },
  { label: 'validation', color: '#f6a623', note: 'used to pick the model settings, not to learn from' },
  { label: 'test', color: '#d7301f', note: 'no model saw it while learning, so it gives the honest score' },
  { label: 'thesis test', color: '#7b3294', note: "the test set of Liis Lille's thesis in subregion 2, set apart" },
  { label: 'left out', color: '#8c8c8c', note: 'shares a 5 km cell with thesis test stands, so it is not used' },
];

const DEV_CLASSES = [
  ['S', 'regeneration area'], ['A', 'clear area'], ['N', 'young growth'], ['L', 'pole stand'],
  ['K', 'middle-aged'], ['V', 'maturing'], ['Y', 'mature'],
];

const OTHER_SPECIES = {
  TA: 'oak', RE: 'willow', LH: 'larch', SA: 'ash', VA: 'maple', PN: 'lime', JA: 'elm',
  PP: 'poplar', PI: 'rowan',
};

function sequence(count) {
  return Array.from({ length: count }, (_, i) => SEQUENCE[Math.round(i * (SEQUENCE.length - 1) / Math.max(1, count - 1))]);
}

function ordered(labels) {
  const colours = sequence(labels.length);
  return labels.map((label, i) => ({ label, color: colours[i] }));
}

const binOf = edges => v => (v === null || v === undefined || Number.isNaN(v) ? -1 : edges.filter(edge => v >= edge).length);

function makeFacet(n, key, label, kind, hint, categories, value, extra = {}) {
  const of = new Uint8Array(n);
  const everSeen = new Uint8Array(categories.length);
  for (let i = 0; i < n; i++) {
    const c = value(i);
    of[i] = c === null || c === undefined || c < 0 ? NONE : c;
    if (of[i] !== NONE) everSeen[of[i]] = 1;
  }
  return { key, label, kind, hint, categories, of, everSeen, ...extra };
}

function makeFacets(S, info) {
  const n = S.id.length;
  const made = info.invented ? { invented: true } : {};
  const facets = [];
  const add = (...args) => facets.push(makeFacet(n, ...args));

  add('species', 'Species', 'nominal', 'main species of the stand in the forest register: the answer the models learn',
    SPECIES.map(s => ({ label: s.name, color: s.color, code: s.code })), i => S.target[i]);

  add('split', 'Split', 'nominal', `how the stands are divided for training, by 5 km cells (${info.splitSource})`,
    SPLITS, i => S.split[i]);

  const age = binOf([20, 40, 60, 80, 100]);
  add('age', 'Stand age', 'ordered', 'years, from the forest register',
    ordered(['under 20 years', '20–39', '40–59', '60–79', '80–99', '100 and over']), i => age(S.age[i]), made);

  add('dev', 'Development class', 'ordered', 'growth stage of the stand in the forest register',
    ordered(DEV_CLASSES.map(([code, name]) => `${name} (${code})`)), i => S.dev[i], made);

  const area = binOf([1.5, 2, 3, 5, 10]);
  add('area', 'Stand area', 'ordered', 'hectares, stands under 1 ha are not in the dataset',
    ordered(['1–1.5 ha', '1.5–2', '2–3', '3–5', '5–10', 'over 10']), i => area(S.area[i]));

  const purity = binOf([86, 91, 96, 100]);
  add('purity', 'Purity', 'ordered', 'share of the main species in the stand, stands under 81% are not in the dataset',
    ordered(['81–85%', '86–90%', '91–95%', '96–99%', '100%']), i => purity(S.purity[i]), made);

  add('subregion', 'Subregion', 'nominal', 'the eight areas of the thesis, a stand counts in the one that holds its centre',
    SUBREGION_COLOURS.map((color, i) => ({ label: `subregion ${i + 1}`, color })), i => (S.subregion[i] >= 1 && S.subregion[i] <= SUBREGION_COLOURS.length ? S.subregion[i] - 1 : -1));

  if (info.hasPixels) {
    const pixels = binOf([10, 50, 100, 200]);
    const steps = ordered(['1–9 pixels', '10–49', '50–99', '100–199', '200 and over']);
    add('pixels', 'Sentinel-2 pixels', 'ordered', '10 m pixels of the stand that reached the models, none means the stand was dropped',
      [{ label: 'none', color: '#d9d9d9' }, ...steps], i => (S.pixels[i] === null ? 0 : 1 + pixels(S.pixels[i])));
  }

  return facets;
}
