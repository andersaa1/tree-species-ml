function scoreMatrix(matrix, otherIndex) {
  const k = matrix.length;
  const support = matrix.map(row => row.reduce((s, v) => s + v, 0));
  const predicted = matrix.map((_, c) => matrix.reduce((s, row) => s + row[c], 0));
  const n = support.reduce((s, v) => s + v, 0);
  const right = matrix.reduce((s, row, i) => s + row[i], 0);
  const perClass = matrix.map((row, i) => {
    const precision = predicted[i] ? row[i] / predicted[i] : 0;
    const recall = support[i] ? row[i] / support[i] : 0;
    const f1 = precision + recall ? 2 * precision * recall / (precision + recall) : 0;
    return [precision, recall, f1, support[i]];
  });
  const mean = list => (list.length ? list.reduce((s, v) => s + v, 0) / list.length : 0);
  const seen = perClass.map((_, i) => i).filter(i => support[i] || predicted[i]);
  const chance = n ? support.reduce((s, v, i) => s + v * predicted[i], 0) / (n * n) : 0;
  return {
    n_stands: n,
    accuracy: n ? right / n : 0,
    balanced_accuracy: mean(seen.filter(i => support[i]).map(i => perClass[i][1])),
    kappa: chance < 1 && n ? (right / n - chance) / (1 - chance) : 0,
    macro_f1: mean(seen.map(i => perClass[i][2])),
    macro_f1_no_muu: mean(seen.filter(i => i !== otherIndex).map(i => perClass[i][2])),
    weighted_f1: n ? perClass.reduce((s, c) => s + c[2] * c[3], 0) / n : 0,
    per_class: perClass,
    matrix,
  };
}
