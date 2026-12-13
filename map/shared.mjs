import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

export const HERE = dirname(fileURLToPath(import.meta.url));

export function loadBrowserCode(files = ['species.js', 'grid.js', 'metrics.js', 'geo.js']) {
  const context = vm.createContext({});
  for (const file of files) vm.runInContext(readFileSync(join(HERE, file), 'utf8'), context, { filename: file });
  return vm.runInContext('({ SPECIES, SPECIES_CODES, SPECIES_ALIASES, LEST97, aggregateCells, PredictionCsv, scoreMatrix, SPLIT, insideRings, standsSelect, standsFromRows, standLocator, locatePoints, parseShp, assignSplits, assignSubregions, standRecord, seeded, inventedFacts })', context);
}

export const FRAME = { minX: 360000, maxY: 6640000, step: 50, width: 7800, height: 5400 };

export const SHARE_STEP = 250;

export const NO_DATA = 255;
