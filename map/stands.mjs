import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

export function readStands(gpkg, { standsSelect, standsFromRows }) {
  const db = new DatabaseSync(gpkg, { readOnly: true });
  const { table, column } = db.prepare("SELECT table_name AS 'table', column_name AS 'column' FROM gpkg_geometry_columns").get();
  const present = new Set(db.prepare(`PRAGMA table_info("${table}")`).all().map(c => c.name));
  const rows = db.prepare(standsSelect(table, column, present)).all();
  db.close();
  return standsFromRows(rows);
}

export function readSubregions(dir, { parseShp }, toProjected) {
  return readdirSync(dir).filter(f => f.toLowerCase().endsWith('.shp')).sort()
    .map(file => parseShp(readFileSync(join(dir, file)), file, toProjected));
}
