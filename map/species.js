const SPECIES = [
  { code: 'MA', name: 'Pine', color: '#1b7837', aliases: ['pine', 'scots pine', 'mand', 'mänd', 'pinus sylvestris'] },
  { code: 'KU', name: 'Spruce', color: '#2166ac', aliases: ['spruce', 'norway spruce', 'kuusk', 'picea abies'] },
  { code: 'KS', name: 'Birch', color: '#f1c232', aliases: ['birch', 'kask', 'betula'] },
  { code: 'HB', name: 'Aspen', color: '#e66101', aliases: ['aspen', 'haab', 'populus tremula'] },
  { code: 'LV', name: 'Grey alder', color: '#b2abd2', aliases: ['grey alder', 'gray alder', 'hall lepp', 'halllepp', 'alnus incana'] },
  { code: 'LM', name: 'Black alder', color: '#5e3c99', aliases: ['black alder', 'sanglepp', 'must lepp', 'alnus glutinosa'] },
  { code: 'MUU', name: 'Other', color: '#999999', aliases: ['other', 'others', 'muu'] },
];

const SPECIES_CODES = SPECIES.map(s => s.code);

const SPECIES_BY_CODE = Object.fromEntries(SPECIES.map(s => [s.code, s]));

const SPECIES_ALIASES = Object.fromEntries(
  SPECIES.flatMap(s => [s.code, s.name, ...s.aliases].map(a => [a.toLowerCase(), s.code])),
);
