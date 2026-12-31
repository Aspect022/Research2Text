import type { CodeFile, Run } from './types';

export type Place = { file: string; line: number };
export type Fact = { id: string; group: string; label?: string; text: string; places: Place[]; exact: boolean };

const letters = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, '');
const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/** Words that appear in almost any model file, so a match on them alone says nothing. */
const COMMON = new Set(['layer', 'layers', 'network', 'model', 'neural', 'fully', 'connected', 'function', 'with', 'and', 'the', 'based']);

function numberForms(n: number): string[] {
  const forms = new Set([String(n)]);
  if (n !== 0 && Math.abs(n) < 0.01) {
    const [m, e] = n.toExponential().split('e');
    forms.add(`${m}e${e}`);
    forms.add(`${m}e-0${Math.abs(Number(e))}`);
    forms.add(`${m}.0e${e}`);
    forms.add(n.toFixed(Math.abs(Number(e))));
  }
  if (n >= 1000) forms.add(n.toLocaleString('en-US').replace(/,/g, '_'));
  return [...forms];
}

/** Find the code lines that mention a value from the paper. */
export function findPlaces(value: string | number, files: CodeFile[], hint?: RegExp): Place[] {
  let test: (line: string) => boolean;
  if (typeof value === 'number') {
    const re = new RegExp(`(?<![\\w.])(?:${numberForms(value).map(escape).join('|')})(?![\\w.]*\\d)`, 'i');
    test = (line) => re.test(line) && (!hint || hint.test(line));
  } else {
    const whole = letters(value.replace(/\(.*?\)/g, ''));
    const words = value.toLowerCase().split(/[^a-z0-9]+/).filter((w) => w.length > 3 && !COMMON.has(w)).map((w) => w.replace(/(ization|ized|ings?|s)$/, ''));
    test = (line) => {
      const flat = letters(line);
      return (whole.length > 2 && flat.includes(whole)) || (words.length > 0 && words.every((w) => flat.includes(w)));
    };
  }
  const places: Place[] = [];
  for (const f of files) {
    if (!f.path.endsWith('.py')) continue;
    f.content.split('\n').forEach((line, i) => {
      if (test(line)) places.push({ file: f.path, line: i + 1 });
    });
  }
  return places;
}

export function buildFacts(run: Run): Fact[] {
  const { method, confidence, files, equations } = run;
  const facts: Fact[] = [];
  const add = (group: string, value: string | number | null | undefined, field: string, label?: string, hint?: RegExp) => {
    if (value === null || value === undefined || value === '') return;
    facts.push({
      id: `${group}-${facts.length}`,
      group,
      label,
      text: typeof value === 'number' && value >= 1000 ? value.toLocaleString('en-US') : String(value),
      places: findPlaces(value, files, hint),
      exact: (confidence[field]?.score ?? 0) >= 0.85,
    });
  };

  const arch = method.architecture ?? {};
  [...new Set(arch.layer_types)].forEach((l) => add('Layers', l, 'architecture.layer_types'));
  [...new Set(arch.hidden_dims)].forEach((d) => add('Sizes', d, 'architecture.layer_types'));
  const t = method.training;
  if (t) {
    add('Training', t.optimizer, 'training.optimizer', 'Optimizer');
    add('Training', t.loss, 'training.loss', 'Loss');
    add('Training', t.learning_rate, 'training.learning_rate', 'Learning rate', /lr|rate/i);
    add('Training', t.batch_size, 'training.batch_size', 'Batch size', /batch/i);
    add('Training', t.epochs, 'training.epochs', 'Epochs', /epoch/i);
  }
  method.datasets?.forEach((d) => add('Datasets', d, 'datasets'));
  equations.forEach((e) => {
    if (e.text && e.text.length > 6) facts.push({ id: `Equations-${facts.length}`, group: 'Equations', text: e.text, places: [], exact: (confidence.equations?.score ?? 0) >= 0.85 });
  });
  return facts;
}
