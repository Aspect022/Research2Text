import { useState } from 'react';
import type { Run, Step } from './types';

type Agent = { id: string; name: string; ai: boolean; gets: string; does: string; hands: (run: Run) => string };

const count = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString('en')} ${n === 1 ? one : many}`;
const lines = (run: Run) => run.files.reduce((n, f) => n + f.content.trimEnd().split('\n').length, 0);

const STAGES: { name: string; agents: Agent[] }[] = [
  {
    name: 'Read',
    agents: [
      {
        id: 'ingest', name: 'Reader', ai: false,
        gets: 'The PDF.',
        does: 'Takes out the text, the figures and the equations.',
        hands: (r) => `${count(r.read.characters, 'character')}, ${count(r.read.images, 'image')}`,
      },
      {
        id: 'vision', name: 'Figure reader', ai: true,
        gets: 'Figures and tables.',
        does: 'Describes them in words, when there is a model installed that can see.',
        hands: (r) => (r.read.tables ? count(r.read.tables, 'table') : 'Nothing to add'),
      },
      {
        id: 'chunking', name: 'Splitter', ai: false,
        gets: 'The full text.',
        does: 'Cuts it into overlapping parts, so no sentence is lost at a cut.',
        hands: (r) => count(r.read.chunks, 'part'),
      },
    ],
  },
  {
    name: 'Understand',
    agents: [
      {
        id: 'method_extractor', name: 'Method finder', ai: true,
        gets: 'The parts that describe the method.',
        does: 'Lists the layers, sizes and training settings. Each one is looked up in the paper’s text, so you can see what was found and what was guessed.',
        hands: (r) => {
          const all = Object.values(r.confidence);
          return `${all.filter((c) => c.source === 'explicit').length} of ${all.length} details found in the text`;
        },
      },
      {
        id: 'equation', name: 'Equation reader', ai: false,
        gets: 'The equations.',
        does: 'Cleans them up and turns them into SymPy, a form Python can calculate with.',
        hands: (r) => count(r.equations.length, 'equation'),
      },
      {
        id: 'dataset_loader', name: 'Dataset matcher', ai: false,
        gets: 'The names of the datasets.',
        does: 'Looks them up in a list of known datasets and how to load them.',
        hands: (r) => count(r.method.datasets?.length ?? 0, 'dataset'),
      },
    ],
  },
  {
    name: 'Build',
    agents: [
      {
        id: 'code_architect', name: 'Code writer', ai: true,
        gets: 'The method, the equations and the datasets, with a set of coding rules.',
        does: 'Writes the model, the training script and the helpers in PyTorch.',
        hands: (r) => `${count(r.files.length, 'file')}, ${count(lines(r), 'line')}`,
      },
      {
        id: 'graph_builder', name: 'Mapper', ai: false,
        gets: 'Everything found so far.',
        does: 'Links the method, its parts and its datasets in a small graph.',
        hands: (r) => `${count(r.graph?.nodes.length ?? 0, 'item')}, ${count(r.graph?.edges.length ?? 0, 'link')}`,
      },
    ],
  },
  {
    name: 'Test',
    agents: [
      {
        id: 'validator', name: 'Tester', ai: true,
        gets: 'The code.',
        does: 'Runs it. If it breaks, the error and the code go back to the AI for a repair, and it runs again. It stops after three tries.',
        hands: (r) =>
          !r.test.ran ? 'Not run'
            : `${r.test.passed ? 'It works' : 'Still broken'} after ${count(r.test.failures.length + (r.test.passed ? 1 : 0), 'try', 'tries')}`,
      },
    ],
  },
];

export const time = (s: number) => (s < 0.05 ? 'at once' : s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`);

/** The nine agents, what each one hands to the next, and how long it took. Without a `run`, they are still working. */
export function Agents({ steps, run }: { steps: Step[]; run?: Run }) {
  const [chosen, setChosen] = useState('code_architect');
  const working = steps.find((s) => s.state === 'running')?.id;
  const shown = (!run && working) || chosen;
  const agent = STAGES.flatMap((s) => s.agents).find((a) => a.id === shown)!;
  const step = (id: string) => steps.find((s) => s.id === id);
  const now = step(agent.id);

  const note = (a: Agent) => {
    const state = step(a.id)?.state ?? 'waiting';
    if (state === 'running') return 'Working';
    if (state === 'failed') return 'Failed';
    if (state === 'waiting') return 'Waiting';
    if (state === 'skipped') return 'Not needed';
    return run ? a.hands(run) : 'Done';
  };

  return (
    <div className="agents">
      <ol className="stages">
        {STAGES.map((stage) => (
          <li key={stage.name}>
            <h3>{stage.name}</h3>
            <ul>
              {stage.agents.map((a) => (
                <li key={a.id}>
                  <button className={step(a.id)?.state ?? 'waiting'} aria-pressed={a.id === agent.id} onClick={() => setChosen(a.id)}>
                    <strong>{a.name}{a.ai && <abbr title="This agent uses an AI model">AI</abbr>}</strong>
                    <span>{note(a)}</span>
                  </button>
                </li>
              ))}
            </ul>
            {stage.name === 'Test' && <p className="loop">If it breaks, back to the AI</p>}
          </li>
        ))}
      </ol>
      <dl className="agent" aria-live="polite">
        <div><dt>{agent.name} gets</dt><dd>{agent.gets}</dd></div>
        <div><dt>What it does</dt><dd>{agent.does}</dd></div>
        <div>
          <dt>{run ? 'In this run' : 'Right now'}</dt>
          <dd>{note(agent)}{now && now.state === 'done' && `, ${time(now.seconds)}`}</dd>
        </div>
      </dl>
    </div>
  );
}
