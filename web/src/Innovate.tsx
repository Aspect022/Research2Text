import { useEffect, useRef, useState } from 'react';
import { call } from './api';
import { RunReport } from './RunReport';
import type { Change, Ideas, Run } from './types';

const WORK: Record<string, string> = {
  search: 'Searching for newer papers, then reading the code',
  change: 'Changing the code',
  before: 'Running the first version again',
  after: 'Running the new version',
};
const show = (n: number) => n.toLocaleString('en', { maximumFractionDigits: 4 });

/** Newer papers, the changes they suggest, and both versions of the code side by side. */
export function Innovate({ id, run, live }: { id: string; run: Run; live: boolean }) {
  const [state, setState] = useState<Ideas>(run.ideas ?? {});
  const [open, setOpen] = useState<number>();
  const [problem, setProblem] = useState('');
  const result = useRef<HTMLDivElement>(null);
  const working = !!state.step;

  // Work that is already done on the server comes back after a reload.
  useEffect(() => {
    if (live) call<Ideas>(`/api/runs/${id}/ideas`).then((s) => (s.ideas || s.step) && setState(s)).catch(() => {});
  }, [id, live]);

  useEffect(() => {
    if (!working) return;
    const timer = setInterval(() => {
      call<Ideas>(`/api/runs/${id}/ideas`).then(setState).catch((e: Error) => { setProblem(e.message); setState((s) => ({ ...s, step: null })); });
    }, 800);
    return () => clearInterval(timer);
  }, [working, id]);

  const start = async (path: string, step: string) => {
    setProblem('');
    try {
      await call(path, { method: 'POST' });
      setState((s) => ({ ...s, step, error: null }));
    } catch (e) {
      setProblem((e as Error).message);
    }
  };

  const shown = open ?? Number(Object.keys(state.applied ?? {})[0]);
  const done = state.applied?.[shown];
  const idea = state.ideas?.find((i) => i.id === shown);
  useEffect(() => {
    if (done && open) result.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, [done, open]);

  return (
    <section className="part" id="innovate">
      <div className="intro">
        <h2>Innovate</h2>
        <p>Search for newer papers that improve this method, pick one idea, and let the AI build it into the code. Then both versions run, so you can see what changed.</p>
      </div>

      {!state.ideas && (
        <div className="begin">
          {live ? (
            <button className="main" disabled={working} onClick={() => start(`/api/runs/${id}/ideas`, 'search')}>
              {working ? WORK[state.step!] : `Find ideas for ${run.paper.title}`}
            </button>
          ) : (
            <p>There are no saved ideas for this paper. Run your own copy to search for some, or open another example.</p>
          )}
        </div>
      )}
      {(problem || state.error) && <p className="problem" role="alert">{problem || state.error}</p>}

      {state.ideas && (
        <>
          <p className="searched">
            Searched for {state.queries!.map((q, i) => <span key={q}>{i > 0 && (i === state.queries!.length - 1 ? ' and ' : ', ')}<q>{q}</q></span>)}. Found {state.papers!.length} newer papers.
            {live && <> <button className="again" disabled={working} onClick={() => start(`/api/runs/${id}/ideas`, 'search')}>{state.step === 'search' ? 'Searching' : 'Search again'}</button></>}
          </p>
          <ol className="cards">
            {state.ideas.map((i) => {
              const paper = state.papers![i.paper - 1];
              const ready = state.applied?.[i.id];
              const mine = working && open === i.id;
              return (
                <li key={i.id} className={shown === i.id && ready ? 'on' : ''}>
                  <h3>{i.title}</h3>
                  <p>{i.what}</p>
                  <p>{i.why}</p>
                  <p className="from">From <a href={paper.url}>{paper.title}</a>, {paper.year}</p>
                  {ready ? (
                    <button onClick={() => setOpen(i.id)}>Show the result</button>
                  ) : live ? (
                    <button className="main" disabled={working} onClick={() => { setOpen(i.id); start(`/api/runs/${id}/ideas/${i.id}`, 'change'); }}>
                      {mine ? WORK[state.step!] : 'Build this into the code'}
                    </button>
                  ) : <p className="soft">Not built yet</p>}
                </li>
              );
            })}
          </ol>
        </>
      )}

      {done && idea && (
        <div ref={result} className="outcome">
          <h3>{idea.title}: {done.test.passed ? 'built, and it runs' : 'built, but it does not run'}</h3>
          {done.compare.length > 0 && (
            <table>
              <thead><tr><th>Measure</th><th>First version</th><th>With the idea</th></tr></thead>
              <tbody>
                {done.compare.map((c) => (
                  <tr key={c.name}>
                    <th>{c.name}</th>
                    <td>{show(c.before)}</td>
                    <td className={c.better === null ? '' : c.better ? 'up' : 'down'}>{show(c.after)}{c.better !== null && <span>{c.better ? 'better' : 'worse'}</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <p className="soft">One run each, on the same small made-up data. It shows that the idea works in the code. To know if it is better, train both on the real data.</p>
          <Diff changes={done.changes} />
          <RunReport run={{ ...run, files: done.files, test: done.test }} />
        </div>
      )}
    </section>
  );
}

function Diff({ changes }: { changes: Change[] }) {
  const [file, setFile] = useState(changes[0]?.path);
  const current = changes.find((c) => c.path === file) ?? changes[0];
  if (!current) return null;
  return (
    <div className="code diff">
      <div className="files" role="group" aria-label="Changed files">
        {changes.map((c) => (
          <button key={c.path} aria-pressed={c === current} onClick={() => setFile(c.path)}>{c.path} <ins>+{c.added}</ins> <del>−{c.removed}</del></button>
        ))}
      </div>
      <div className="lines" tabIndex={0} aria-label={`Changes in ${current.path}`}>
        <pre>
          {current.lines.map((l, i) => {
            const kind = l.startsWith('+') ? 'add' : l.startsWith('-') ? 'cut' : l.startsWith('@@') ? 'skip' : undefined;
            return <div key={i} className={kind}><span className="n" aria-hidden="true">{kind === 'add' ? '+' : kind === 'cut' ? '−' : ''}</span><code>{kind === 'skip' ? '…' : l.slice(1)}{'\n'}</code></div>;
          })}
        </pre>
      </div>
    </div>
  );
}
