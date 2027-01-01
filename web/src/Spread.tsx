import { useEffect, useMemo, useRef, useState } from 'react';
import { Code } from './Code';
import { buildFacts, type Fact } from './links';
import type { Run } from './types';

/** The paper's facts on the left, the code on the right. Choosing a fact marks the lines that use it. */
export function Spread({ run }: { run: Run }) {
  const facts = useMemo(() => buildFacts(run), [run]);
  const first = facts.find((f) => f.places.length) ?? null;
  const [active, setActive] = useState<Fact | null>(first);
  const [step, setStep] = useState(0);
  const [file, setFile] = useState(first?.places[0].file ?? run.files[0]?.path ?? '');
  const scroller = useRef<HTMLDivElement>(null);
  const panel = useRef<HTMLDivElement>(null);

  const source = run.confidence.method_text;
  const place = active?.places[step];
  const shown = run.files.find((f) => f.path === file) ?? run.files[0];
  const marked = new Set(active?.places.filter((p) => p.file === file).map((p) => p.line));

  // Bring the chosen line into view inside the code panel, without moving the page.
  useEffect(() => {
    const box = scroller.current;
    if (!box || !place || place.file !== file) return;
    const line = box.querySelector<HTMLElement>(`[data-line="${place.line}"]`);
    if (!line) return;
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    box.scrollTo({ top: line.offsetTop - box.clientHeight * 0.35, behavior: calm ? 'auto' : 'smooth' });
  }, [place, file]);

  const pick = (fact: Fact) => {
    setActive(fact);
    setStep(0);
    setFile(fact.places[0].file);
    // On phones the code sits below the paper.
    if (matchMedia('(max-width: 860px)').matches) panel.current?.scrollIntoView({ block: 'center' });
  };
  const next = () => {
    if (!active) return;
    const n = (step + 1) % active.places.length;
    setStep(n);
    setFile(active.places[n].file);
  };

  const groups = [...new Set(facts.map((f) => f.group))];

  return (
    <div className="spread">
      <article className="paper">
        <h2>{run.paper.title}</h2>
        {run.paper.authors && (
          <p className="by">
            {run.paper.authors}, {run.paper.year}.{' '}
            {run.paper.url && <a href={run.paper.url}>Read the paper</a>}
          </p>
        )}
        {run.method.paper_summary && <p>{run.method.paper_summary}</p>}
        {source && source.score < 0.5 && (
          <p role="note"><strong>Check this one with care.</strong> {source.evidence}</p>
        )}
        <p className="how">Choose a highlighted detail to see the lines that mention it.</p>
        {groups.map((g) => (
          <section key={g}>
            <h3>{g}</h3>
            <ul className={g === 'Equations' ? 'equations' : 'facts'}>
              {facts.filter((f) => f.group === g).map((f) => (
                <li key={f.id}>
                  {f.places.length ? (
                    <button className="fact" aria-pressed={active?.id === f.id} onClick={() => pick(f)}>
                      {f.label && <span>{f.label} </span>}<mark>{f.text}</mark>
                    </button>
                  ) : (
                    <span className="fact plain" title={g === 'Equations' ? undefined : 'No line in the code uses these words'}>
                      {f.label && <span>{f.label} </span>}{f.text}
                    </span>
                  )}
                </li>
              ))}
            </ul>
          </section>
        ))}
      </article>

      <div className="code" ref={panel}>
        <div className="files" role="group" aria-label="Files">
          {run.files.map((f) => (
            <button key={f.path} aria-pressed={f.path === file} onClick={() => setFile(f.path)}>{f.path}</button>
          ))}
          <CopyButton text={shown?.content ?? ''} />
        </div>
        <div className="lines" ref={scroller} tabIndex={0} aria-label={`Code in ${file}`}>
          {shown && <Code text={shown.content} marked={marked} current={place?.file === file ? place.line : 0} />}
        </div>
        <div className="where" aria-live="polite">
          {active && place ? (
            <>
              <span><mark>{active.text}</mark> is on {active.places.length} {active.places.length === 1 ? 'line' : 'lines'}</span>
              {active.places.length > 1 && <button onClick={next}>Next line ({step + 1} of {active.places.length})</button>}
            </>
          ) : (
            <span>{run.fromTemplate ? 'The AI did not answer, so this is a general template.' : 'No detail chosen'}</span>
          )}
        </div>
      </div>
    </div>
  );
}

function CopyButton({ text }: { text: string }) {
  const [said, setSaid] = useState('Copy file');
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setSaid('Copied');
    } catch {
      setSaid('Copy failed');
    }
    setTimeout(() => setSaid('Copy file'), 1600);
  };
  return <button className="copy" onClick={copy}>{said}</button>;
}
