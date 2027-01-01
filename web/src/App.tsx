import { useCallback, useEffect, useRef, useState } from 'react';
import { Spread } from './Spread';
import { RunReport, StepBars } from './RunReport';
import { Upload } from './Upload';
import { Ask } from './Ask';
import type { Example, Run } from './types';

const REPO = 'https://github.com/Aspect022/Research2Text';

export default function App() {
  const [examples, setExamples] = useState<Example[]>([]);
  const [current, setCurrent] = useState<string>('');
  const [runs, setRuns] = useState<Record<string, Run>>({});
  const [error, setError] = useState('');
  const resultRef = useRef<HTMLElement>(null);

  useEffect(() => {
    fetch('/examples/index.json')
      .then((r) => r.json())
      .then((list: Example[]) => {
        setExamples(list);
        const wanted = new URLSearchParams(location.search).get('paper');
        setCurrent(list.find((e) => e.id === wanted)?.id ?? list[0].id);
      })
      .catch(() => setError('The saved examples could not be loaded. Reload the page to try again.'));
  }, []);

  useEffect(() => {
    if (!current || runs[current]) return;
    fetch(`/examples/${current}.json`)
      .then((r) => r.json())
      .then((run: Run) => setRuns((all) => ({ ...all, [current]: run })))
      .catch(() => setError('This example could not be loaded. Reload the page to try again.'));
  }, [current, runs]);

  const choose = (id: string) => {
    setCurrent(id);
    if (id !== 'yours') history.replaceState(null, '', `?paper=${id}`);
  };

  const showUpload = useCallback((run: Run) => {
    setRuns((all) => ({ ...all, yours: run }));
    setCurrent('yours');
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    resultRef.current?.scrollIntoView({ behavior: calm ? 'auto' : 'smooth' });
  }, []);

  const run = runs[current];
  const tabs = [
    ...examples,
    ...(runs.yours ? [{ id: 'yours', name: runs.yours.paper.title, note: 'Your paper' }] : []),
  ];

  return (
    <>
      <header className="bar">
        <a className="name" href="#top">Research2Text</a>
        <nav>
          <a href="#yours">Use your paper</a>
          <a href={REPO}>GitHub</a>
        </nav>
      </header>

      <main id="top">
        <section className="opening">
          <h1>Research papers in. Running code out.</h1>
          <p>
            Research2Text reads a paper, finds the method, writes it as PyTorch code, then runs that
            code and repairs it when it breaks.
          </p>
        </section>

        <section className="result" ref={resultRef} aria-label="Paper and code">
          <div className="picker" role="group" aria-label="Choose a paper">
            {tabs.map((t) => (
              <button key={t.id} aria-pressed={t.id === current} onClick={() => choose(t.id)}>
                <strong>{t.name}</strong>
                <span>{t.note}</span>
              </button>
            ))}
          </div>
          {error && <p className="problem" role="alert">{error}</p>}
          {run ? <Spread key={current} run={run} /> : !error && <div className="spread waiting" aria-busy="true" />}
        </section>

        {run && <RunReport run={run} />}

        {run?.id && <Ask key={run.id} id={run.id} />}

        {run && (
          <section className="time">
            <div>
              <h2>Where the time went</h2>
              <p>
                Each step is a separate agent. Loading the language
                model, writing the code and running it take most of the time.
              </p>
            </div>
            <StepBars steps={run.steps} />
          </section>
        )}

        <Upload onDone={showUpload} />

        <section className="limits">
          <h2>What to expect</h2>
          <dl>
            <div>
              <dt>The data is made up</dt>
              <dd>The code trains on small synthetic data, so it runs anywhere. It does not repeat the paper’s results.</dd>
            </div>
            <div>
              <dt>The test run is small</dt>
              <dd>The test uses a small version of the model. The paper’s own sizes are kept in the config.</dd>
            </div>
            <div>
              <dt>Read it before you use it</dt>
              <dd>A passing run means the code works. It does not prove that every detail matches the paper.</dd>
            </div>
          </dl>
        </section>
      </main>

      <footer>
        <span>Research2Text is open source under the MIT license.</span>
        <a href={REPO}>Read the code on GitHub</a>
      </footer>
    </>
  );
}
