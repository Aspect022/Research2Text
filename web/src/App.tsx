import { useCallback, useEffect, useRef, useState } from 'react';
import { Spread } from './Spread';
import { RunReport } from './RunReport';
import { Agents, time } from './Agents';
import { Understand } from './Understand';
import { Innovate } from './Innovate';
import { Upload } from './Upload';
import { serverIsThere } from './api';
import type { Example, Run } from './types';

const REPO = 'https://github.com/Aspect022/Research2Text';

export default function App() {
  const [examples, setExamples] = useState<Example[]>([]);
  const [current, setCurrent] = useState<string>('');
  const [runs, setRuns] = useState<Record<string, Run>>({});
  const [error, setError] = useState('');
  const [live, setLive] = useState<boolean>();
  const [yoursId, setYoursId] = useState('');
  const resultRef = useRef<HTMLElement>(null);

  useEffect(() => {
    serverIsThere().then(setLive);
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

  const showUpload = useCallback((id: string, run: Run) => {
    setYoursId(id);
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
          <a href="#understand">Understand</a>
          <a href="#recreate">Recreate</a>
          <a href="#innovate">Innovate</a>
          <a href={REPO}>GitHub</a>
        </nav>
      </header>

      <main id="top">
        <section className="opening">
          <h1>Research papers in. Running code out.</h1>
          <p>
            Ask questions across several papers. Turn a paper into PyTorch code that runs. Then improve
            that code with ideas from newer papers.
          </p>
        </section>

        {live !== undefined && <Understand live={live} refresh={Object.keys(runs).includes('yours') ? 1 : 0} />}

        <section className="part" id="recreate" ref={resultRef}>
          <div className="intro">
            <h2>Recreate</h2>
            <p>Nine agents work in a row. They read the paper, find the method, write it as code, then run that code and repair it when it breaks.</p>
          </div>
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

          {run && (
            <>
              <h3 className="how-made">How the agents made it, in {time(run.steps.reduce((n, s) => n + s.seconds, 0))}</h3>
              <Agents key={current} steps={run.steps} run={run} />
              <RunReport run={run} />
            </>
          )}
          <Upload live={!!live} onDone={showUpload} />
        </section>

        {run && live !== undefined && <Innovate key={`${current}${live}`} id={current === 'yours' ? yoursId : current} run={run} live={live} />}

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
              <dt>An idea is not a result</dt>
              <dd>Innovate shows that a change works in the code. One short run on made-up data cannot tell you that it is better.</dd>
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
