import type { Run, Step } from './types';

/** The last line of a Python traceback says what went wrong. */
const reason = (error: string) => error.trim().split('\n').filter((l) => l.trim()).pop() ?? 'Unknown error';

export function RunReport({ run }: { run: Run }) {
  const { test } = run;
  const tries = test.failures.length + (test.passed ? 1 : 0);
  let title = 'The code was not run';
  if (test.passed) title = test.failures.length ? `It broke, got repaired, then ran` : 'It ran on the first try';
  else if (test.ran) title = 'It still does not run';

  return (
    <section className="report">
      <div className="tries">
        <h2>{title}</h2>
        {test.ran ? (
          <ol>
            {test.failures.map((f, i) => (
              <li key={i} className="bad">
                <strong>Try {i + 1} failed</strong>
                <code>{reason(f)}</code>
                {i + 1 < tries && <span>The error went back to the AI, which changed the code.</span>}
              </li>
            ))}
            {test.passed && (
              <li className="good">
                <strong>Try {tries} worked</strong>
                <span>{test.entry} finished without errors.</span>
              </li>
            )}
          </ol>
        ) : (
          <p>The code has a syntax error, or no file could be started.</p>
        )}
      </div>
      {test.output && (
        <figure>
          <figcaption>What <code>{test.entry}</code> printed</figcaption>
          <pre tabIndex={0}>{test.output.trim()}</pre>
        </figure>
      )}
    </section>
  );
}

const time = (s: number) => (s < 0.05 ? 'at once' : s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`);
const words: Record<Step['state'], string> = { waiting: 'waiting', running: 'working', done: '', failed: 'failed', skipped: 'not needed' };

export function StepBars({ steps }: { steps: Step[] }) {
  const longest = Math.max(...steps.map((s) => s.seconds), 1);
  return (
    <ol className="steps">
      {steps.map((s) => (
        <li key={s.id} className={s.state}>
          <span>{s.label}</span>
          <span className="track"><i style={{ width: `${s.state === 'running' ? 100 : (s.seconds / longest) * 100}%` }} /></span>
          <span className="secs">{words[s.state] || time(s.seconds)}</span>
        </li>
      ))}
    </ol>
  );
}
