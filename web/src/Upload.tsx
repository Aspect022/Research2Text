import { useEffect, useRef, useState } from 'react';
import { Agents } from './Agents';
import { call } from './api';
import type { Run, Step } from './types';

/** Uploads only work when the local API is running, because it runs the generated code. */
export function Upload({ live, onDone }: { live: boolean; onDone: (id: string, run: Run) => void }) {
  const [name, setName] = useState('');
  const [steps, setSteps] = useState<Step[]>([]);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const [over, setOver] = useState(false);
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    return () => { alive.current = false; };
  }, []);

  const start = async (file?: File) => {
    if (!file || busy) return;
    setProblem('');
    setSteps([]);
    setName(file.name);
    setBusy(true);
    try {
      const form = new FormData();
      form.append('file', file);
      const { id } = await call<{ id: string }>('/api/runs', { method: 'POST', body: form });
      for (;;) {
        await new Promise((r) => setTimeout(r, 1000));
        if (!alive.current) return;
        const run = await call<{ status: string; steps: Step[]; error: string; result: Run }>(`/api/runs/${id}`);
        setSteps(run.steps);
        if (run.status === 'failed') throw new Error(run.error);
        if (run.status === 'done') {
          onDone(id, { ...run.result, paper: { title: file.name.replace(/\.pdf$/i, '') } });
          break;
        }
      }
    } catch (e) {
      if (alive.current) setProblem((e as Error).message);
    } finally {
      if (alive.current) setBusy(false);
    }
  };

  return (
    <div className="yours" id="yours">
      <div>
        <h3>Use your paper</h3>
        <p>
          The generated code runs on your own computer, in a temporary folder. That is why uploads
          work only in your own copy, not on a public page.
        </p>
      </div>
      {live ? (
        <div>
          <label
            className={`drop${over ? ' over' : ''}${busy ? ' busy' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); start(e.dataTransfer.files[0]); }}
          >
            <input type="file" accept="application/pdf,.pdf" disabled={busy}
              onChange={(e) => { start(e.target.files?.[0]); e.target.value = ''; }} />
            <strong>{busy ? name : 'Choose a PDF'}</strong>
            <span>{busy ? 'This takes a few minutes. Keep this page open.' : 'Or drop it here. Up to 25 MB.'}</span>
          </label>
          {problem && <p className="problem" role="alert">{problem}</p>}
        </div>
      ) : (
        <pre className="commands" tabIndex={0} aria-label="Commands to run it yourself">{`git clone https://github.com/Aspect022/Research2Text
cd Research2Text
pip install -r requirements.txt
npm --prefix web ci
npm --prefix web run build
python src/api.py

# then open http://localhost:8000`}</pre>
      )}
      {steps.length > 0 && <Agents steps={steps} />}
    </div>
  );
}
