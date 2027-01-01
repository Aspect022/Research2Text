import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { call } from './api';
import type { Answer, Paper } from './types';

const IDEAS = ['What problem does each paper solve?', 'How do their methods differ?', 'What data was each one trained on?'];

/** Questions across several papers. Without the local server it shows a saved conversation. */
export function Understand({ live, refresh }: { live: boolean; refresh: number }) {
  const [papers, setPapers] = useState<Paper[]>([]);
  const [off, setOff] = useState<string[]>([]);
  const [answers, setAnswers] = useState<Answer[]>([]);
  const [draft, setDraft] = useState('');
  const [waiting, setWaiting] = useState('');
  const [reading, setReading] = useState<string[]>([]);
  const [problem, setProblem] = useState('');

  useEffect(() => {
    if (live) {
      setAnswers([]);
      call<Paper[]>('/api/papers').then(setPapers).catch(() => {});
    } else {
      fetch('/examples/questions.json').then((r) => r.json())
        .then((saved: { papers: Paper[]; answers: Answer[] }) => { setPapers(saved.papers); setAnswers(saved.answers); }).catch(() => {});
    }
  }, [live, refresh]);

  const add = async (files: File[]) => {
    setProblem('');
    setReading(files.map((f) => f.name));
    for (const file of files) {
      try {
        const form = new FormData();
        form.append('file', file);
        const paper = await call<Paper>('/api/papers', { method: 'POST', body: form });
        setPapers((all) => [...all, paper]);
      } catch (e) {
        setProblem(`${file.name}: ${(e as Error).message}`);
      }
      setReading((all) => all.filter((n) => n !== file.name));
    }
  };

  const remove = (id: string) => {
    setPapers((all) => all.filter((p) => p.id !== id));
    call(`/api/papers/${id}`, { method: 'DELETE' }).catch(() => {});
  };

  const chosen = papers.filter((p) => !off.includes(p.id));
  const ask = async (question: string) => {
    if (waiting || question.length < 3 || !chosen.length) return;
    setProblem('');
    setWaiting(question);
    try {
      const reply = await call<Answer>('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, papers: chosen.map((p) => p.id) }),
      });
      setAnswers((all) => [...all, reply]);
      setDraft('');
    } catch (e) {
      setProblem((e as Error).message);
    } finally {
      setWaiting('');
    }
  };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    ask(draft.trim());
  };
  const open = IDEAS.filter((q) => q !== waiting && !answers.some((a) => a.question === q));

  return (
    <section className="part" id="understand">
      <div className="intro">
        <h2>Understand</h2>
        <p>Put several papers together and ask about all of them at once. Answers come only from their text, and each quote is checked against the paper it is from.</p>
      </div>
      <div className="desk">
        <div className="pile">
          <h3>Papers</h3>
          <ul>
            {papers.map((p) => (
              <li key={p.id}>
                <label>
                  <input type="checkbox" checked={!off.includes(p.id)} disabled={!live}
                    onChange={() => setOff((all) => (all.includes(p.id) ? all.filter((i) => i !== p.id) : [...all, p.id]))} />
                  <span><strong>{p.title}</strong><span>{p.words.toLocaleString('en')} words</span></span>
                </label>
                {live && <button aria-label={`Remove ${p.title}`} onClick={() => remove(p.id)}>Remove</button>}
              </li>
            ))}
            {reading.map((n) => <li key={n} className="reading">Reading {n}</li>)}
          </ul>
          {live ? (
            <label className="add">
              <input type="file" accept="application/pdf,.pdf" multiple disabled={reading.length > 0}
                onChange={(e) => { add([...(e.target.files ?? [])]); e.target.value = ''; }} />
              Add papers
            </label>
          ) : (
            <p>This is a saved conversation. Run your own copy to add your papers.</p>
          )}
        </div>

        <div className="chat">
          <div className="answers" aria-live="polite">
            {!answers.length && !waiting && <p className="empty">{papers.length ? 'Ask your first question.' : 'Add two or more papers to compare them.'}</p>}
            {answers.map((a, i) => (
              <article key={i}>
                <h3>{a.question}</h3>
                <p>{a.answer}</p>
                {a.quotes.map((q) => (
                  <blockquote key={q.quote}><cite>{q.paper}</cite><mark>{q.quote}</mark></blockquote>
                ))}
              </article>
            ))}
            {waiting && <article ref={(el) => el?.scrollIntoView({ block: 'nearest' })}><h3>{waiting}</h3><p>Reading {chosen.length === 1 ? 'the paper' : `${chosen.length} papers`}</p></article>}
          </div>
          {live && (
            <form onSubmit={submit}>
              {open.length > 0 && papers.length > 0 && (
                <div className="ideas">{open.map((q) => <button type="button" key={q} disabled={!!waiting} onClick={() => ask(q)}>{q}</button>)}</div>
              )}
              {problem && <p className="problem" role="alert">{problem}</p>}
              <div className="field">
                <input value={draft} onChange={(e) => setDraft(e.target.value)} maxLength={400} aria-label="Your question" placeholder="Ask about the papers" />
                <button className="main" disabled={!!waiting || !chosen.length || draft.trim().length < 3}>{waiting ? 'Reading' : 'Ask'}</button>
              </div>
            </form>
          )}
        </div>
      </div>
    </section>
  );
}
