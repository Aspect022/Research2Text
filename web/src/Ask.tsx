import { useState } from 'react';
import type { FormEvent } from 'react';
import type { Answer } from './types';

const IDEAS = ['What problem does the paper solve?', 'What data was it trained on?', 'How was it tested?'];

/** Questions about an uploaded paper. The local server answers them from the paper's own text. */
export function Ask({ id }: { id: string }) {
  const [draft, setDraft] = useState('');
  const [waiting, setWaiting] = useState('');
  const [answers, setAnswers] = useState<Answer[]>([]);
  const [problem, setProblem] = useState('');

  const ask = async (question: string) => {
    if (waiting || question.length < 3) return;
    setProblem('');
    setWaiting(question);
    try {
      const reply = await fetch(`/api/runs/${id}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
      });
      const body = await reply.json();
      if (!reply.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'This question could not be answered. Try a shorter one.');
      setAnswers((all) => [body, ...all]);
      setDraft('');
    } catch (e) {
      setProblem(e instanceof TypeError ? 'The local server stopped answering. Start it again, then retry.' : (e as Error).message);
    } finally {
      setWaiting('');
    }
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    ask(draft.trim());
  };

  return (
    <section className="ask" id="ask">
      <div>
        <h2>Ask this paper</h2>
        <p>Answers come only from the paper’s text. The sentence behind each one is checked against the paper.</p>
      </div>
      <div>
        <form onSubmit={submit}>
          <input value={draft} onChange={(e) => setDraft(e.target.value)} maxLength={400}
            aria-label="Your question" placeholder="Ask about the method, the data or the results" />
          <button disabled={!!waiting || draft.trim().length < 3}>{waiting ? 'Reading' : 'Ask'}</button>
        </form>
        <div className="ideas">
          {IDEAS.filter((q) => q !== waiting && !answers.some((a) => a.question === q)).map((q) => (
            <button key={q} disabled={!!waiting} onClick={() => ask(q)}>{q}</button>
          ))}
        </div>
        {problem && <p className="problem" role="alert">{problem}</p>}
        <div className="answers" aria-live="polite">
          {waiting && <article><h3>{waiting}</h3><p>Reading the paper</p></article>}
          {answers.map((a, i) => (
            <article key={answers.length - i}>
              <h3>{a.question}</h3>
              <p>{a.answer}</p>
              {a.quote && <blockquote><span>In the paper</span><mark>{a.quote}</mark></blockquote>}
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
