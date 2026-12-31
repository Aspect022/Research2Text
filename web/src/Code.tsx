import { memo, useMemo } from 'react';

const TOKEN =
  /("""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|[fFrRbB]{0,2}"(?:\\.|[^"\\\n])*"|[fFrRbB]{0,2}'(?:\\.|[^'\\\n])*')|(#[^\n]*)|\b(def|class|return|import|from|as|if|elif|else|for|while|in|not|and|or|is|with|try|except|finally|raise|lambda|yield|pass|break|continue|None|True|False|self|assert|global|del)\b|\b(\d[\d_]*(?:\.\d+)?(?:e[-+]?\d+)?)\b/g;
const KINDS = ['', 'str', 'com', 'key', 'num'];

/** Split Python into lines of coloured pieces. Strings can run over several lines. */
function highlight(text: string) {
  const lines: { kind: string; text: string }[][] = [[]];
  const push = (kind: string, piece: string) => {
    piece.split('\n').forEach((part, i) => {
      if (i) lines.push([]);
      if (part) lines[lines.length - 1].push({ kind, text: part });
    });
  };
  let last = 0;
  for (const m of text.matchAll(TOKEN)) {
    push('', text.slice(last, m.index));
    push(KINDS[m.findIndex((g, i) => i > 0 && g !== undefined)], m[0]);
    last = m.index + m[0].length;
  }
  push('', text.slice(last));
  return lines;
}

export const Code = memo(function Code({ text, marked, current }: { text: string; marked: Set<number>; current: number }) {
  const lines = useMemo(() => highlight(text.replace(/\n+$/, '')), [text]);
  return (
    <pre>
      {lines.map((pieces, i) => {
        const n = i + 1;
        const cls = marked.has(n) ? (n === current ? 'hit now' : 'hit') : undefined;
        return (
          <div key={n} data-line={n} className={cls}>
            <span className="n" aria-hidden="true">{n}</span>
            <code>{pieces.map((p, j) => (p.kind ? <span key={j} className={p.kind}>{p.text}</span> : p.text))}{'\n'}</code>
          </div>
        );
      })}
    </pre>
  );
});
