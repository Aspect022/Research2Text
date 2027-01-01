export type Example = { id: string; name: string; note: string };

export type Step = {
  id: string;
  label: string;
  state: 'waiting' | 'running' | 'done' | 'failed' | 'skipped';
  seconds: number;
};

export type CodeFile = { path: string; content: string };

export type Method = {
  algorithm_name?: string | null;
  paper_summary?: string | null;
  datasets?: string[];
  training?: Record<'optimizer' | 'loss' | 'epochs' | 'learning_rate' | 'batch_size', string | number | null> & {
    weight_decay?: number | null;
    schedule?: string | null;
  };
  architecture?: {
    layer_types?: string[];
    hidden_dims?: number[];
    key_components?: string[];
    attention_type?: string | null;
  };
};

export type Paper = { id: string; title: string; words: number };
export type Answer = { question: string; answer: string; found: boolean; quotes: { paper: string; quote: string }[] };

export type Change = { path: string; added: number; removed: number; lines: string[] };
export type Applied = {
  files: CodeFile[];
  changes: Change[];
  test: Run['test'];
  compare: { name: string; before: number; after: number; better: boolean | null }[];
};
export type Ideas = {
  /** What the server is doing now, if anything. */
  step?: 'search' | 'change' | 'before' | 'after' | string | null;
  error?: string | null;
  queries?: string[];
  papers?: { number: number; title: string; authors: string[]; year: number; url: string; source: string }[];
  ideas?: { id: number; title: string; what: string; why: string; paper: number; files: string[] }[];
  applied?: Record<string, Applied>;
};

export type Run = {
  paper: { title: string; authors?: string; year?: string; url?: string };
  steps: Step[];
  read: { characters: number; images: number; tables: number; chunks: number };
  method: Method;
  confidence: Record<string, { score: number; source: string; evidence?: string | null }>;
  equations: { text: string; sympy: string | null }[];
  graph?: { nodes: unknown[]; edges: unknown[] };
  files: CodeFile[];
  /** Saved ideas, in examples only. */
  ideas?: Ideas;
  fromTemplate: boolean;
  test: {
    ran: boolean;
    passed: boolean;
    attempts: number;
    entry: string | null;
    output: string;
    failures: string[];
  };
  errors: string[];
};
