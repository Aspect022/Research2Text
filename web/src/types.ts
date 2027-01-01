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
  training?: Record<'optimizer' | 'loss' | 'epochs' | 'learning_rate' | 'batch_size', string | number | null>;
  architecture?: {
    layer_types?: string[];
    hidden_dims?: number[];
    key_components?: string[];
    attention_type?: string | null;
  };
};

export type Answer = { question: string; answer: string; found: boolean; quote: string | null };

export type Run = {
  /** Set for a paper you uploaded, while the local server still has it. */
  id?: string;
  paper: { title: string; authors?: string; year?: string; url?: string };
  steps: Step[];
  read: { characters: number; images: number; tables: number; chunks: number };
  method: Method;
  confidence: Record<string, { score: number; source: string; evidence?: string | null }>;
  equations: { text: string; sympy: string | null }[];
  files: CodeFile[];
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
