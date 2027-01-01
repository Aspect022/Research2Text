# Research2Text

Research papers in. Running code out.

Rebuilding a model from its paper takes days: details are missing, the math is dense, and code that an AI
writes from it often contains guesses. Research2Text works in three parts:

- **Understand**: ask questions across several papers. Every quote is checked against the paper it is from.
- **Recreate**: nine agents read a paper, find the method, write it as PyTorch code, run that code and repair it
  when it breaks. You see which lines each detail of the paper ended up in.
- **Innovate**: search for newer papers, pick an idea, and have it built into the code with one click. Both
  versions run, so you can compare them.

[![Watch the demo](docs/cover.webp)](https://jayeshrl.vercel.app/projects?project=research2text)

[Watch the demo video](https://jayeshrl.vercel.app/projects?project=research2text)

## Run it

You need Python 3.10 or newer, Node 20 or newer, and one AI option from the list below.

```bash
git clone https://github.com/Aspect022/Research2Text
cd Research2Text
pip install -r requirements.txt
npm --prefix web ci
npm --prefix web run build
python src/api.py
```

Open http://localhost:8000. Three saved examples are ready to look at, and you can add your own PDF.
A paper takes about three to five minutes.

To see only the saved examples, you do not need Python: `npm --prefix web ci && npm --prefix web run dev`.

### Choose the AI

| Option | Setup |
|---|---|
| Ollama (default) | Install [Ollama](https://ollama.com), then `ollama pull gpt-oss:120b-cloud`. Other models are listed in `src/config.py`. |
| Claude | Install and sign in to [Claude Code](https://claude.com/claude-code), then set `LLM_PROVIDER=claude`. `CLAUDE_MODEL` and `CLAUDE_CODER_MODEL` choose the models. |

## Safety

The generated code runs on your computer, in a temporary folder, as your user. It is not a locked
box. For that reason the API only listens on your own computer and refuses requests from other
websites. Do not put it on a public server. The website without the API is safe to publish, because
it only shows saved results.

## How it works

| Step | What it does |
|---|---|
| Read the PDF | Takes out the text, figures, tables and equations |
| Look at figures and tables | Describes them when there are any it can read |
| Split the text | Cuts the paper into overlapping parts and embeds them |
| Find the method | Picks the method sections, and the passages elsewhere that give training settings. An AI reads them, and each answer is checked against the paper's text |
| Read the equations | Turns LaTeX formulas into SymPy where it can. Text from a paper is never run as code |
| Match the datasets | Compares dataset names with a known list |
| Write the code | An AI writes `model.py`, `train.py` and `utils.py` |
| Map what was found | Builds a small graph of the paper |
| Run and repair | Runs `train.py`. If it fails, the error goes back to the AI, for up to three tries |

The agents are in `src/agents/`, and `src/agents/orchestrator.py` runs them in order.

## What to expect

- The code trains on small synthetic data. It does not repeat the paper's results.
- The test uses a small version of the model. The paper's own sizes are kept in the config.
- A passing run means the code works. It does not prove that every detail matches the paper.
- If no method section is found, the result says so and its confidence is low. Check such code with extra care.
- The AI reads up to about 60,000 characters of a paper. For a local model with a small context window, lower
  `MAX_METHOD_CHARS` and `MAX_SETTINGS_CHARS` in `src/config.py`.

## Save your own example

```bash
python src/save_example.py paper.pdf --id mypaper --title "Title" --authors "Someone et al." --year 2024 --url https://arxiv.org/abs/...
```

Then add it to `web/public/examples/index.json`.

## Understand: ask several papers

Add PDFs under "Understand" and ask about all of them at once. Reading a paper takes a few seconds, because no code
is written for it. Answers come only from the papers' text. The server checks that each quote is really in the paper
it names, and drops it if it is not.

## Innovate: build in an idea from a newer paper

"Find ideas" searches arXiv and Semantic Scholar for newer work on the parts of the method. Each idea has to rest on
one of the papers found. "Build this into the code" changes the code, then runs the first and the new version with the
same made-up data, seed and number of steps. That shows the idea works in the code. To know whether it is better,
train both on the real data. The code is in `src/innovate.py`.

The older Streamlit app can search across several papers. Start it with `streamlit run src/app_streamlit.py`. See the [Streamlit guide](docs/STREAMLIT_GUIDE.md).

## Tests

```bash
python -m pytest tests/unit
python -m pytest tests          # also runs the whole pipeline, which is slower
```

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md). Report problems in the
[issues](https://github.com/Aspect022/Research2Text/issues). Licensed under [MIT](LICENSE).
