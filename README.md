# Kinthread LLM model

**The from-scratch language model behind [Kinthread](https://github.com/ArAnirudh2901/Kinthread). It reads a family
story or a blood-relation exam question and writes down the family facts the text states. An exact solver then works
out how two people are related and shows each step.**

Everything here was written and trained from scratch in PyTorch: the selected 39.5M-parameter v10 reader (release
**v10-r15**), and the legacy v8 pipeline (a 13M-parameter relation model plus a 5.1M-parameter name finder). Small C
engines compiled to WebAssembly run the models in the browser. Training data, evaluation code and the browser engines
are included.

## Current model: v10-r15

v10-r15 is the selected model. It has served https://kinthread.pages.dev since 2026-11-03, when the owner asked for it
to be deployed. It replaced v10-r8p, which served from 2026-10-27.

| | |
| --- | --- |
| Checkpoint | `runs/v10-r15-final/best.pt`: step 2,000 of a 6,000-step run; 158,749,139 bytes; SHA-256 `9ec3886a9c15b14f7598d27ee2821197cf423d494645ab76863dc2e5444102f3` |
| Architecture | v10 reader (`model_reader.py`): 16 layers, 6 heads, width 384; rotary positions (RoPE); RMSNorm with query/key norm; SwiGLU feed-forward; input and output embeddings tied; pointer-copy head; prefix-LM mask (the question attends both ways, the facts left to right) |
| Size | 39,497,985 parameters, exact fp32 (never quantized or distilled) |
| Vocabulary | 28,836 tokens: words and sub-word pieces, people `@0`–`@31`, unnamed people `#1`–`#16`, and the fact language |
| Context | 512 tokens (question plus written facts) |
| Training | Warm start from r13 (r8p plus twin-consistency training), with `data/hard_v1.jsonl.gz` (30,000 hard constructions from `build_hard.py`) and `data/teach_sg3.jsonl.gz` (554 teacher-labelled rows, repeated 4 times). Twins stay on. Trained on a Colab T4 (`colab/r15/`). |
| People and names | v10 has no separate name model: `kinlogic/prepare.py` finds people by rule, and name genders come from a name table (`runs/names-v1/`). The 5.1M name finder (`runs/name-tagger-v4/tagger.pt`: 4 layers, 4 heads, width 256; 5,123,072 parameters) belongs to the legacy v8 pipeline. |

### Results

Real exam questions are scraped from exam-practice sites. They are used for evaluation only and are never trained on.
They are split by question hash into dev and locked test. The locked test is scored once, after the model is chosen on
dev. "Fair" leaves out broken questions; "verified" counts only questions whose answer key was checked.

| Measure | v10-r15 | v10-r8p (previous) |
| --- | --- | --- |
| Dev, fair | 532/714 = 74.5% | 528/714 = 73.9% |
| Dev, verified | 508/650 = 78.2% | 77.2% |
| Locked test, fair | 477/689 = 69.2% | 474/689 = 68.8% |
| Locked test, verified | 469/640 = 73.3% | 462/640 = 72.2% |
| Locked test, raw | 490/721 = 68.0% | — |
| Consistency (same answer across rewordings) | 0.99 | 0.94 |
| Gauntlet (1,140 generated hard questions) | 0.950 | 0.950 |

Read these numbers with care:

- r15 is best on every measure, but its dev gain over r8p is not significant (16 wins, 12 losses, p = 0.57). It does
  not meet the 2-point adoption rule; the owner chose to deploy it (`results/r15/D_local/decision.json`).
- The 85% accuracy target is not met.
- Scores on generated questions (about 97%) measure the generator's own distribution, not real-world accuracy. The gap
  to real questions is the main open problem.
- Dev and locked scores use the full dev setting `all`: `--adaptive 1.0 --hybrid --verifier verifier.json --cover
  --split_search --para 2 --k 16`, with r15's own verifier. The website reads with fewer views for speed (no
  paraphrase votes, no adaptive re-read), so its accuracy has not been measured separately.

## How it works

```text
question ─► prepare ─► exact readers ─► v10 reader ─► fact readings ─► exact engine ─► exam layer ─► answer + steps
            (@k ids)   (rules, speech,   (beam search,                  (every family    (vote, options,
                        codes)            grammar-checked)               that fits)       explanation)
```

1. **Prepare** (`kinlogic/prepare.py`). Cleans the pasted text, fixes typos in relation words, sets the answer options
   aside, and replaces every person with a placeholder: names, single letters ("A is the brother of B") and
   descriptions ("a man"). The model learns from the wording, not from what names usually mean.
2. **Exact readers** (`kinlogic/rules.py`, `speech.py`, `codes.py`). Rule-based readers handle the sentence shapes and
   codes they fully understand ("P + Q means P is the son of Q"). The model reads the rest. Where the rules understand
   only some clauses, those exact facts are merged into the model's readings (`--hybrid`).
3. **Reader** (`model_reader.py`, `reader.py`). The v10 reader writes the facts in a small fact language
   (`kinlogic/facts.py`), for example:

   ```text
   @1 mother #1 ; #1 brother #2 ; #2 son @0 ; ask @1 @0
   ```

   "x REL y" means y is x's REL; `ask x y` asks how y is related to x. A beam search returns several readings. A
   grammar mask lets it write only valid statements, about people in the question. The copy head copies names and
   relation words from the question instead of guessing them.
4. **Engine** (`kinlogic/engine.py`, `kinlogic/kin.py`). Builds every family that fits a reading and answers the question
   in each one. It follows exam conventions: a child's parents are married to each other; siblings share both parents;
   no step- or half-relations; different names are different people. The result is one answer, an answer that
   depends on an open gender or side, "not related", or "contradiction". `kin.py` names the path it finds, including
   in-laws and "second-cousin once removed".
5. **Exam layer** (`kinlogic/exam.py`). Every reading is solved. Readings that contradict themselves drop out, and
   the rest vote for an option, weighted by the reader's score and a small learned verifier. It then matches the
   answer to the options and writes the worked explanation. It handles relation, who, how-many, gender, pair,
   statement-check, data-sufficiency and coded-expression questions.

Answer-time extras, each chosen on dev: sentence-level search checked by the engine (`--split_search`), a wider
re-read when the vote is close (`--adaptive`), votes over renamed copies of the question (`--para`), and a penalty for
readings that leave a named person out (`--cover`).

## Contents

```text
model_reader.py      v10 reader (RoPE, RMSNorm, SwiGLU, copy head, prefix-LM; optional loops, Canon, gates, grammar encoder)
reader.py            vocabulary, example encoding, grammar-constrained beam search with a key/value cache, losses
train_reader.py      trains the reader (verified pool, CLUTRR, rewrites, focus rows, twins; EMA; real-dev selection)
kinlogic/            prepare, exact readers, fact language, engine, kin words, exam layer, generators, verifier
eval/                real-question scoring (run_real), locked test, gauntlet, consistency, traces, leak guard
build_*.py           dataset builders (verified pool, mixes, hard constructions, focus rows, corrections)
export_reader_web.py exports the v10 reader for the browser (exact fp32)
web/                 C engines compiled to WebAssembly: reader_engine.c + reader.js (v10), engine.c + kinship.js (v8)
colab/               Kaggle and Colab notebooks for every run (r8 to r15)
results/             decision records and scores per run
tests/               unit tests (no torch needed for most)
qa_data.py, train_qa.py, ask_qa.py, eval_pipeline.py, fast_qa.py, export_web.py   legacy v8 relation model
name_tagger.py       trains and runs the name finder
train.py, dataset.py, model_gpt.py, orchestrator.py, utils.py   the base tiny-LLM training setup
```

### Where the weights are

Git tracks the v8 relation model (`runs/clutrr-qa-v8/best.pt`), the name finder (`runs/name-tagger-v4/tagger.pt`), and
the earlier v10-r7 and v10-r13 checkpoints (split into parts under 100 MB, with `.sha256` files).

The r15 and r8p checkpoints are **not** in git. They sit in the local, git-ignored `runs/v10-r15-final/` and
`runs/v10-r8p-final/`. r15 is also on Google Drive (`MyDrive/kinthread/runs/v10-r15`). The browser export of r15 is
tracked in the Kinthread website repo, in `vendor/kinship/v10-model/`.

To add r15 here, split `best.pt` into parts under 100 MB, as r13 is, and keep `best.pt.sha256`.

## Quick start

```bash
git clone https://github.com/ArAnirudh2901/Kinthread-llm-model.git
cd Kinthread-llm-model
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python verify_model.py      # tracked checkpoints and exported files match model_manifest.json
```

Answer a question with the v10 reader (needs `runs/v10-r15-final/best.pt`; see above):

```python
import torch
from eval.evaluate import load
from reader import generate
from kinlogic.exam import answer

dev = torch.device('cpu')
model, vocab = load('runs/v10-r15-final/best.pt', dev)
res = answer('A is the brother of B. C is the father of A. How is C related to B?',
             lambda batch: generate(model, vocab, batch, dev, k=8))
print(res['answer'], res['status'], res['confidence'])   # father unique 1.0
print(res['explanation'])
```

With the legacy v8 model:

```bash
python ask_qa.py --story "Ashley's daughter, Lillian, asked her mom to read her a story. Nicholas's sister Lillian asked him for some help." --query Ashley Nicholas
```

## Training and evaluation

```bash
python train_reader.py --help                       # every training option
python -m eval.run_real --ckpt runs/v10-r15-final/best.pt --split dev --adaptive 1.0 --hybrid \
    --verifier runs/v10-r15-final/verifier.json --cover --split_search --para 2 --k 16
```

- Real-question scoring needs the private questions in `data/real_questions/`. They are never tracked in git.
- The locked test (`--split test`, or `--split locked2` for the second locked set) is scored once per selected model.
  Never use it for tuning.
- `python -m eval.gauntlet` and `python -m eval.consistency` score the generated hard questions and repeatability.
- Heavy runs go to Kaggle or Colab (`colab/r15/` is the final run). On an 8 GB Mac, keep batches at 64 and set
  `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.35`. Score long splits in chunks with `--start N --limit M`.

## Browser engine

`export_reader_web.py` exports the v10 reader as exact fp32. `web/reader_engine.c` and `web/reader.js` run it in
SIMD and scalar WebAssembly builds, single-threaded or with threads. On 50 generated prompts, the JS wrapper matches
PyTorch through prefill, cache growth and a cached decode (max log-prob difference `2.27e-4`, probability `7.82e-5`).
The website runs the exam layer and engine in Pyodide, from the same `kinlogic` code. Node timing on the site path for
r15: start 1.7 s; questions the exact readers answer 4–155 ms; questions the model reads about 1.0–1.1 s (4 threads).
These checks do not establish broad browser parity, calibrated confidence, or low-power-device performance.

## Legacy v8 relation model

The v8 model is a 13M-parameter GPT trained on CLUTRR stories. The 5.1M name finder first marks every person, and
each name becomes an id. The model then writes the chain of facts from one person to the other, then the answer. Its search may only choose relation words and people from the story. A step checker, trained
on deliberately wrong chains, lowers the weight of facts the story does not state.

| Measure | Score |
| --- | --- |
| CLUTRR validation | 89.8% |
| CLUTRR validation with distractor sentences | 78.2% |
| CLUTRR test (longer chains than training) | 44.8% |
| Name model: held-out places wrongly tagged as people | about 7% |
| Browser speed (Apple M2, Chrome, WebAssembly, 4 threads) | about 26 ms per question |

```bash
python name_tagger.py --out runs/my-tagger
python train_qa.py --out_dir runs/my-qa
python eval_pipeline.py --ckpt runs/my-qa/best.pt --tagger runs/my-tagger/tagger.pt
python export_web.py --qa runs/clutrr-qa-v8/best.pt --tagger runs/name-tagger-v4/tagger.pt --out web/model
cd web && ./build.sh && node test/test_node.mjs   # needs Emscripten; must match test/golden.json
```

## Integrity

Weights, checkpoints and data are marked `binary` in `.gitattributes`, so git never converts a byte on any OS.
`python verify_model.py` checks every tracked checkpoint and exported file against `model_manifest.json` (size and
SHA-256). `cd data && shasum -a 256 -c SHA256SUMS` checks the data. The browser engine checks a CRC-32 of the weights
every time it loads them.

## Data

The kinship stories come from **CLUTRR** (Sinha et al., *CLUTRR: A Diagnostic Benchmark for Inductive Reasoning
from Text*, EMNLP 2019, Facebook AI Research), distributed under CC BY-NC 4.0: free to use with attribution, not
for commercial use. Most other training rows are generated by `kinlogic/generate.py` and checked by the engine.

### Balanced speech and long-story supplement

`data/balanced_question_formats_v1.jsonl.gz` is a separately audited training candidate with equal direct-speech,
indirect-speech, and long-story counts. It balances 25 canonical answer types at 50 rows per type in each format
(3,750 rows total); long stories follow configured 80–240-word bands (the checked run ranges from 81–187
words). Every row is parsed by the project's exact reader and solved before acceptance. The manifest records counts
and SHA-256. Generate it with `python3 generate_balanced_question_types.py`; see
[SYNTHETIC_DATASET_PLAN.md](SYNTHETIC_DATASET_PLAN.md) for the quotas, validation, and optional language-model
rewriting contract.

This supplement does not alter the selected checkpoint or claim real-exam accuracy. Review its manifest and use a
development evaluation before including it in a training run.

### Gemini rewrite candidate

The separate `data/gemini_synthetic_v1.jsonl.gz` pool contains 1,015 accepted rewrites from 2,069 source attempts
(49.1% acceptance); its 204-row focus subset, audit log, and resumable state are also included. The generator spaces
tracked Gemini requests by at least 8 seconds and verifies rewritten facts and answers with the project readers and
solver. This pool is not balanced by answer type or question format, and it includes rare/extreme relation labels;
keep it separate from the 3,750-row balanced supplement until its label distribution and training-pool overlap are
audited. Neither candidate was used to train v10-r8p. See [SYNTHETIC_DATASET_PLAN.md](SYNTHETIC_DATASET_PLAN.md)
for the full handoff and current long-story diagnostic.

## Related

- [Kinthread](https://github.com/ArAnirudh2901/Kinthread): the website that runs this model in the browser.
- [LLM-From-Scratch](https://github.com/ArAnirudh2901/LLM-From-Scratch): the full learning project, from attention
  to this model. This repo is its `2_Training_Tiny_LLM` folder, history included.
- `JOURNEY.md` (the story and lessons), `RESEARCH.md`, `HANDOFF.md` and `AGENTS.md` (maintainer handbook).

## License

Code: [Apache License 2.0](LICENSE). CLUTRR data: CC BY-NC 4.0 (see Data).
