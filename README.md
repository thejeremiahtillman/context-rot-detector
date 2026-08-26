# context-rot-detector

Measures whether a long-running agent session's answer quality degrades as
context grows, and flags the depth where compaction/pruning should
happen — before that degradation shows up as a wrong answer in
production.

## How it works

1. **Probes** (`src/probes.py`) — 8 fixed "needle" facts (a secret key, a
   port number, an on-call name, etc.), each with a question and the
   substring that counts as correct recall. This is the standard
   needle-in-a-haystack long-context eval methodology.
2. **Transcript synthesis** (`src/transcript.py`) — plants every needle
   once near the start of a synthetic session, then pads with unrelated
   filler conversation until the transcript reaches a target token depth
   (measured with real `tiktoken` `cl100k_base` encoding, not a word-count
   proxy).
3. **Harness** (`src/harness.py`) — at each requested depth, asks every
   probe question `--trials` times (LLM sampling is stochastic, so single
   trials are noisy) and records the fraction answered correctly.
4. **Rot detection** (`src/rot_detector.py`) — walks the accuracy-vs-depth
   curve and flags the first depth where accuracy drops below a threshold
   *and stays there* (sustained drop), specifically to avoid firing on a
   single noisy dip that recovers at the next depth.
5. **Plot** (`src/plot.py`) — real matplotlib output, `report/context_rot.png`.

## Usage

```bash
pip install -r requirements.txt
python3 cli.py --model synthetic --trials 12
```

`report/context_rot.png` and `report/results.json` in this repo are from
an actual run of that command, not hand-drawn — reproduce them yourself
with the command above (a fixed random seed makes the synthetic run
deterministic, so you should get the same curve).

To run against a real model instead of the synthetic one:

```bash
ANTHROPIC_API_KEY=sk-... python3 cli.py --model anthropic --depths 500,2000,5000,10000,20000 --trials 5
# or
OPENAI_API_KEY=sk-... python3 cli.py --model openai --depths 500,2000,5000,10000,20000 --trials 5
```

**No API key was available in the environment this was built in** — the
plot and results committed here are from `--model synthetic`, i.e. a
controllable test double with a *known, injected* accuracy-vs-depth curve
(`src/models.py::SyntheticDecayModel`), not a real language model. The
synthetic model exists specifically so the harness/detector/plot pipeline
can be verified end-to-end against a ground truth: `tests/test_end_to_end_synthetic.py`
checks that the detected rot point lands near where the *known* injected
curve actually crosses the threshold. Running this against a real model
is a one-line change (`--model anthropic` or `--model openai` with a key
set) but hasn't been done here — treat the "does this measure a real
model's real degradation" question as open until someone runs it that way.

## Tests

```bash
pip install pytest
python3 -m pytest tests/ -v
```

9 tests: rot-detection logic (monotonic decay, a single noisy dip that
must NOT be flagged, never-drops, always-below-threshold), transcript
generation (needle facts actually present verbatim, deterministic given a
seed, reaches target depth), and the full pipeline against the synthetic
model.

## Limitations

- **The synthetic model is the only thing actually verified here.**
  Whether this methodology finds real, meaningful rot points in real
  models is untested in this repo — see the API-key caveat above.
- **8 probes, one fact category (short factual recall).** Doesn't test
  reasoning-quality decay, instruction-following decay, or multi-hop
  recall — only "can it retrieve one planted fact."
- **Filler content is synthetic and repetitive** (drawn from a small fixed
  pool of distractor sentences), not real conversation — real sessions
  have very different token statistics and may rot differently.
- **The rot-point definition is a simple threshold-and-sustain rule**, not
  a statistical change-point detection method — it's transparent and easy
  to reason about, but a noisier real-world curve could still fool it in
  ways the unit tests here don't cover.
