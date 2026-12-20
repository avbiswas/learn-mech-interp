# Transcoders: tracing an idea through Qwen3-0.6B

In `04-circuits/` we read attention heads one at a time. Here we trace through the MLPs: swap each one for a **transcoder** (a wide, sparse stand-in whose features mostly mean one thing), walk back from the answer, then test the result in the real model.

Every number below comes from `out/*.json`. The first run downloads Qwen3-0.6B and the 28 transcoder layers (~19 GB) from Hugging Face. The script numbers carry on from `04-circuits/`, where this work started.

| Script | What it does | Reads |
| --- | --- | --- |
| `tracing.py` | The tracer, from scratch; every script except `12` uses it | |
| `05_trace_circuit.py` | Tokyo → Japan → yen, and the France swap | |
| `06_transcoder_quality.py` | How well each transcoder stands in for its MLP | |
| `07_explore.py` | Hunts for more circuits with pairs of prompts | |
| `08_followups.py`, `09_strengthen.py` | Concept swaps, one concept in several languages, video-game steering, with controls | |
| `10_grid.py`, `12_grid_plots.py` | Swap grids for currencies, cities, animals and sports, and their heatmaps | `12` reads `10` |
| `11_langswap.py` | Swaps using only the features shared by two languages | `09` |
| `13_round3.py` | Full currency names, steering strength, French | `09`, `10` |
| `14_themes.py`, `15_settings.py` | Steering toward other themes (space, horror, pirates) | |
| `16_suppress.py` | What pushes an answer down | `05` |

Run the scripts from inside this folder (`cd 05-transcoders`), because most write to `out/` relative to where you are. `out/05_trace_circuit.json` and `out/07_explore.json` are too big for the repo (2 MB and 29 MB), so rerun `05` and `07` to get them. The graph and the results page already include what they need from both.

- **Results page:** open `report/index.html`. After new runs, rebuild its data with `uv run python report/build.py`; it needs both big files.
- **Interactive graph:** open `live/graph.html`. See [`live/README.md`](live/README.md).

## Tracing an idea: Tokyo → Japan → yen

```sh
uv run python 05_trace_circuit.py     # needs the 28 transcoder layers, ~19 GB, downloaded on first use
```

**Question.** "Fact: the currency used in the country whose capital is Tokyo is the" → " yen" (94%). The prompt never says "Japan". Is there a Japan step in the middle?

**Method** (`tracing.py`, from scratch, no circuit-tracer library). Model: Qwen3-0.6B. Transcoders: [`mwhanna/qwen3-0.6b-transcoders-lowl0`](https://huggingface.co/mwhanna/qwen3-0.6b-transcoders-lowl0), one per layer, 163,840 features each, about 13-18 firing per word.
1. Run the real model and record every layer's MLP input and output.
2. Swap each MLP for its transcoder; what it misses is kept as an error term, so the output is unchanged (checked: max logit difference 1e-5).
3. Freeze attention patterns and norms at their values on this prompt. Every feature's input is then a weighted sum of earlier features, and one backward pass gives "how much did each feature push this one".
4. Walk back from " yen", layer by layer, keeping the features that carry 80% of the influence (at most 12 per layer).
5. Name features by what they write (decoder through the unembedding) and by the Wikipedia text (2,000 HotpotQA paragraphs) that makes them fire hardest.

**Result: the circuit.** 80% of the influence on " yen" runs through features, 12% through error terms, 9% straight from the words. At the last word:
- **Japan features**, though "Japan" is never written: L20 #18824 writes "Japan, Tokyo, Korea"; L21 #136683 writes "Japanese, Japan, Osaka"; L23 #147945 writes Japanese names ("Kyoto, Hiro, Toshiba"), fires on "a Japanese manga series written by". Earlier, at " Tokyo", L17 #109547 fires on "Ethiopia–Japan relations".
- **Currency features**: L20 #60979 writes "currency", L23 #102211 "coin, money", L24 #137304 "dollar, yuan".

**Check in the real model** (attention not frozen). Japan features = circuit features whose top-4 output words include Japan, Japanese or a Japanese city (4 features, firing at " Tokyo", " is", " the"). France features: same rule on the Paris prompt.

| Prompt | Normal | Japan features off | Japan off, France on |
| --- | --- | --- | --- |
| …currency… capital is Tokyo is the | yen 94% | yuan 18%, US 14%, dollar 11% | **euro 35%**, French 31% |
| …language… capital is Tokyo is | Japanese 77% | the 25%, a 11%, English 9% | the 21%, **French 20%** |
| …country whose capital is Tokyo is called | Japan 66% | the 67%, Japan 5% | the 63%, **France 9%** |

Control: switching off the same number of random active features in the same layers leaves yen at 92-96% (5 tries).

**Takeaway.** The model does go through Japan: four features out of ~160,000 per layer carry it, switching them off removes the answer, and swapping in France changes yen to euro. The same features carry "Japan" for other questions about Tokyo.

**How good are the transcoders?** `uv run python 06_transcoder_quality.py` measures every layer on 64 Wikipedia paragraphs: about 10–12 active features per word (25 at layer 0, 5 at layer 27); 12% (layer 0) to 52% (layer 13) of the MLP output's variance unexplained; swapping one layer keeps the top next word 78–92% of the time, swapping all 28 (no error terms) only 28%. Written up, with how transcoders are trained, in book Chapter 9 ("How a transcoder is trained", "Hands-on: Tokyo → Japan → yen").

**Caveats.**
- These are the sparse ("low L0") transcoders: they rebuild the middle layers loosely (layer 10 leaves ~56% of the MLP output's variance), and the model's first token (an attention sink with huge activations) is left entirely as error.
- Attribution runs through frozen attention, so it shows the paths on this prompt, not how attention would move if features changed. The interventions use the real model, so they do not have this limit.
- Switching off the 6 currency features (same kind of rule) only moves "yen" from 94% to 85%: that half of the circuit has backups. Both groups off: 0.2%.
- With the Japan features off, "yen" falls to 0.9%.
- The Michael Jordan → basketball trace (also in the script) is dominated by generic "sports" features at " of"; less clear as a story.
