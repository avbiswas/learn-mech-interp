# Circuits: experiments and results

Every number below comes from `out/*.json`, produced by the scripts in this folder (GPT-2 small, plus Qwen3-0.6B in 2b; CPU, fixed seeds, greedy decoding). Run any script with `uv run python <script>.py` from this folder; each runs on its own in under a minute, except `02b`, which reads `02`'s output. Head names are `layer.head`, counted from 0.

Each experiment is written as: the question, what we run, what comes out, the takeaway, and caveats.

**Why GPT-2 small.** It has 12 layers × 12 heads, and its position information is a learned vector added at the start. In models with rotary position embeddings (Qwen, Llama), position is mixed into every query and key, which makes reading the QK circuit from the weights much messier.

**Common recipe.** We read a head's job from its weights alone, then run the model to see whether the prediction holds. Words enter the tables as their "effective embedding": the word plus the average position vector, passed through the first MLP. Later layers see the first MLP's output on top of the raw embedding, so they treat it as part of the word (McDougall et al. 2023). We use 2,000 ordinary tokens (ids 1000–2999).

## Section 1: QK and OV circuits

A head does two separate things:
- **QK: where to look.** A score for every pair (this word, that word): `(x_q W_Q) · (x_k W_K)`.
- **OV: what to copy once it looks.** `word → W_V → W_O → W_U`, a change to the score of every word in the vocabulary.

Both are tables we can build without running the model.

### 1a. QK: reading where a head looks

`01_qk_circuit.py` · `out/01_qk_circuit.{json,png}`

**Question:** can we tell where a head will look before we run the model?

**Run:** build each head's word × word QK table from the weights. For each head, ask: for what share of the 2,000 words is the best-scoring key the word itself? Then run GPT-2 on 50 random tokens repeated twice, and measure how much each second-half token attends to the same token (either itself or its earlier copy).

**Result:**
- **Head 0.5:** its table (10 everyday words) is a bright diagonal. "cat" wants "cat", "pizza" wants "pizza", and "Paris" is mildly drawn to "London". From the weights alone, 99.7% of words pick themselves.
- **Running:** head 0.5 puts 99% of its attention on the same token: 65% on the earlier copy and 35% on itself. In "My cat likes fish. Every morning the cat", the last " cat" looks at the two " cat"s (0.62 and 0.38).
- **Across all 144 heads,** the weights score and the running score correlate at **r = 0.85**.

| Head | Weights: picks itself | Running: earlier copy | Running: itself |
| --- | --- | --- | --- |
| 0.5 | 1.00 | 0.65 | 0.35 |
| 3.0 | 0.82 | 0.64 | 0.19 |
| 0.1 | 0.99 | 0.25 | 0.74 |
| 1.11 | 0.95 | 0.07 | 0.87 |
| 0.10 | 0.99 | 0.06 | 0.22 |

**Takeaway:** the weights tell you what a head is looking for: "a copy of me". Heads 0.5 and 3.0 are the duplicate-token heads known from the IOI paper.

**Caveats:**
- The token table has no positions in it. So it can say "same word" but not which copy wins: 0.1 and 1.11 mostly look at their own position. Position is the other half of the QK story.
- Head 0.10 has the right table but only puts 0.28 of its attention on the same token when running, so something positional dominates there.
- Heads 0.3 and 0.4 attend to themselves when running (0.97 and 0.84) for positional reasons the token table can't see.

### 1b. OV: reading what a head writes

`02_ov_circuit.py` · `out/02_ov_circuit.{json,png}`

**Question:** once a head looks at a word, what does it write? Can we tell from the weights?

**Run:**
- **From the weights:** build each head's word → vocabulary table, using the effective embedding and the head's layer norm, minus what the head writes whatever it reads. For each of the 2,000 words, find where the word itself lands among the 50,257 outputs. Top 10 = copied; bottom 10 = suppressed. OV score = share copied − share suppressed.
- **Running:** on random tokens repeated twice, when a head looks at a token, does its output push that token up or down? We report the z-score of that token's logit, after removing the head's average output.

**Result:**

What two heads write when they look at a word (from the weights):

| Looks at | Head 6.9 pushes up | Head 10.7 pushes down |
| --- | --- | --- |
| " Paris" | Paris, Paris, Rome, Chandra, Kimber | Paris, Paris, Princeton |
| " banana" | banana, Banana, bananas, gorilla | banana, Banana, bananas |
| " seven" | 7, 737, seven, VII, Seven | seven, 7, 7 |
| " guitar" | guitar, Guitar, pistol | guitar, guitars, Guitar |

- **Copiers:** 7.2 (0.93), 6.9 (0.86), 8.1 (0.83), 7.10 (0.80). **Suppressors:** 10.7 (−0.77), 8.10 (−0.68), 11.10 (−0.65). 10.7 and 11.10 are the negative name movers / copy-suppression heads from the IOI work.
- **Weights vs running,** over the 83 heads that look at real tokens (not resting on the first-token sink): **r = 0.81**. The classic eigenvalue shortcut (Σλ/Σ|λ| of W_E W_V W_O W_U) only gets r = 0.40, and it calls 10.7 a copier (+0.57) and 11.10 a strong copier (+0.94). Running, they push the word they look at *down* (z = −5.5 and −4.3).
- **Why the shortcut fails** (`02b_ov_eigenvalues.py` · `out/02b_ov_eigenvalues.json`): the matrix, not the eigenvalues. Computed on our corrected matrix, the same eigenvalue score gets **r = 0.84**. Adding the corrections one at a time, the first MLP is the one that matters (r 0.36 → 0.71; 10.7 and 11.10 flip to −1.00 and −0.97). On the raw matrix, 6.9, 7.10 and 10.7 each have one giant eigenvalue (35–61% of Σ|λ|) whose eigenvector is mostly "every word equally", a push that changes no prediction; without it 10.7 scores −0.10. 11.10's raw matrix genuinely copies (own word in its row's top 10 for 76% of words).
- **Live:** "The password is tulip. Remember, the password is". Head 7.10 looks at " tul" and pushes up " tul", " Tul". Head 10.7 looks at " tul" and pushes " tul", " Tul" down.

**Takeaway:** the OV table tells you what a head moves: copy the word (6.9), or argue against it (10.7). The shortcut that skips layer norm and the first MLP gets the sign wrong for exactly the most interesting heads.

**Caveats:**
- Heads in layers 0–4 score about 0. They write for later layers, not for the vocabulary, so this readout can't see their job. Section 2 reads one of them (4.11) a different way.
- Several heads that score near 0 from the weights still push their token when running (z ≈ 4–5). The table is built from effective embeddings, but by mid-model the residual stream holds more than the word.

## Section 2: the induction circuit

`03_induction_circuit.py` · `out/03_induction_circuit.{json,png}`

**Question:** "Harry Potter went to school. The next day, Harry" → Potter. The model has never seen this sentence. How does it know to repeat "Potter"? And it takes two heads; can we find the wire between them?

**The circuit (Elhage et al. 2021; Olsson et al. 2022):**
1. **Previous-token head:** at " Potter" it writes "the word before me was Harry".
2. **Induction head:** at the second " Harry", its query says "I am Harry". The key it matches is the one step 1 wrote: "the word before me was Harry". This is **K-composition**: one head's key reads another head's output. Its OV then copies that token (section 1b: 6.9 and 7.10 are copiers).

**Run:**
- **(a) Running:** on 16 × (50 random tokens, then the same 50 again), each head's attention to the previous token and to the token after the earlier copy.
- **(b) Weights only:** for each induction head and each earlier head, chain the earlier head's OV into the induction head's QK. For 2,000 words: when the query is X, is the best-matching key "the word before me was X"?
- **(c) Interventions** on the heads found in (b):
  - *Resample:* replace their output with the one they produced on a different random sequence. Control: 5 random heads from the same layers.
  - *Rewire:* make them copy the token two back instead of one back.

**Result:**
- **(a)** The previous-token head is **4.11** (0.99 of its attention on the previous token; the next best is 3.7 at 0.53). The induction heads are **5.5, 6.9, 7.10, 5.1, 7.2** (0.84–0.94 on the token after the earlier copy).
- **(b)** From the weights, 4.11 is the top match for every induction head: 96.5–99.7% of words. 1.0, 2.2, 3.3 and 3.7 also pass (average above 0.5) and form a backup set of weaker previous-token heads (0.21–0.53 when running).
- **(c)**

| | Induction attention | Predicts next token | Predicts token after next |
| --- | --- | --- | --- |
| Normal | 0.91 | 0.99 | 0.00 |
| Resample 4.11 only | 0.62 | 0.94 | 0.01 |
| Resample 5 random early heads (avg of 5) | 0.89 | 0.99 | 0.00 |
| Resample the 5 step-1 heads | 0.22 | **0.30** | 0.03 |
| Rewire the 5 step-1 heads to look 2 back | 0.03 | 0.02 | **0.95** |

When rewired, the induction heads' attention moves one position later (0.84 on the shifted position), and the model now predicts the token *after* next 95% of the time.

- **Live (rewired):**
  - Prompt: "The old lighthouse keeper climbed the stairs every night to light the lamp for passing ships. The old"
  - Normal: "lighthouse keeper climbed the stairs every night to light the lamp for"
  - Rewired: "keeper was a man of the age of the old, and". It skips "lighthouse", then loses the thread.

**Takeaway:**
- The weights alone name the wire between the two heads: the induction heads' keys are built to read 4.11's output.
- Breaking that wire breaks copying, while breaking random heads in the same layers doesn't.
- Rewiring it changes *what* the model copies in exactly the way the circuit predicts.
- 4.11 has backups. Resampling it alone barely hurts (0.99 → 0.94), the same lesson as the Hydra effect in `02-inside-the-transformer/`.

**Caveats:**
- Zero-ablating early heads is too blunt to use here: zeroing *any* 6 early heads breaks the model about as much as zeroing the right ones. That's why we resample.
- Random tokens are the cleanest test of induction. Real text mixes induction with everything else.
- The live rewired generation shows only the first token cleanly; after that, the context no longer repeats and the model wanders.
- When an induction head attends, part of its attention still rests on the first token (in the Harry example, 5.5: Potter 0.48, first token 0.41).

**Related:** `02-inside-the-transformer/04_induction_phase_change.py` shows that a 2-layer toy model learns induction suddenly (around step 600), and that a 1-layer model never does. The circuit above explains why: it needs one head to feed another.

### 2b. Not a GPT-2 quirk: Qwen3-0.6B

```sh
uv run python 04-circuits/04_qwen_induction.py
```

The same random-words-twice test on Qwen3-0.6B (2025, 28 layers x 16 heads). Next-word accuracy: 0% on the first copy, 95% on the second. 9 of its 448 heads are clear induction heads (16.14: 0.97, 3.10: 0.90, 21.8: 0.89), with previous-token heads earlier on (15.3, 2.12, 1.3, 0.2).

## Results page

`report/index.html`: every result above on one page, with interactive charts. Rebuild its data after new runs with `uv run python 04-circuits/report/build.py`.

## Live demo

`live/`: type a prompt and watch the heads from sections 1–2 work (QK arcs, OV cards, the induction circuit step by step, switching heads off and rewiring). See `live/README.md`.
