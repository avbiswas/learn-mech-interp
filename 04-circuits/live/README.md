# Live demo: attention heads in GPT-2

GPT-2 small runs on every keystroke and the page draws what its heads do.

```sh
cd 04-circuits
uv run python live/server.py        # then open http://localhost:7311
```

One view. The prompt's words sit in a row, and the arcs show where each **type of head** looks from the selected word (hover a word to move it, click to pin it):

| Type | Heads (found by the scripts in this folder) | Arcs |
| --- | --- | --- |
| previous-word | 4.11, 1.0, 2.2, 3.3, 3.7 | small hops below the words |
| copy-finder | 0.5, 3.0, 0.1 | below the words |
| induction | 5.5, 6.9, 7.10, 5.1, 7.2 | tallest, above |
| copier | 8.1, 9.9, 9.6, 10.0 | middle, above |
| suppressor | 10.7, 11.10, 8.10 | lowest, above |

Each arc is the type's average attention from the selected word. The dashed box at the end of the row is the model's guess after the selected word (green when it copies the word that followed an earlier copy).

The list on the right is the legend: click a type to hide or show it, double-click to show only that type.

Keyboard shortcuts: `1`–`5` show only one type, `a` draws every word's arcs, `r` rewires the previous-word heads to pass on the word two back ("elephant" becomes "seven"), `esc` resets. URL parameters: `?text=...&rewire=1&all=1`.

Words are matched as words, not token ids, so "Harry" and " Harry" count as the same word.
