# Attribution graph: `graph.html`

The Tokyo → Japan → yen graph for Qwen3-0.6B. Open `graph.html` directly in a browser, no server or GPU needed.

- Grey dots are all 291 features the trace kept, placed by word (across) and layer (up). Squares are error terms.
- Coloured dots and edges are the two named groups, Japan and currency. Edge width is relative to the strongest edge into the same node.
- Hover over a dot to see what that feature writes and where it fires hardest.
- Click the switches on the right: switch Japan off, switch currency off, or swap France in. The answer box shows what the real model predicted under that setting, as measured by `05_trace_circuit.py`. Settings that were never measured show "not measured".
- Hidden keys: `j`, `c`, `f` toggle the switches, `esc` resets. URL params: `?off=japan,currency`, `?in=france`, and `?still` (no draw-in animation, for screenshots).

To rebuild the data after rerunning `05_trace_circuit.py`, run `uv run python live/build_graph.py` from `05-transcoders/`. Everything shown is precomputed; a live version that reruns the model on each click would need a server endpoint.
