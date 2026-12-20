"""Pack the results in ../out/*.json into report/data.js, which report/index.html reads.

    uv run python 04-circuits/report/build.py      # re-run after any experiment, then open report/index.html
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")


def load(name):
    p = os.path.join(OUT, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


data = {}

qk = load("01_qk_circuit")
if qk:
    data["qk"] = {k: qk[k] for k in ["self_from_weights", "self_from_running", "running_to_earlier_copy",
                                     "running_to_itself", "head_0.5_word_table", "live_sentence_head_0.5_last_token"]}

ov = load("02_ov_circuit")
if ov:
    data["ov"] = ov

data["eig"] = load("02b_ov_eigenvalues")

ind = load("03_induction_circuit")
if ind:
    data["ind"] = ind

data["qwen"] = load("04_qwen_induction")

with open(os.path.join(HERE, "data.js"), "w") as f:
    f.write("window.DATA = ")
    json.dump(data, f, ensure_ascii=False, separators=(",", ":"), default=str)
    f.write(";\n")
print("wrote report/data.js:", round(os.path.getsize(os.path.join(HERE, "data.js")) / 1e3), "KB;",
      "sections:", [k for k, v in data.items() if v])
