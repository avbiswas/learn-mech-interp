"""Setting features, found from several prompts instead of one pair.
For each theme: features that fire on most of 6 themed sentences and on none of 6 plain sentences (layers 8+).
Steer everyday prompts with the top 6 (x their mean peak), sample with repetition_penalty 1.3, and count theme words.
Control: random features at the same layers, same norm.

    uv run python 15_settings.py
"""
import json, torch
from tracing import load, record, encode, decoder_row, says, N_LAYERS, N_FEATURES
from common import r3

model, tok = load()
PLAIN = ["My daughter grew up and learned to ride a bike.", "The office manager ordered the team to finish the report.",
         "The students looked out the window of the school bus.", "The waiter bowed and handed the guest a menu.",
         "The cat in the quiet house slowly opened the cupboard.", "We went to the shop to buy some bread and milk."]
THEMES = {
    "video game": (["My character leveled up and learned a new skill.", "I need more gold to buy a better sword in the shop.",
                    "The final boss has three phases and a lot of HP.", "I saved the game before entering the dungeon.",
                    "This item gives plus ten to your defense stat.", "My squad respawned at the checkpoint after we died."],
                   ["quest", "boss", "level", "hp", "item", "player", "game", "skill", "abilit", "mana", "xp", "loot", "npc",
                    "inventory", "enem", "dungeon", "weapon", "armor", "craft", "stat", "spell", "respawn", "checkpoint"]),
    "pirate": (["The pirates raised the black flag and boarded the merchant ship.", "Arr, the captain buried the treasure on the island.",
                "The crew of buccaneers sailed across the sea looking for gold.", "He walked the plank while the parrot squawked.",
                "The pirate ship fired its cannons at the navy galleon.", "One-eyed Jack hid the treasure map in his boot."],
               ["pirate", "ship", "sail", "treasure", "captain", "crew", "sea", "cannon", "island", "parrot", "plank", "ahoy", "arr",
                "gold", "deck", "map", "buccaneer", "ocean"]),
    "space": (["The astronauts floated inside the space station orbiting Earth.", "The rocket launched toward Mars at dawn.",
               "Mission control lost contact with the spacecraft near Jupiter.", "Through the telescope we saw distant galaxies and nebulae.",
               "The alien ship landed on the moon's dark side.", "The crew put on their spacesuits for the spacewalk."],
              ["space", "planet", "orbit", "rocket", "astronaut", "galax", "star", "moon", "mars", "earth", "alien", "nasa",
               "universe", "spacecraft", "launch", "cosmic", "gravity"]),
    "medieval": (["The knight swore loyalty to the king in the castle hall.", "Peasants paid taxes to the lord of the manor.",
                  "The blacksmith forged a sword for the young squire.", "The queen's archers stood on the castle walls.",
                  "Knights in armor rode into the tournament.", "The monks copied manuscripts in the abbey by candlelight."],
                 ["knight", "king", "castle", "lord", "queen", "sword", "armor", "kingdom", "squire", "medieval", "peasant",
                  "throne", "realm", "noble", "monk", "village"]),
    "horror": (["The ghost in the haunted house whispered my name.", "Something with long claws was scratching under the bed.",
                "Blood dripped from the walls of the abandoned asylum.", "The zombie dragged itself out of the grave.",
                "A scream echoed through the dark, empty hallway.", "The demon's eyes glowed red in the cellar."],
               ["ghost", "haunt", "dark", "scream", "blood", "dead", "demon", "fear", "terr", "horror", "zombie", "creep",
                "shadow", "evil", "grave", "monster", "spirit"]),
}
PROMPTS = ["When I woke up this morning, the first thing I did was check my", "Yesterday I lost all my",
           "My favourite part of the weekend is", "Before the big meeting, I need to", "The new neighbours moved in and"]


def acts(text):
    run, m = record(model, tok, text), {}
    for l in range(8, N_LAYERS):
        f = encode(run, l)
        for p, i, a in zip(f.pos.tolist(), f.idx.tolist(), f.act.tolist()):
            if p > 0: m[(l, i)] = max(m.get((l, i), 0), a)
    return m


@torch.no_grad()
def write(text, vec, seed):
    hs = []
    for l, v in vec.items():
        def hook(m, a, o, v=v):
            o = o.clone()
            if o.shape[1] == 1: o[:, :] += v
            else: o[:, 1:] += v
            return o
        hs.append(model.model.layers[l].mlp.register_forward_hook(hook))
    try:
        torch.manual_seed(seed)
        x = tok(text, return_tensors="pt").input_ids
        g = model.generate(x, max_new_tokens=35, do_sample=True, temperature=0.7, top_p=0.9,
                           repetition_penalty=1.3, pad_token_id=tok.eos_token_id)
    finally:
        for h in hs: h.remove()
    return tok.decode(g[0, x.shape[1]:], skip_special_tokens=True)


plain = set().union(*[acts(t).keys() for t in PLAIN])
out = {}
for name, (texts, words) in THEMES.items():
    A = [acts(t) for t in texts]
    cnt = {}
    for m in A:
        for k, v in m.items():
            if k not in plain: cnt.setdefault(k, []).append(v)
    ranked = sorted(cnt, key=lambda k: (-len(cnt[k]), -sum(cnt[k]) / len(cnt[k])))
    feats = [k for k in ranked if len(cnt[k]) >= 3][:6]
    print(f"\n===== {name}: {len(feats)} features")
    for k in feats: print(f"   L{k[0]} #{k[1]} on {len(cnt[k])}/6, mean peak {sum(cnt[k])/len(cnt[k]):.1f}, says {says(model, tok, k[0], k[1], 6)}")
    vec = {}
    for (l, i) in feats: vec[l] = vec.get(l, 0) + sum(cnt[(l, i)]) / len(cnt[(l, i)]) * decoder_row(l, i)
    g = torch.Generator().manual_seed(0)
    rnd = {}
    for l, v in vec.items():
        n = sum(1 for ll, _ in feats if ll == l)
        r = sum(decoder_row(l, int(i)) for i in torch.randint(N_FEATURES, (n,), generator=g))
        rnd[l] = r * v.norm() / r.norm()
    res = {}
    for kind, base in [("none", {}), ("theme", vec), ("random", rnd)]:
        for s in ([1] if kind == "none" else [1.0, 1.5]):
            v = {l: x * s for l, x in base.items()}
            ss = [(p, seed, write(p, v, seed)) for p in PROMPTS for seed in range(4)]
            hits = [sum(w in t.lower() for w in words) for _, _, t in ss]
            key = kind if kind == "none" else f"{kind} x{s}"
            res[key] = dict(words_per_sample=r3(sum(hits) / len(ss)), any=r3(sum(h > 0 for h in hits) / len(ss)), samples=ss)
            print(f"  {key:12s}: theme words / sample {res[key]['words_per_sample']}, samples with any {res[key]['any']}")
            if kind == "theme":
                for (p, seed, t), h in list(zip(ss, hits))[::4]: print(f"      [{h}] {p}{t!r}")
    out[name] = dict(features=[dict(layer=l, feature=i, n=len(cnt[(l, i)]), says=says(model, tok, l, i, 6)) for l, i in feats], results=res)
json.dump(out, open("out/15_settings.json", "w"), indent=1, default=str)
print("\nsaved out/15_settings.json")
