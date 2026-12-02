import sys
sys.path.insert(0, ".")
# The engine's real data compiles canonical species ids. Best source: our
# species vocab (built from Showdown data) — find canonical names for the
# species in our team pool.
import json
sp = json.load(open("data/vocabs/species.json"))["tokens"]
candidates = {
    "baxcalibur": ["baxcalibur"], "chiyu": ["chiyu"], "garchomp": ["garchomp"],
    "sylveon": ["sylveon"], "skarmory": ["skarmory"],
    "glowking": ["slowkinggalar", "glowking", "slowking-galar"],
    "clod": ["clodsire", "clod"],
    "tinglu": ["tinglu"], "garg": ["garganacl", "garg"],
    "corviknight": ["corviknight"], "dondozo": ["dondozo"], "dragonite": ["dragonite"],
}
for nick, cands in candidates.items():
    found = [c for c in cands if c in sp]
    print(f"{nick}: {'/'.join(found) if found else 'NOT IN VOCAB'}")
