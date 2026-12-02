import sys
sys.path.insert(0, ".")
import poke_engine
from engine.wrapper import build_pokemon, build_state, result_branches

def mk(id_, types, hp, atk, dfn, spa, spd, spe, moves, tera):
    return build_pokemon(id_, types, hp, hp, ability="static", item="", attack=atk,
                         defense=dfn, special_attack=spa, special_defense=spd,
                         speed=spe, moves=moves, weight_kg=50.0, tera=tera)

s1 = [mk("ironvaliant", ("fairy", "fighting"), 155, 130, 90, 120, 60, 116,
         ["closecombat", "moonblast", "knockoff", "swordsdance"], "fairy")]

# target mon must be on the BENCH (a second living mon)
targets = {
    "slowkinggalar": mk("slowkinggalar", ("poison", "psychic"), 181, 65, 80, 130, 110, 30,
                        ["sludgebomb", "futuresight", "flipturn", "recover"], "poison"),
    "clodsire": mk("clodsire", ("poison", "ground"), 241, 65, 100, 55, 110, 30,
                   ["earthquake", "toxic", "recover", "stealthrock"], "poison"),
    "garganacl": mk("garganacl", ("rock", "typeless"), 211, 90, 160, 60, 110, 35,
                    ["bodypress", "saltcure", "recover", "stealthrock"], "rock"),
    "baxcalibur": mk("baxcalibur", ("dragon", "ice"), 195, 145, 92, 70, 86, 87,
                     ["glaiverush", "iceshard", "earthquake", "dragondance"], "dragon"),
    "chiyu": mk("chiyu", ("dark", "fire"), 151, 84, 78, 130, 100, 100,
                ["overheat", "darkpulse", "flamethrower", "willowisp"], "dark"),
}
for name, mon in targets.items():
    s2 = [mk("pikachu", ("electric", "typeless"), 100, 55, 40, 90, 50, 90,
             ["thunderbolt", "quickattack"], "electric"),
          mon] + [poke_engine.Pokemon.create_fainted() for _ in range(4)]
    try:
        state = build_state(s1, s2)
        br = list(result_branches(state, "moonblast", name))
        print(f"switch->{name}: OK ({len(br)} branches)")
    except ValueError as e:
        print(f"switch->{name}: REJECT {e}")
