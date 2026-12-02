import sys
sys.path.insert(0, ".")
from engine.wrapper import build_pokemon, build_state, result_branches

def mk(id_, types, hp, atk, dfn, spa, spd, spe, moves, tera):
    return build_pokemon(id_, types, hp, hp, ability="static", item="", attack=atk,
                         defense=dfn, special_attack=spa, special_defense=spd,
                         speed=spe, moves=moves, weight_kg=50.0, tera=tera)

teams = {
    "slowkinggalar": mk("slowkinggalar", ("poison", "psychic"), 181, 65, 80, 130, 110, 30,
                        ["sludgebomb", "futuresight", "flipturn", "recover"], "poison"),
    "clodsire": mk("clodsire", ("poison", "ground"), 241, 65, 100, 55, 110, 30,
                   ["earthquake", "toxic", "recover", "stealthrock"], "poison"),
    "garganacl": mk("garganacl", ("rock", "typeless"), 211, 90, 160, 60, 110, 35,
                    ["bodypress", "saltcure", "recover", "stealthrock"], "rock"),
    "baxcalibur": mk("baxcalibur", ("dragon", "ice"), 195, 145, 92, 70, 86, 87,
                     ["glaiverush", "iceshard", "earthquake", "dragondance"], "dragon"),
}
s1 = [mk("ironvaliant", ("fairy", "fighting"), 155, 130, 90, 120, 60, 116,
         ["closecombat", "moonblast", "knockoff", "swordsdance"], "fairy")]
for name, mon in teams.items():
    s2 = [mon] + [__import__("poke_engine").Pokemon.create_fainted() for _ in range(5)]
    try:
        state = build_state(s1, s2)
        br = list(result_branches(state, "moonblast", name))
        print(f"switch->{name}: OK ({len(br)} branches)")
    except ValueError as e:
        print(f"switch->{name}: REJECT {e}")
