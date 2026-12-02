import poke_engine

def mk_mon(id_, types, hp, atk, dfn, spa, spd, spe, moves, tera):
    return poke_engine.Pokemon(id=id_, types=types, base_types=types, hp=hp, maxhp=hp,
        ability="static", base_ability="static", item="", attack=atk, defense=dfn,
        special_attack=spa, special_defense=spd, speed=spe,
        moves=[poke_engine.Move(id=m) for m in moves], weight_kg=20.0,
        tera_type=tera, level=50, evs=(0,0,0,0,0,0), nature="serious")

p1 = mk_mon("pikachu", ("electric","typeless"), 100, 55, 40, 90, 50, 90, ["thunderbolt"], "electric")
p2a = mk_mon("gyarados", ("water","flying"), 0, 125, 79, 60, 100, 81, ["waterfall"], "water")
p2b = mk_mon("dragonite", ("dragon","flying"), 190, 134, 95, 100, 100, 80, ["outrage"], "dragon")
b2 = poke_engine.Side(pokemon=[p2a, p2b] + [poke_engine.Pokemon.create_fainted() for _ in range(4)])
b1 = poke_engine.Side(pokemon=[p1] + [poke_engine.Pokemon.create_fainted() for _ in range(5)])
st = poke_engine.State(side_one=b1, side_two=b2, weather=poke_engine.Weather.NONE, terrain=poke_engine.Terrain.NONE)

for enc in ["dragonite", "switch dragonite", "P1", "switch:1"]:
    try:
        gens = list(poke_engine.generate_instructions(st, "thunderbolt", enc))
        ok = gens[0] if gens else None
        print(f"enc={enc!r}: {len(gens)} branches")
        if gens:
            print("   instrs:", [str(i)[:70] for i in gens[0].instruction_list[:8]])
            st2 = poke_engine.State.apply_instructions(st, gens[0])
            print("   after: s2 active_index", repr(st2.side_two.active_index),
                  "active is", st2.side_two.pokemon[int(st2.side_two.active_index)].id,
                  "hp", st2.side_two.pokemon[int(st2.side_two.active_index)].hp)
    except Exception as e:
        print(f"enc={enc!r}: EXC {type(e).__name__}: {e}")
