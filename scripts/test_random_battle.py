#!/usr/bin/env python3
"""Confirm poke-env connects to the local Showdown server:
   RandomPlayer vs RandomPlayer, Gen 9 Random Battle."""

import asyncio
from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.player import RandomPlayer


LOCAL_SERVER = ServerConfiguration(
    "ws://localhost:8000/showdown/websocket",
    "https://play.pokemonshowdown.com/action.php?",
)


async def main():
    p1 = RandomPlayer(
        account_configuration=AccountConfiguration("TestBot1", None),
        server_configuration=LOCAL_SERVER,
        battle_format="gen9randombattle",
    )
    p2 = RandomPlayer(
        account_configuration=AccountConfiguration("TestBot2", None),
        server_configuration=LOCAL_SERVER,
        battle_format="gen9randombattle",
    )

    print("Starting 3 random battles...")
    await p1.battle_against(p2, n_battles=3)

    print(f"\nResults ({p1.username}):")
    print(f"  Wins: {p1.n_won_battles}")
    print(f"  Losses: {p1.n_lost_battles}")
    print(f"  Total: {p1.n_finished_battles}")

    print(f"\nResults ({p2.username}):")
    print(f"  Wins: {p2.n_won_battles}")
    print(f"  Losses: {p2.n_lost_battles}")
    print(f"  Total: {p2.n_finished_battles}")

    print("\n✅ poke-env ↔ Showdown connection confirmed!")


if __name__ == "__main__":
    asyncio.run(main())
