"""Play an E-CommerceBench episode from a terminal, without loading a model."""

import argparse
import os

from agent_system.environments.prompts.ecommercebench import TOOLS

from . import _compact, make_manager


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="Local QwenLM/E-CommerceBench checkout")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-days", type=int)
    parser.add_argument("--max-steps", type=int, default=int(os.getenv("MAX_STEPS", "4096")))
    args = parser.parse_args(argv)
    env = make_manager(root=args.root, seed=args.seed, max_days=args.max_days, max_steps=args.max_steps)
    try:
        obs, infos = env.reset()
        print(f"Supplier mode: {env.supplier_mode}. Commands: :tools, :full, :reset, :quit")
        print(obs["text"][0])
        while True:
            try:
                command = input(f"{infos[0]['date']}> ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if not command:
                continue
            if command == ":quit":
                return
            if command == ":tools":
                print(TOOLS)
                continue
            if command == ":full":
                print(obs["anchor"][0])
                continue
            if command == ":reset":
                obs, infos = env.reset()
                print(obs["anchor"][0])
                continue
            obs, rewards, dones, infos = env.step([command])
            info = infos[0]
            if not info["is_action_valid"]:
                print("Invalid action:")
            print(_compact(obs["anchor"][0], 6600))
            if dones[0]:
                print(f"{info['date']} {info['reason']}: asset_multiplier={info['asset_multiplier']:.8f}, "
                      f"reward={float(rewards[0]):.8f}")
                return
    finally:
        env.close()


if __name__ == "__main__":
    main()
