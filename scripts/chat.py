"""Chat with the trained model in the terminal (multi-turn).

You type as the other person; the model replies as me. For a browser UI, use
scripts/08_demo.py.

Run:
    python scripts/chat.py
    python scripts/chat.py --relationship friend

Commands during the chat:
    /reset       start a new conversation
    /history     show the conversation so far
    /rel <x>     switch relationship (best_friend / friend / group)
    /speaker <x> switch the other speaker label (e.g. <person_2>)
    /quit        exit
"""
import _bootstrap  # noqa: F401

import argparse
import sys
from pathlib import Path

from src.chat_engine import (
    DEFAULT_ADAPTER_DIR,
    DEFAULT_OTHER_SPEAKER,
    RELATIONSHIPS,
    GenSettings,
    chat_reply,
    load_model,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    p.add_argument("--base-model", default=None,
                   help="Override; defaults to the adapter's training_config.json")
    p.add_argument("--relationship", choices=RELATIONSHIPS, default="best_friend")
    p.add_argument("--other-speaker", default=DEFAULT_OTHER_SPEAKER,
                   help="Token for the person you're typing as")
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--max-history-turns", type=int, default=8,
                   help="Turns of conversation the model sees (training used 8)")
    p.add_argument("--load-4bit", action="store_true", default=None,
                   help="Force 4-bit loading. By default it's chosen automatically "
                        "from GPU memory (7B on an 8 GB GPU loads in 4-bit).")
    args = p.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    model, tok = load_model(args.adapter_dir, args.base_model, args.load_4bit)
    settings = GenSettings(args.max_new_tokens, args.temperature, args.top_p,
                           args.repetition_penalty)
    relationship, speaker = args.relationship, args.other_speaker
    history: list[dict] = []

    print("\n" + "=" * 60)
    print(f"  ryGPT chat — relationship: {relationship}, you are: {speaker}")
    print("  /reset  /history  /rel <best_friend|friend|group>  /speaker <token>  /quit")
    print("=" * 60)

    while True:
        try:
            user_in = input(f"\n[{speaker}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_in:
            continue
        if user_in == "/quit":
            break
        if user_in == "/reset":
            history.clear()
            print("(new conversation)")
            continue
        if user_in == "/history":
            for m in history:
                print(f"  {m['speaker']}: {m['text']}")
            continue
        if user_in.startswith("/rel"):
            new = user_in[4:].strip().lower()
            if new in RELATIONSHIPS:
                relationship = new
                print(f"(relationship -> {new})")
            else:
                print(f"(must be one of: {' / '.join(RELATIONSHIPS)})")
            continue
        if user_in.startswith("/speaker"):
            new = user_in[8:].strip()
            if new:
                speaker = new
                print(f"(you are now {speaker})")
            continue

        bubbles = chat_reply(model, tok, history, user_in, relationship, settings,
                             other_speaker=speaker,
                             max_history_turns=args.max_history_turns)
        for bubble in bubbles or ["(no reply)"]:
            print(f"[me] {bubble}")


if __name__ == "__main__":
    main()
