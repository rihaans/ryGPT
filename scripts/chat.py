"""Interactive multi-turn chat with a trained adapter.

Maintains a running conversation history so each reply sees the previous
exchanges as context — mirrors how the model was trained.

Run:
    python scripts/chat.py --adapter-dir models/lora_adapter_smoke
    python scripts/chat.py --adapter-dir models/lora_adapter_smoke --relationship friend

Commands during the chat:
    /reset      clear conversation history (keep model loaded)
    /history    show current conversation
    /rel <x>    switch relationship (best_friend / friend / group)
    /speaker <x> switch the other speaker label
    /quit       exit
"""
import _bootstrap  # noqa: F401

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--adapter-dir", type=Path, default=Path("models/lora_adapter_smoke"))
    p.add_argument("--base-model", type=str, default=None,
                   help="Override; defaults to value from training_config.json")
    p.add_argument("--relationship", choices=["best_friend", "friend", "group"], default="best_friend")
    p.add_argument("--other-speaker", default="<person_3>",
                   help="Token for the other person you're chatting as (e.g. <person_3>)")
    p.add_argument("--max-new-tokens", type=int, default=60,
                   help="Cap per reply. Replies are multi-message bursts, so this is "
                        "a ceiling for the whole burst; generation normally ends at "
                        "<|im_end|> or when the model starts another speaker's turn.")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.1,
                   help="Penalty for repeating tokens (1.0 = none). Keep it mild: "
                        "repeated fillers are part of Manglish style.")
    p.add_argument("--max-history-turns", type=int, default=8,
                   help="Keep at most N recent turns (speaker changes) in context, "
                        "matching the training context window.")
    p.add_argument("--load-4bit", action="store_true",
                   help="Load the base model in 4-bit (nf4). Needed for 7B on an 8 GB "
                        "GPU such as the laptop 4070 (fp16 7B needs ~15 GB).")
    args = p.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as e:
        raise SystemExit(f"Missing dep ({e.name}). Install the training stack first.")

    # Resolve base model from training_config.json if not provided
    if args.base_model is None:
        cfg_path = args.adapter_dir / "training_config.json"
        if not cfg_path.exists():
            raise SystemExit(
                f"--base-model not given and {cfg_path} not found."
            )
        args.base_model = json.loads(cfg_path.read_text(encoding="utf-8"))["base_model"]

    from src.eval import manglish_bad_word_ids, structural_stopping_criteria

    print(f"Loading tokenizer + base model ({args.base_model}) …")
    tok = AutoTokenizer.from_pretrained(args.adapter_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print("Building banned-script token list (one-time, scans the vocab) …")
    bad_word_ids = manglish_bad_word_ids(tok)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
        load_dtype = torch.bfloat16 if use_bf16 else torch.float16
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        # fp16/bf16 on CPU is unsupported for many ops and often slower than
        # fp32 anyway (CPUs lack fast half-precision kernels) — use fp32.
        load_dtype = torch.float32
        print("No GPU detected — running on CPU in fp32 (will be slow, "
              "but a 1.5B model is usable — expect maybe 10-30s per reply).")
    # No device_map here: that's for models too large for one GPU. This 1.5B
    # model fits comfortably on any modern GPU — device_map="auto" was
    # sometimes offloading layers to CPU/disk as meta tensors, which silently
    # makes the LoRA adapter load into placeholder tensors and never actually
    # apply (a no-op copy), so the "tuned" model was actually just the base
    # model. Loading directly onto one device avoids that entirely.
    if args.load_4bit:
        if device.type != "cuda":
            raise SystemExit("--load-4bit needs a CUDA GPU.")
        # A quantized model can't be .to()-moved; place it on the GPU at load.
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model, torch_dtype=load_dtype, device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=load_dtype, bnb_4bit_use_double_quant=True,
            ),
        )
        print(f"Attaching adapter from {args.adapter_dir} …")
        model = PeftModel.from_pretrained(base, args.adapter_dir)
    else:
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model, torch_dtype=load_dtype,
        ).to(device)
        print(f"Attaching adapter from {args.adapter_dir} …")
        model = PeftModel.from_pretrained(base, args.adapter_dir).to(device)
    model.eval()

    print()
    print("=" * 60)
    print(f"  ryGPT chat — relationship: {args.relationship}, "
          f"other: {args.other_speaker}")
    print(f"  Type /quit to exit, /reset to clear history, /history to view,")
    print(f"  /rel <best_friend|friend|group>, /speaker <token>")
    print("=" * 60)

    from src.dataset import group_turns
    from src.prompting import (
        build_prompt_text,
        clean_generation,
        split_bubbles,
        stop_token_ids,
    )

    stop_ids = stop_token_ids(tok)
    history: list[dict] = []  # [{"speaker": token, "text": message}], one per bubble

    def recent_context() -> list[dict]:
        """Last N turns, flattened back to messages — same shape as training context."""
        turns = group_turns(history)[-args.max_history_turns:]
        return [m for t in turns for m in t]

    def respond(user_text: str) -> list[str]:
        history.append({"speaker": args.other_speaker, "text": user_text})
        example = {
            "relationship_token": f"<{args.relationship}>",
            "context": recent_context(),
        }
        prompt = build_prompt_text(tok, example)
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                eos_token_id=stop_ids,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None
                else tok.eos_token_id,
                stopping_criteria=structural_stopping_criteria(tok, prompt_len),
                bad_words_ids=bad_word_ids,
            )
        new_tokens = out[0, prompt_len:]
        # The model replies in bursts (one line per WhatsApp message).
        bubbles = split_bubbles(clean_generation(
            tok.decode(new_tokens, skip_special_tokens=True)
        ))
        history.extend({"speaker": "<self>", "text": b} for b in bubbles)
        return bubbles

    while True:
        try:
            user_in = input(f"\n[{args.other_speaker}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_in:
            continue
        if user_in == "/quit":
            break
        if user_in == "/reset":
            history.clear()
            print("(history cleared)")
            continue
        if user_in == "/history":
            for m in history:
                print(f"  {m['speaker']}: {m['text']}")
            continue
        if user_in.startswith("/rel "):
            new = user_in.split()[1].strip().lower()
            if new in ("best_friend", "friend", "group"):
                args.relationship = new
                print(f"(relationship -> {new})")
            else:
                print("(must be best_friend / friend / group)")
            continue
        if user_in.startswith("/speaker "):
            args.other_speaker = user_in.split(maxsplit=1)[1].strip()
            print(f"(other speaker -> {args.other_speaker})")
            continue

        for bubble in respond(user_in) or ["(no reply)"]:
            print(f"[<self>] {bubble}")


if __name__ == "__main__":
    main()
