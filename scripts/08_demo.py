"""Chat UI — talk to the model in your browser.

You type as the other person; the model replies as me, one bubble per message,
and remembers the conversation (last 8 turns, like training).

Refuses to start if the memorization audit (eval/memorization.md) failed or is
missing; --skip-gate overrides. Serves on 127.0.0.1 only and never creates a
public share link.

Run:
    python scripts/08_demo.py
"""
import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from src.chat_engine import (
    DEFAULT_ADAPTER_DIR,
    GenSettings,
    chat_reply,
    load_model,
)
from src.dataset import SELF_TOKEN

# Display labels → the relationship tags the model was trained on.
RELATIONSHIP_CHOICES = [("Girlfriend", "best_friend"), ("Friend", "friend"),
                        ("Group", "group")]
EXAMPLES = ["Bro match kando?", "Evide aanu?", "Nale free aano?", "Food kazhicho?"]

CSS = """
.gradio-container { max-width: 720px !important; margin: auto; }
footer { display: none !important; }
"""


def check_memorization_gate(memorization_md: Path) -> tuple[bool, str]:
    if not memorization_md.exists():
        return False, (f"{memorization_md} not found. Run scripts/07_evaluate.py first; "
                       "the chat UI only starts after the memorization audit passes.")
    if "FAILED — do not deploy demo" in memorization_md.read_text(encoding="utf-8"):
        return False, ("Memorization audit FAILED (see eval/memorization.md), so the "
                       "chat UI is blocked. --skip-gate overrides (not recommended).")
    return True, "Memorization gate passed."


def to_chat_messages(history: list[dict]) -> list[dict]:
    """Conversation → Gradio chatbot messages: me on the left, the other person on the right."""
    return [{"role": "assistant" if m["speaker"] == SELF_TOKEN else "user",
             "content": m["text"]} for m in history]


def build_ui(model, tokenizer, max_new_tokens: int):
    import gradio as gr

    def show_user_message(text, history):
        """Step 1: show the typed message straight away and clear the box."""
        text = text.strip()
        shown = to_chat_messages(history)
        if text:
            shown.append({"role": "user", "content": text})
        return "", text, shown

    def reply(pending, history, relationship, temperature, length):
        """Step 2: generate my reply to the pending message."""
        if pending:
            settings = GenSettings(max_new_tokens=int(length), temperature=float(temperature))
            if not chat_reply(model, tokenizer, history, pending, relationship, settings):
                history.append({"speaker": SELF_TOKEN, "text": "…"})
        return history, to_chat_messages(history)

    def new_chat():
        return [], [], ""

    with gr.Blocks(title="ryGPT") as demo:
        gr.Markdown("## ryGPT\nText like you would on WhatsApp. "
                    "The model replies the way I do, in Manglish.")
        history = gr.State([])
        pending = gr.State("")

        relationship = gr.Radio(RELATIONSHIP_CHOICES, value="best_friend",
                                label="Chat type", info="The reply follows how I text in that kind of chat.")
        chatbot = gr.Chatbot(height=480, show_label=False,
                             placeholder="Send a message in Manglish to start the conversation.")
        msg = gr.Textbox(placeholder="Type a message…", show_label=False,
                         submit_btn="Send", autofocus=True)
        gr.Examples(EXAMPLES, inputs=msg, label="Example messages")
        with gr.Row():
            clear = gr.Button("New chat", size="sm", variant="secondary")
        with gr.Accordion("Settings", open=False):
            temperature = gr.Slider(0.3, 1.2, value=0.8, step=0.05,
                                    label="Randomness (temperature)")
            length = gr.Slider(20, 120, value=max_new_tokens, step=10,
                               label="Max reply length (tokens)")

        msg.submit(show_user_message, [msg, history], [msg, pending, chatbot],
                   queue=False).then(
            reply, [pending, history, relationship, temperature, length],
            [history, chatbot])
        clear.click(new_chat, None, [history, chatbot, pending], queue=False)
        # A different relationship is a different chat.
        relationship.change(new_chat, None, [history, chatbot, pending], queue=False)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--base-model", default=None,
                        help="Override; defaults to the adapter's training_config.json")
    parser.add_argument("--memorization-md", type=Path, default=Path("eval/memorization.md"))
    parser.add_argument("--skip-gate", action="store_true",
                        help="Start even if the memorization audit failed (NOT RECOMMENDED).")
    parser.add_argument("--load-4bit", action="store_true", default=None,
                        help="Force 4-bit loading (otherwise chosen from GPU memory).")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true",
                        help="Don't open a browser tab automatically.")
    args = parser.parse_args()

    if not args.skip_gate:
        passed, msg = check_memorization_gate(args.memorization_md)
        if not passed:
            raise SystemExit(msg)
        print(msg)

    try:
        import gradio as gr
    except ImportError:
        raise SystemExit("Gradio is missing: pip install -r requirements.txt")

    model, tokenizer = load_model(args.adapter_dir, args.base_model, args.load_4bit)
    demo = build_ui(model, tokenizer, args.max_new_tokens)
    print(f"Chat UI: http://127.0.0.1:{args.port}")
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        inbrowser=not args.no_browser,
        theme=gr.themes.Soft(primary_hue="green"),
        css=CSS,
    )


if __name__ == "__main__":
    main()
