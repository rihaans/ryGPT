# ryGPT

A language model that texts like me. It is Qwen2.5-7B, fine-tuned on my WhatsApp chats so it replies in **Manglish** (Malayalam typed in English letters), in my style: short messages, often sent several in a row.

> Personal project. It was trained on private chats, so the data and the model are not published.

```
[friend] > Bro match kando?
[ryGPT]  > Match onuila man

[friend] > Bro nale cricket kalikkan varunnundo?
[friend] > 6 manikku ground il
[ryGPT]  > No idea
[ryGPT]  > Naan kore nyt nokam
```
*The prompts above are made up. The replies are real model output.*

## How it works

1. **Data:** 4 WhatsApp chats (3 one-on-one, 1 group), 622k messages, 341k of them mine. Names, phone numbers, emails and UPI IDs are replaced with placeholders before anything else happens.
2. **Examples:** every time I reply, the messages I send in a row become one target, and the conversation before it becomes the context. That gives 143k examples, split 90/10 by conversation so the validation chats are never seen in training.
3. **Training:** a QLoRA fine-tune of Qwen2.5-7B-Instruct.
   - LoRA rank 16 on all attention and MLP layers, with the base model loaded in 4-bit.
   - Learning rate 1e-4, effective batch size 32, 1 epoch (4,063 steps).
   - Ran on Kaggle's free 2× T4 GPUs: about 17.5 hours over two sessions, with automatic resume from the last checkpoint.
   - The model only learns from my replies. The context is used as input but is never itself a training target.

## Results

All numbers are on held-out validation chats the model never trained on.

**1. Perplexity: how well it predicts my real next message** (lower is better)

| | Base model | Fine-tuned | Change |
|---|---:|---:|---:|
| All chats | 1,895 | 28.2 | −98.5% |
| Group chat | 35,219 | 79.6 | −99.8% |

The base model has almost never seen Manglish chat, so this gap mostly shows how bad it is at it. The group chat is the hardest part for both models.

**2. Style classifier: does it sound like me or like someone else?**

A text classifier (TF-IDF + logistic regression) is trained to tell my messages apart from other people's Manglish. It then judges 51 replies for the same held-out conversations from three sources: the fine-tuned model, the base model, and my actual reply. Every message is cut to its first 8 tokens, so the classifier can't win on length alone.

| Judged as "me" when compared against… | Fine-tuned | Base | My real replies |
|---|---:|---:|---:|
| The people I chat with | **88%** | 47% | 65% |
| Public Manglish YouTube comments | **100%** | 51% | 100% |

- Against the people I chat with, the fine-tuned model scores *higher* than my own replies. It writes a concentrated, average version of my style: my most common fillers and spellings, every time. Real messages vary more.
- With only 51 replies, each number is roughly ±13 points.

**3. Reply length**

| | Median words per reply |
|---|---:|
| My real replies | 3 |
| Fine-tuned | 4 |
| Base model | 24 |

**4. Memorization: does it repeat training messages word for word?**

I took 200 training replies and 200 unseen validation replies (each at least 6 words) and generated a reply for each context. A reply is flagged if it overlaps the real one by 80% or more.

| | Checked | Flagged |
|---|---:|---:|
| Training replies (seen) | 200 | 0 (0%) |
| Validation replies (unseen) | 200 | 0 (0%) |

It passes the gate: the model may only be demoed if training replies are copied no more than 5 points more often than unseen ones.

## Limitations

- **The replies are short and often vague.** Almost half of my real replies are 1–2 words ("ok", "aaah", an emoji), so that's what it learned.
- **It doesn't know my life.** Real replies depend on context the two of us share. The model makes details up instead.
- **It copies style, not personality.** It sounds like me more than it thinks like me.

## Run it on your own chats

You need Python 3.11+. Training the 7B model needs a GPU with 16 GB or more (Kaggle's free T4s work). Chatting with it works on an 8 GB GPU.

**1. Setup**
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install bitsandbytes
```

**2. Add your chats.** In WhatsApp, open a chat → ⋮ → More → **Export chat** → **Without media**. Put the `.zip` files in `data/raw/`.

**3. Build the dataset**
```bash
python scripts/01_parse_whatsapp.py
python scripts/02_anonymize.py --self-name "Your WhatsApp Name"
python scripts/03_build_dataset.py --best-friend-chat "your best friend's chat name"
python scripts/04_data_stats.py --best-friend-chat "your best friend's chat name"
```
Each chat gets a tag: the one you name is `best_friend`, any other chat with one person is `friend`, and chats with several people are `group`. The chat name is the zip's filename without `WhatsApp Chat - `, in lowercase (`WhatsApp Chat - Alex.zip` → `alex`). `--best-friend-chat` is optional. Check `eval/data_stats.md` looks right.

**4. Train**
- **Free:** use the Kaggle notebook [kaggle/ryGPT_train_7b.ipynb](kaggle/ryGPT_train_7b.ipynb). The step-by-step guide is in [.docs/KAGGLE_DEPLOY.md](.docs/KAGGLE_DEPLOY.md).
- **Your own GPU:** run `python scripts/train_7b.py`, or `python scripts/06_train_model.py` for the faster 1.5B model.

Training resumes from the last checkpoint if it's interrupted.

**5. Evaluate**
```bash
python scripts/fetch_eval_negatives.py   # builds the "not me" comparison sets
python scripts/07_evaluate.py --adapter-dir models/lora_adapter_7b --load-4bit
```
Results are written to `eval/`.

**6. Chat**

In your browser:
```bash
python scripts/08_demo.py
```
This opens a chat page at http://127.0.0.1:7860. You type as the other person and the model replies as you, one bubble per message, remembering the conversation. Pick **Best friend**, **Friend** or **Group** at the top. **New chat** starts over. It only runs on your own machine and only starts if the memorization check passed.

Or in the terminal:
```bash
python scripts/chat.py --relationship friend
```
Use `/rel best_friend` or `/rel group` to switch mode, `/reset` for a new conversation and `/quit` to exit.

Both load `models/lora_adapter_7b` by default (`--adapter-dir` to change) and switch to 4-bit automatically when the model doesn't fit your GPU otherwise. The first message takes a few seconds; after that replies take 1–5 s on an 8 GB laptop GPU.

Tests: `pytest tests/` (183 tests).

## Privacy

- Raw chats, the anonymized data, the name mapping and the model are all gitignored, so nothing from the chats is in this repo.
- The training data was uploaded to Kaggle as a private dataset only for the training run and deleted afterwards.
- No public model release: a model trained on private conversations can leak them, which is why the memorization audit exists.

## More detail

- [.docs/DECISIONS.md](.docs/DECISIONS.md): every design decision and why
- [.docs/EVAL_PLAN.md](.docs/EVAL_PLAN.md): eval methodology
- [.docs/DATA_SCHEMA.md](.docs/DATA_SCHEMA.md): data formats between pipeline steps
