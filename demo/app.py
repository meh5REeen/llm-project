"""Streamlit demo: bilingual Urdu / English chat. Run with: streamlit run demo/app.py"""
import re

import pandas as pd
import streamlit as st

import engine
from translation_aid import reference, translation_context

REPORTS = engine.HERE.parent / "reports" / "stage4"
EXAMPLES = [  # chosen from tasks the model handles; open Urdu factual questions often fail
    "What is the capital of Pakistan?",
    "انگریزی میں ترجمہ کریں: آج موسم بہت اچھا ہے۔",
    "Translate into Urdu: I am reading a book.",
    "انگریزی میں ترجمہ کریں: میں کل لاہور جاؤں گا۔",
    "Summarize in one sentence: The roof leaked during a storm. The theatre will close for two days to fix the leak.",
    "اس جملے کا جذبہ بتائیں: مجھے یہ فلم بہت پسند آئی۔",
]

st.set_page_config(page_title="Urdu–English Chat", page_icon="💬", layout="centered")
# Let each paragraph pick its own direction, so Urdu reads right to left and English left to right.
st.markdown("""<style>
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li,
[data-testid="stChatInput"] textarea, .stButton p {unicode-bidi: plaintext; text-align: start;}
</style>""", unsafe_allow_html=True)


def plain(text):
    """Stop Markdown turning a leading "15." or "-" in a message into a list."""
    return re.sub(r"^(\s*)(\d+)([.)])|^(\s*)([-+*#>])(?=\s)",
                  lambda m: f"{m[1]}{m[2]}\\{m[3]}" if m[2] else f"{m[4]}\\{m[5]}", text, flags=re.M)


@st.cache_resource(show_spinner="Loading model (first run takes a while)…", max_entries=1)
def get_model(label, _adapters):
    return engine.load(label, _adapters)


@st.cache_data(show_spinner="Checking adapters…")
def get_adapters(stamp):
    return engine.find_adapters()


def secret(name):
    try:
        return st.secrets.get(name)
    except FileNotFoundError:  # no secrets file when running locally
        return None


@st.cache_resource(show_spinner="Downloading trained adapters…")
def fetch_adapters(repo):
    engine.download_adapters(repo, secret("HF_TOKEN"))


def local_adapters():
    engine.ADAPTERS.mkdir(exist_ok=True)
    stamp = tuple(sorted((str(p), p.stat().st_mtime) for p in engine.ADAPTERS.rglob("*")))
    return get_adapters(stamp)


adapters = local_adapters()
# On a cloud host the adapters are not in Git. Set ADAPTER_REPO (and HF_TOKEN for a private repo)
# in the app's secrets to download them.
if not {"cpt", "cpt_sft"} <= set(adapters) and secret("ADAPTER_REPO"):
    fetch_adapters(secret("ADAPTER_REPO"))
    adapters = local_adapters()
available = [label for label, needs in engine.MODELS.items() if all(n in adapters for n in needs)]

with st.sidebar:
    st.header("Settings")
    label = st.selectbox("Model", available)
    mode = st.radio("Answer style", engine.MODES)
    limit = st.slider("Token limit", 32, 256, 128, 16)
    guided = st.checkbox("Give Qwen three Urdu translation examples", value=False)
    aid = st.checkbox("Show rule-based Urdu comparison", value=True,
                      help="Separate from the model. Covers simple preferences and activities. Turn off for model-only testing.")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
    st.caption("A 0.5B research prototype. Answers are often wrong; check anything important.")

st.title("Urdu–English Chat")
st.caption("Qwen2.5-0.5B adapted to Urdu with continued pretraining and instruction tuning")

if not {"cpt", "cpt_sft"} <= set(adapters):
    st.warning("The trained adapters were not found, so only the untrained base model is available. "
               "Locally, put them in `demo/adapters/`. On Streamlit Cloud, set `ADAPTER_REPO` and "
               "`HF_TOKEN` in the app's secrets. See `demo/README.md`.")

chat_tab, results_tab, about_tab = st.tabs(["Chat", "Results", "About"])

with results_tab:
    st.subheader("Held-out evaluation")
    scores = pd.read_csv(REPORTS / "scores.csv", encoding="utf-8-sig")
    scores = scores[scores.task == "all"].pivot(index="model", columns="target_language", values="overall")
    st.markdown("**Judge score out of 5** (higher is better)")
    st.dataframe(scores.rename(columns={"all": "Overall", "en": "English", "ur": "Urdu"}))
    st.markdown("**Test perplexity** (lower is better)")
    ppl = pd.read_csv(REPORTS / "perplexity.csv", encoding="utf-8-sig").set_index("model")
    st.dataframe(ppl.rename(columns={"ur": "Urdu", "en": "English"}))
    st.image(str(REPORTS / "comparison.png"))
    st.info("CPT + SFT scored 0.18 points above direct SFT, but the 95% interval (−0.005 to +0.36) "
            "includes zero, so the gain is inconclusive. The judge was a single model, not a human.")

with about_tab:
    st.markdown("""
**Pipeline:** Qwen2.5-0.5B → LoRA continued pretraining (80% Urdu / 20% English, 30M tokens)
→ LoRA instruction tuning on Urdu and English data.

**Answer styles**
- *Short answer:* blocks repetition and **forces** a stop at the first sentence end. It can cut
  off early, for example at a decimal point or abbreviation.
- *Longer answer:* blocks repetition and runs until the token limit.
- *Raw greedy:* the decoding used in the evaluation, with no help.

**Known limits:** each question is answered on its own, because training used single
question–answer pairs. Open factual questions in Urdu are often wrong. The model rarely stops on its own, makes factual errors, and is weakest at
translation. Details are in `reports/stage4/failure_analysis.md`.
""")

with chat_tab:
    messages = st.session_state.setdefault("messages", [])
    picked = None
    if not messages:
        st.markdown("Ask in **English** or **اردو**, or try one of these:")
        columns = st.columns(2)
        for i, example in enumerate(EXAMPLES):
            if columns[i % 2].button(example, key=f"example{i}", use_container_width=True):
                picked = example
    history = st.container()
    with history:
        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(plain(message["content"]) if message["role"] == "user" else message["content"])
                if message.get("note"):
                    st.caption(message["note"])
                if aid and message.get("reference"):
                    st.markdown("**Rule-based translation · separate from Qwen**")
                    st.markdown(message["reference"])
                    if "\n" in message["reference"]:
                        st.caption("Masculine and feminine forms, respectively.")

prompt = st.chat_input("Type a message · پیغام لکھیں") or picked
if prompt:
    context = translation_context(prompt, guided)
    method = " · three examples" if len(context) > 1 else ""
    with history:
        with st.chat_message("user"):
            st.markdown(plain(prompt))
        with st.chat_message("assistant"):
            tok, model = get_model(label, adapters)
            reply = engine.Reply(tok, model, context, mode, limit)
            answer = st.write_stream(reply)
    answer = answer if isinstance(answer, str) else ""
    messages.append({"role": "user", "content": prompt})
    messages.append({"role": "assistant", "content": answer.strip() or "*(empty answer)*",
                     "reference": reference(prompt), "note": f"{label}{method} · {reply.tokens} tokens · {reply.reason}"})
    st.rerun()
