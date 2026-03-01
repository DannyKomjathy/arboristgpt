"""
Arborist GPT – Web UI
Edit training data and ask questions. Run from minGPT repo root:
  streamlit run projects/arborist_gpt/app.py

On Replit: clone this repo, then run the same command (or set Run to that command).
"""

import os
import sys
import subprocess

# Repo root = parent of projects/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DATA_FILE = os.path.join(SCRIPT_DIR, "data", "input.txt")
OUT_DIR = os.path.join(REPO_ROOT, "out", "arborist_gpt")
CKPT_PATH = os.path.join(OUT_DIR, "model.pt")

sys.path.insert(0, REPO_ROOT)

# Load PyTorch before Streamlit to avoid Windows DLL init errors (c10.dll)
import torch  # noqa: E402

import streamlit as st

st.set_page_config(page_title="Arborist GPT", page_icon="🌳")
st.title("🌳 Arborist GPT")
st.caption("Fruit trees, raspberries, privacy evergreens — train on your data and ask questions.")

# ----- Training data (input) -----
st.header("1. Training data (input)")
st.markdown("**Where the input lives:** `projects/arborist_gpt/data/input.txt`")
st.markdown("Edit the text below and click **Save**. Then train the model so it learns from this content. Quality over quantity.")

if os.path.isfile(DATA_FILE):
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        current_text = f.read()
else:
    current_text = ""
    os.makedirs(os.path.dirname(DATA_FILE), exist_ok=True)

edited = st.text_area(
    "Training text",
    value=current_text,
    height=300,
    help="Paste or type arborist/gardening content: pruning, planting, spacing, raspberry care, evergreen care, etc.",
)
if st.button("Save training data to input.txt"):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        f.write(edited)
    st.success("Saved to " + DATA_FILE)

# ----- Train -----
st.header("2. Train the model")
st.markdown("Training reads from `data/input.txt` and saves the model to `out/arborist_gpt/model.pt`. On CPU this can be slow (many minutes).")

train_iters = st.number_input("Training iterations", min_value=100, max_value=10000, value=500, step=100)
if st.button("Run training"):
    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, "train.py"),
        "--trainer.max_iters=%d" % train_iters,
    ]
    st.code(" ".join(cmd))
    with st.spinner("Training... (watch the terminal for progress)"):
        try:
            result = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=3600,
            )
            st.text(result.stdout or "(no stdout)")
            if result.stderr:
                st.text("stderr: " + result.stderr)
            if result.returncode == 0:
                st.success("Training finished. You can ask questions below.")
            else:
                st.error("Training exited with code " + str(result.returncode))
        except subprocess.TimeoutExpired:
            st.warning("Training timed out. You can run it in a terminal: `python projects/arborist_gpt/train.py --trainer.max_iters=...`")
        except Exception as e:
            st.error(str(e))

# ----- Ask a question -----
st.header("3. Ask a question")
st.markdown("Uses the model in `out/arborist_gpt/model.pt` if it exists.")

question = st.text_input(
    "Your question",
    value="When should I prune fruit trees?",
    placeholder="e.g. How do I grow raspberries? How far apart to plant Emerald Green arborvitae?",
)

if st.button("Generate answer"):
    if not question.strip():
        st.warning("Enter a question.")
    else:
        try:
            from mingpt.model import GPT
            from train import CharDataset, get_config

            if not os.path.isfile(DATA_FILE):
                st.error("No training data file. Save text in step 1 first.")
            else:
                with open(DATA_FILE, "r", encoding="utf-8") as f:
                    text = f.read()
                config = get_config()
                dataset = CharDataset(config.data, text)
                config.model.vocab_size = dataset.get_vocab_size()
                config.model.block_size = dataset.get_block_size()
                model = GPT(config.model)

                if os.path.isfile(CKPT_PATH):
                    state = torch.load(CKPT_PATH, map_location="cpu")
                    model.load_state_dict(state, strict=False)
                    st.caption("Loaded checkpoint: " + CKPT_PATH)
                else:
                    st.warning("No checkpoint found; showing untrained model output.")

                model.eval()
                try:
                    indices = [dataset.stoi[c] for c in question]
                except KeyError as e:
                    st.error("Question contains a character not in the training data: " + str(e))
                else:
                    x = torch.tensor([indices], dtype=torch.long)
                    with torch.no_grad():
                        y = model.generate(x, 350, temperature=0.8, do_sample=True, top_k=10)[0]
                    answer = "".join([dataset.itos[int(i)] for i in y[len(indices):]])
                    st.text_area("Generated answer", value=answer, height=200, disabled=True)
        except Exception as e:
            st.error("Error: " + str(e))
            if "DLL" in str(e) or "c10" in str(e):
                st.caption("See projects/arborist_gpt/TROUBLESHOOTING.md for Windows DLL fixes.")
            import traceback
            st.code(traceback.format_exc())

# ----- Replit note -----
st.divider()
st.caption(
    "To use on Replit: clone this repo (e.g. Import from GitHub), install deps (pip install -e . streamlit torch), "
    "then set Run to: streamlit run projects/arborist_gpt/app.py --server.headless true"
)
