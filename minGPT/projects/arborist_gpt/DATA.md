# Where is the input data?

## Single file = your training data

**Path (from minGPT repo root):**

```
projects/arborist_gpt/data/input.txt
```

**Full path on your machine:**

```
c:\Users\Komja\OneDrive\Documents\ACC350\minGPT\projects\arborist_gpt\data\input.txt
```

- **Edit this file** in any text editor (Notepad, VS Code, etc.). Put all the text you want the model to learn: pruning guides, planting tips, spacing, raspberry care, evergreen care, etc.
- **No separate platform needed** to “generate” data—you paste or type content into `input.txt`. Quality over quantity.
- After you change `input.txt`, run training again so the model learns from the new content.

## Using the web app

A small **web UI** is included so you don’t need to host your own platform:

- **Edit** the training text in the browser and save to `input.txt`.
- **Train** the model (or run training in a terminal).
- **Ask** questions and see generated answers.

From the **minGPT repo root**:

```bash
pip install streamlit
streamlit run projects/arborist_gpt/app.py
```

Open the URL Streamlit prints (e.g. http://localhost:8501). For **Replit**, see `projects/arborist_gpt/REPLIT.md` (clone repo from GitHub or upload a zip; no need to “attach folders”).
