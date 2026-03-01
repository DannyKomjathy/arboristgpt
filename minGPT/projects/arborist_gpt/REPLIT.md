# Running Arborist GPT on Replit

You **don’t attach folders** on Replit. You bring the project in one of these ways:

## Option A: Import from GitHub (recommended)

1. Put the minGPT repo on GitHub (your fork or a copy that includes the `projects/arborist_gpt` folder).
2. On Replit: **Import from GitHub** → paste the repo URL → clone.
3. In the Replit shell:
   ```bash
   pip install -e .
   pip install streamlit torch
   ```
4. Set **Run** (or “Run command”) to:
   ```bash
   streamlit run projects/arborist_gpt/app.py --server.headless true
   ```
5. Open the web app from the Replit “Webview” / URL it gives you.

## Option B: Single-folder zip for Replit

If you can’t use GitHub:

1. On your PC, zip the **entire** `minGPT` folder (so inside the zip you have `mingpt/`, `projects/`, `setup.py`, etc.).
2. On Replit, create a new Repl → **Upload project** and upload that zip (or use “Import” if Replit allows zip).
3. After unpacking, run the same commands as in Option A (install deps, then the `streamlit run ...` command).

## Where is the input data?

- **Path in the repo:** `projects/arborist_gpt/data/input.txt`
- In the **web app**: open the “Training data (input)” section; you can edit the text there and click **Save**.
- **No separate platform** is required: that one file (or the text you edit in the app) is the only “input data” the model trains on.

## Summary

| Question | Answer |
|----------|--------|
| Where do I put/generate input data? | In `projects/arborist_gpt/data/input.txt`, or via the app’s “Training data” section. |
| Do I need my own platform to host this? | No. Run locally or on Replit using this repo + the Streamlit app. |
| Can’t attach folders on Replit | Use “Import from GitHub” or upload a zip of the whole minGPT folder. |
