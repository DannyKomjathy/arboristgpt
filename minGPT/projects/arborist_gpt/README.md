# Arborist GPT

Character-level GPT trained on **arborist and gardening data** so it can answer questions about:

- **Fruit trees**: pruning, planting, spacing, bare-root care
- **Raspberries**: primocane vs floricane, pruning, trellising, planting, varieties
- **Privacy evergreens**: arborvitae (Emerald Green, Green Giant), spacing, height/width, planting, care

## Data sources (quality over quantity)

- **The Old Farmer's Almanac**: pruning trees and shrubs, planting bare-root trees
- **University of Maine Cooperative Extension**: fruit tree spacing
- **UMN Extension**: pruning and training raspberries
- **Penn State Extension**: raspberry planting and care for home gardeners
- **Arbor Day Foundation / extension summaries**: privacy hedges and evergreen screening

## Setup

From the **minGPT repo root**:

```bash
pip install -e .
```

Ensure `projects/arborist_gpt/data/input.txt` exists (it contains the curated training text).

## Train

From the **minGPT repo root**:

```bash
python projects/arborist_gpt/train.py
```

Optional overrides:

```bash
python projects/arborist_gpt/train.py --trainer.max_iters=5000 --trainer.batch_size=64
```

Checkpoints are saved to `out/arborist_gpt/model.pt`.

## Generate / Q&A

**Option 1 – Web app (edit data + ask questions in the browser):**

```bash
pip install streamlit
streamlit run projects/arborist_gpt/app.py
```

**Option 2 – Command line:**

After training, run:

```bash
python projects/arborist_gpt/generate.py "When should I prune fruit trees?"
python projects/arborist_gpt/generate.py "How do I grow raspberries?"
python projects/arborist_gpt/generate.py "How far apart should I plant Emerald Green arborvitae?"
```

Optional: pass a second argument for max new tokens (default 400).
