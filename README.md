# Melee World Model v1

State-based Super Smash Bros. Melee world model trained only from Slippi replay files.

## Setup

```bash
cd Documents/pac
python3 -m venv .venv
.venv/bin/pip install -U huggingface_hub peppi-py py-slippi numpy pandas torch tqdm pytest
```

## Current status

The project starts with a small dataset of 1,000 replays. The Hugging Face repository is organized into character-named folders containing `.slp` files.
