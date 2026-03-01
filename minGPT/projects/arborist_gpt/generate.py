"""
Generate answers from the trained arborist GPT (fruit trees, raspberries, privacy evergreens).
Run after training: python projects/arborist_gpt/generate.py "When should I prune fruit trees?"
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

import torch
from mingpt.model import GPT
from mingpt.utils import CfgNode as CN

# Reuse CharDataset to get vocab
from train import CharDataset, get_config


def load_model_and_dataset(checkpoint_dir=None):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(script_dir, '..', '..', 'out', 'arborist_gpt')
    data_path = os.path.join(script_dir, 'data', 'input.txt')

    if not os.path.isfile(data_path):
        raise FileNotFoundError('Data not found: %s' % data_path)

    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    config = get_config()
    train_dataset = CharDataset(config.data, text)

    config.model.vocab_size = train_dataset.get_vocab_size()
    config.model.block_size = train_dataset.get_block_size()
    model = GPT(config.model)

    ckpt_path = os.path.join(checkpoint_dir, 'model.pt')
    if os.path.isfile(ckpt_path):
        state = torch.load(ckpt_path, map_location='cpu')
        model.load_state_dict(state, strict=False)
        print('Loaded', ckpt_path)
    else:
        print('Warning: no checkpoint at', ckpt_path, '— using untrained model for demo.')

    model.eval()
    return model, train_dataset


def generate(prompt, model, dataset, max_new_tokens=400, temperature=0.8, top_k=10):
    device = next(model.parameters()).device
    try:
        indices = [dataset.stoi[c] for c in prompt]
    except KeyError as e:
        raise ValueError('Prompt contains a character not in the training vocabulary: %s' % e)
    x = torch.tensor([indices], dtype=torch.long, device=device)
    with torch.no_grad():
        y = model.generate(x, max_new_tokens, temperature=temperature, do_sample=True, top_k=top_k)[0]
    # Decode only the new part (after the prompt)
    new_tokens = y[len(indices):]
    return ''.join([dataset.itos[int(i)] for i in new_tokens])


if __name__ == '__main__':
    prompt = sys.argv[1] if len(sys.argv) > 1 else "How do I grow raspberries?"
    model, dataset = load_model_and_dataset()
    out = generate(prompt, model, dataset)
    print("Prompt:", prompt)
    print("Completion:", out)
