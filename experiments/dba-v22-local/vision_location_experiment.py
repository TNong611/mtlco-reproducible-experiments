"""Test target localization after a visual bridge commits its representation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vision_bridge_experiment import FULL_COUNT, GRID, SEEDS, WIDTH, DataSet, VisionModel, evaluate


ROOT = Path(__file__).resolve().parent
MODES = {'direct_4': FULL_COUNT, 'bridge_4': 4, 'bridge_1': 1}
CELL_SIDE = 6
IMAGE_SIDE = GRID * CELL_SIDE


def build_splits(device):
    rng = np.random.default_rng(67203)
    offsets = rng.permutation(np.arange(1, GRID**2)).tolist()
    groups = {'train': offsets[:11], 'validation': offsets[11:13], 'test': offsets[13:]}

    def split(allowed_offsets, repeats):
        images, labels = [], []
        for offset in allowed_offsets:
            for red in range(GRID**2):
                blue = (red + offset) % GRID**2
                for _ in range(repeats):
                    image = rng.normal(0.10, 0.035, (3, IMAGE_SIDE, IMAGE_SIDE)).astype(np.float32)
                    other = [i for i in range(GRID**2) if i not in (red, blue)]
                    for cell in rng.choice(other, size=2, replace=False):
                        y, x = divmod(int(cell), GRID)
                        y, x = CELL_SIDE*y+1, CELL_SIDE*x+1
                        image[:, y:y+4, x:x+4] += rng.uniform(0.25, 0.46)
                    for channel, cell in ((0, red), (2, blue)):
                        y, x = divmod(cell, GRID)
                        y = CELL_SIDE*y + rng.integers(0, 3)
                        x = CELL_SIDE*x + rng.integers(0, 3)
                        image[channel, y:y+4, x:x+4] += rng.uniform(0.70, 0.90)
                    image = image.clip(0, 1)
                    for color, label in enumerate((red, blue)):
                        selector = np.full((1, IMAGE_SIDE, IMAGE_SIDE), color, dtype=np.float32)
                        images.append(np.concatenate((image, selector), axis=0))
                        labels.append(label)
        return (torch.tensor(np.stack(images), dtype=torch.float32, device=device),
                torch.tensor(labels, dtype=torch.long, device=device))

    data = DataSet(split(groups['train'], 10), split(groups['validation'], 12), split(groups['test'], 24),
                   GRID**2, {'pair_offsets': groups, 'data_seed': 67203})
    return data


class TargetQueryModel(VisionModel):
    def __init__(self, tokens):
        super().__init__(4, tokens, GRID**2)
        self.cnn[0] = nn.Conv2d(3, 16, 3, padding=1)
        self.color_query = nn.Embedding(2, WIDTH)
        # Explicit cell coordinates are available to every visual backbone.
        row, col = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing='ij')
        base = torch.zeros(FULL_COUNT, WIDTH)
        base[-GRID**2:, :GRID] = F.one_hot(row.flatten(), GRID) * 0.4
        base[-GRID**2:, GRID:2*GRID] = F.one_hot(col.flatten(), GRID) * 0.4
        self.register_buffer('coordinates', base)

    def forward(self, image, quantize_wire=False):
        patches = self.cnn(image[:, :3]).flatten(2).transpose(1, 2)
        features = torch.cat((self.summary.expand(len(patches), -1, -1), patches), dim=1)
        visual = self.lower(features + self.positions + self.coordinates)[:, :self.bridge_tokens]
        if quantize_wire:
            visual = visual.to(torch.float16).to(torch.float32)
        # The query travels directly to the receiver, after the visual projection.
        color = image[:, 3, 0, 0].long()
        query = self.color_query(color).unsqueeze(1) + self.readout
        received = self.upper(torch.cat((visual, query), dim=1))
        return self.classify(received[:, -1])


def fit(data, mode, seed, epochs, device):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = TargetQueryModel(MODES[mode]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    images, labels = data.train
    best = None
    start = time.perf_counter()
    for epoch in range(1, epochs+1):
        model.train()
        optimizer.param_groups[0]['lr'] = 0.002 * (0.2 + 0.8 * (1 + math.cos(math.pi*(epoch-1)/epochs)) / 2)
        for batch in torch.randperm(len(images), generator=rng).split(128):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images[batch]), labels[batch])
            loss.backward()
            optimizer.step()
        correct, loss, _ = evaluate(model, data.validation)
        metric = correct, -loss
        if best is None or metric > best[0]:
            best = metric, epoch, {key: val.detach().clone() for key, val in model.state_dict().items()}
    model.load_state_dict(best[2])
    correct, _, prediction = evaluate(model, data.test)
    half_correct, _, half_prediction = evaluate(model, data.test, quantize_wire=True)
    train_correct, _, _ = evaluate(model, data.train)
    matches = (prediction == data.test[1]).reshape(-1, 2)
    pair_correct = int(matches.all(1).sum())
    print(f'{mode:9s} seed {seed} epoch {best[1]:2d} localization {correct}/{len(prediction)} '
          f'both colors {pair_correct}/{len(matches)}', flush=True)
    return {'mode': mode, 'seed': seed, 'parameters': sum(p.numel() for p in model.parameters()),
            'through_tokens': MODES[mode], 'fp16_payload_bytes': MODES[mode] * WIDTH * 2,
            'selected_epoch': best[1], 'validation_correct': best[0][0], 'train_correct': train_correct,
            'test_correct': correct, 'test_n': len(prediction), 'both_targets_correct': pair_correct,
            'unique_test_images': len(matches), 'fp16_test_correct': half_correct,
            'fp16_prediction_agreement': int((half_prediction == prediction).sum()),
            'test_predictions': prediction.tolist(), 'seconds': time.perf_counter()-start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=18)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    data = build_splits(device)
    result = {'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
              'purpose': 'Post-pilot synthetic localization with the red/blue query withheld from the sender',
              'layers': 4, 'width': WIDTH, 'epochs': args.epochs, 'seeds': SEEDS,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'base_script_sha256': hashlib.sha256((ROOT/'vision_bridge_experiment.py').read_bytes()).hexdigest(),
              **data.metadata, 'train_queries': len(data.train[1]), 'validation_queries': len(data.validation[1]),
              'test_queries': len(data.test[1]), 'test_targets': data.test[1].tolist(),
              'runs': [fit(data, mode, seed, args.epochs, device) for seed in SEEDS for mode in MODES]}
    target = ROOT/'vision_location_results.json'
    pending = target.with_suffix('.tmp')
    pending.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    pending.replace(target)


if __name__ == '__main__':
    main()
