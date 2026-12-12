"""Compare direct visual recognition and learned Transformer token bottlenecks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
import urllib.request
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
UCI_PAGE = 'https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits'
UCI_ZIP = 'https://archive.ics.uci.edu/static/public/80/optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits.zip'
UCI_SHA = '0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0'
WIDTH = 48
GRID = 4
SUMMARY_COUNT = 4
FULL_COUNT = GRID**2 + SUMMARY_COUNT
SEEDS = (101, 202, 303)
MODES = {
    'direct_4': (4, FULL_COUNT),
    'bridge_4': (4, 4),
    'bridge_1': (4, 1),
    'direct_2': (2, FULL_COUNT),
}


@dataclass(frozen=True)
class DataSet:
    train: tuple[torch.Tensor, torch.Tensor]
    validation: tuple[torch.Tensor, torch.Tensor]
    test: tuple[torch.Tensor, torch.Tensor]
    classes: int
    metadata: dict


def load_uci_digits(device):
    path = Path(tempfile.gettempdir()) / 'dba-optdigits-uci.zip'
    if path.exists():
        payload = path.read_bytes()
    else:
        with urllib.request.urlopen(UCI_ZIP, timeout=30) as response:
            payload = response.read(2_000_000)
    sha = hashlib.sha256(payload).hexdigest()
    if sha != UCI_SHA:
        raise RuntimeError(f'Unexpected UCI archive SHA256: {sha}')
    if not path.exists():
        path.write_bytes(payload)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        train = np.loadtxt(io.BytesIO(archive.read('optdigits.tra')), delimiter=',', dtype=np.int64)
        test = np.loadtxt(io.BytesIO(archive.read('optdigits.tes')), delimiter=',', dtype=np.int64)
    assert train.shape == (3823, 65) and test.shape == (1797, 65)
    rng = np.random.default_rng(31501)
    fit_rows, validation_rows = [], []
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(train[:, -1] == label))
        count = round(0.12 * len(indices))
        validation_rows.extend(indices[:count])
        fit_rows.extend(indices[count:])

    def tensors(rows):
        assert (rows[:, :-1] >= 0).all() and (rows[:, :-1] <= 16).all()
        images = torch.tensor(rows[:, :-1].reshape(-1, 1, 8, 8), dtype=torch.float32, device=device) / 16
        labels = torch.tensor(rows[:, -1], dtype=torch.long, device=device)
        return images, labels

    return DataSet(tensors(train[fit_rows]), tensors(train[validation_rows]), tensors(test), 10,
                   {'source': UCI_PAGE, 'archive_sha256': sha, 'official_test': True,
                    'validation_sampling_seed': 31501, 'image_size': [8, 8]})


def glyphs():
    plus = np.zeros((5, 5), dtype=np.float32)
    plus[2, :] = plus[:, 2] = 1
    cross = np.eye(5, dtype=np.float32) + np.fliplr(np.eye(5, dtype=np.float32))
    cross[2, 2] = 1
    ring = np.ones((5, 5), dtype=np.float32)
    ring[1:4, 1:4] = 0
    bar = np.zeros((5, 5), dtype=np.float32)
    bar[2, :] = 1
    elbow = np.zeros((5, 5), dtype=np.float32)
    elbow[:, 1] = elbow[3, 1:] = 1
    return plus, cross, ring, bar, elbow


def paired_positions():
    groups = [[] for _ in range(4)]
    for first in range(GRID**2):
        for second in range(GRID**2):
            row_a, col_a = divmod(first, GRID)
            row_b, col_b = divmod(second, GRID)
            if row_a == row_b or col_a == col_b:
                continue
            label = 2 * int(row_a > row_b) + int(col_a > col_b)
            groups[label].append((first, second, label))
    assert all(len(group) == 36 for group in groups)
    return groups


def load_spatial_task(device):
    rng = np.random.default_rng(31502)
    images_by_split = {'train': [], 'validation': [], 'test': []}
    pairs_by_split = {'train': [], 'validation': [], 'test': []}
    patterns = glyphs()
    for group in paired_positions():
        ordered = [group[i] for i in rng.permutation(len(group))]
        split_groups = [('train', ordered[:26], 24), ('validation', ordered[26:30], 20),
                        ('test', ordered[30:], 40)]
        for split, pairs, copies in split_groups:
            for first, second, label in pairs:
                pairs_by_split[split].append((first, second, label))
                other_cells = [cell for cell in range(GRID**2) if cell not in (first, second)]
                for _ in range(copies):
                    image = rng.normal(0.10, 0.05, (24, 24)).astype(np.float32)
                    added = rng.choice(other_cells, size=rng.integers(1, 4), replace=False)
                    assignments = [(first, 0), (second, 1)]
                    assignments.extend((cell, rng.integers(2, 5)) for cell in added)
                    for cell, pattern in assignments:
                        row, col = divmod(int(cell), GRID)
                        r = row * 6 + rng.integers(0, 2)
                        c = col * 6 + rng.integers(0, 2)
                        image[r:r+5, c:c+5] += patterns[pattern] * rng.uniform(0.65, 0.9)
                    images_by_split[split].append((image.clip(0, 1), label))

    def tensors(records):
        images, labels = zip(*records)
        return (torch.tensor(np.stack(images)[:, None], dtype=torch.float32, device=device),
                torch.tensor(labels, dtype=torch.long, device=device))

    return DataSet(tensors(images_by_split['train']), tensors(images_by_split['validation']),
                   tensors(images_by_split['test']), 4,
                   {'source': 'synthetic plus/X relative row and column', 'generation_seed': 31502,
                    'image_size': [24, 24], 'distinct_placement_pairs': pairs_by_split})


class VisionModel(nn.Module):
    def __init__(self, depth, bridge_tokens, classes):
        super().__init__()
        self.bridge_tokens = bridge_tokens
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, WIDTH, 3, stride=2, padding=1), nn.GroupNorm(4, WIDTH), nn.GELU(),
            nn.AdaptiveAvgPool2d((GRID, GRID)),
        )
        self.positions = nn.Parameter(torch.randn(FULL_COUNT, WIDTH) * 0.03)
        self.summary = nn.Parameter(torch.randn(SUMMARY_COUNT, WIDTH) * 0.03)
        self.readout = nn.Parameter(torch.randn(1, WIDTH) * 0.03)

        def stack(n):
            return nn.Sequential(*(nn.TransformerEncoderLayer(
                WIDTH, 4, dim_feedforward=2*WIDTH, dropout=0.0, activation='gelu',
                batch_first=True, norm_first=True) for _ in range(n)))

        self.lower = stack(depth // 2)
        self.upper = stack(depth // 2)
        self.classify = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, classes))

    def forward(self, image, quantize_wire=False):
        grid = self.cnn(image).flatten(2).transpose(1, 2)
        joined = torch.cat((self.summary.expand(len(grid), -1, -1), grid), dim=1) + self.positions
        bridge = self.lower(joined)[:, :self.bridge_tokens]
        if quantize_wire:
            bridge = bridge.to(torch.float16).to(torch.float32)
        receiving = self.upper(torch.cat((bridge, self.readout.expand(len(grid), -1, -1)), dim=1))
        return self.classify(receiving[:, -1])


@torch.no_grad()
def evaluate(model, split, quantize_wire=False):
    images, labels = split
    model.eval()
    output = torch.cat([model(batch, quantize_wire) for batch in images.split(192)])
    predictions = output.argmax(dim=1)
    return int((predictions == labels).sum()), F.cross_entropy(output, labels).item(), predictions


def fit(data, dataset, mode, seed, epochs, device):
    depth, count = MODES[mode]
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = VisionModel(depth, count, data.classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    images, labels = data.train
    best = None
    start = time.perf_counter()
    for epoch in range(1, epochs+1):
        model.train()
        for group in optimizer.param_groups:
            group['lr'] = 0.002 * (0.15 + 0.85 * (1 + np.cos(np.pi * (epoch-1) / epochs)) / 2)
        for batch in torch.randperm(len(images), generator=rng).split(128):
            batch = batch.to(device)
            loss = F.cross_entropy(model(images[batch]), labels[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        correct, loss, _ = evaluate(model, data.validation)
        metric = correct, -loss
        if best is None or metric > best[0]:
            best = metric, epoch, {key: val.detach().clone() for key, val in model.state_dict().items()}
    model.load_state_dict(best[2])
    correct, _, predictions = evaluate(model, data.test)
    half_correct, _, half_predictions = evaluate(model, data.test, quantize_wire=True)
    train_correct, _, _ = evaluate(model, data.train)
    print(f'{dataset:8s} {mode:9s} seed {seed} epoch {best[1]:2d} '
          f'test {correct}/{len(predictions)}', flush=True)
    return {
        'dataset': dataset, 'mode': mode, 'seed': seed, 'layers': depth, 'through_tokens': count,
        'parameters': sum(p.numel() for p in model.parameters()), 'fp16_payload_bytes': count * WIDTH * 2,
        'selected_epoch': best[1], 'validation_correct': best[0][0], 'train_correct': train_correct,
        'test_correct': correct, 'test_n': len(predictions), 'fp16_test_correct': half_correct,
        'fp16_prediction_agreement': int((half_predictions == predictions).sum()),
        'test_predictions': predictions.tolist(), 'seconds': time.perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    datasets = {'digits': load_uci_digits(device), 'spatial': load_spatial_task(device)}
    result = {
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU', 'torch': torch.__version__,
        'epochs': args.epochs, 'seeds': SEEDS, 'grid_tokens': GRID**2, 'summary_tokens': SUMMARY_COUNT,
        'width': WIDTH, 'datasets': {name: {**data.metadata, 'train_n': len(data.train[0]),
            'validation_n': len(data.validation[0]), 'test_n': len(data.test[0]),
            'test_targets': data.test[1].tolist()} for name, data in datasets.items()},
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'runs': [],
    }
    for name, data in datasets.items():
        for seed in SEEDS:
            for mode in MODES:
                result['runs'].append(fit(data, name, mode, seed, args.epochs, device))
    target = ROOT / 'vision_bridge_results.json'
    staged = target.with_suffix('.tmp')
    staged.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    staged.replace(target)


if __name__ == '__main__':
    main()
