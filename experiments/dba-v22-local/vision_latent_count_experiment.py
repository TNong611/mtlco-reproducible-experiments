"""Compare 4, 8 and 32 transmitted visual vectors with a shared sender design."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from vision_bridge_experiment import FULL_COUNT, SEEDS, WIDTH, VisionModel, evaluate, load_uci_digits
from vision_resolution_sweep import RESOLUTIONS, reduce_resolution


ROOT = Path(__file__).resolve().parent
COUNTS = (4, 8, 32)
EPOCHS = 16


class LatentCountModel(VisionModel):
    def __init__(self, count):
        super().__init__(4, FULL_COUNT, 10)
        self.count = count
        self.candidates = nn.Parameter(torch.randn(max(COUNTS), WIDTH) * 0.05)
        self.resample = nn.MultiheadAttention(WIDTH, num_heads=4, batch_first=True)
        self.resample_norm = nn.LayerNorm(WIDTH)

    def forward(self, image, quantize_wire=False):
        grid = self.cnn(image).flatten(2).transpose(1, 2)
        source = torch.cat((self.summary.expand(len(grid), -1, -1), grid), dim=1) + self.positions
        visual = self.lower(source)
        queries = self.candidates.expand(len(grid), -1, -1)
        summaries, _ = self.resample(queries, visual, visual, need_weights=False)
        wire = self.resample_norm(queries + summaries)[:, :self.count]
        if quantize_wire:
            wire = wire.to(torch.float16).to(torch.float32)
        received = self.upper(torch.cat((wire, self.readout.expand(len(grid), -1, -1)), dim=1))
        return self.classify(received[:, -1])


def fit(data, resolution, count, seed, device):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = LatentCountModel(count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    images, labels = data.train
    best = None
    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.param_groups[0]['lr'] = 0.002 * (0.2 + 0.8 * (1 + math.cos(math.pi*(epoch-1)/EPOCHS)) / 2)
        for batch in torch.randperm(len(images), generator=rng).split(192):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images[batch]), labels[batch])
            loss.backward()
            optimizer.step()
        correct, loss, _ = evaluate(model, data.validation)
        metric = correct, -loss
        if best is None or metric > best[0]:
            best = metric, epoch, {name: val.detach().clone() for name, val in model.state_dict().items()}
    model.load_state_dict(best[2])
    correct, _, predictions = evaluate(model, data.test)
    half_correct, _, _ = evaluate(model, data.test, quantize_wire=True)
    print(f'{resolution}x{resolution} n={count:2d} seed={seed} epoch={best[1]:2d} '
          f'test={correct}/{len(predictions)}', flush=True)
    return {'resolution': resolution, 'count': count, 'seed': seed,
            'trainable_parameters': sum(p.numel() for p in model.parameters()),
            'fp16_payload_bytes': count * WIDTH * 2, 'selected_epoch': best[1],
            'validation_correct': best[0][0], 'test_correct': correct, 'test_n': len(predictions),
            'test_predictions': predictions.tolist(), 'fp16_test_correct': half_correct,
            'seconds': time.perf_counter() - start}


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    base = load_uci_digits(device)
    result = {
        'protocol': 'A common 32-query cross-attention resampler reads the same visual sequence. '
                    'Each model trains independently and sends its first 4, 8 or 32 candidates. '
                    'All modes have the same parameter count and use matching data splits and seeds.',
        'epochs': EPOCHS, 'batch_size': 192, 'width': WIDTH, 'seeds': SEEDS,
        'counts': COUNTS, 'resolutions': RESOLUTIONS,
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'split_counts': [len(x[1]) for x in (base.train, base.validation, base.test)],
        'test_targets': base.test[1].tolist(), 'archive_sha256': base.metadata['archive_sha256'],
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'inherited_model_sha256': hashlib.sha256((ROOT/'vision_bridge_experiment.py').read_bytes()).hexdigest(),
        'resolution_helper_sha256': hashlib.sha256((ROOT/'vision_resolution_sweep.py').read_bytes()).hexdigest(),
        'runs': [],
    }
    path = ROOT / 'vision_latent_count_results.json'
    for size in RESOLUTIONS:
        if size == 8:
            data = base
        else:
            data = replace(base, train=reduce_resolution(base.train, size),
                           validation=reduce_resolution(base.validation, size), test=reduce_resolution(base.test, size))
        for seed in SEEDS:
            for count in COUNTS:
                result['runs'].append(fit(data, size, count, seed, device))
        stage = path.with_suffix('.tmp')
        stage.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        stage.replace(path)


if __name__ == '__main__':
    main()
