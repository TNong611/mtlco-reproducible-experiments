"""Retrain recognition paths on progressively coarser versions of the same digits."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from vision_bridge_experiment import SEEDS, fit, load_uci_digits


ROOT = Path(__file__).resolve().parent
RESOLUTIONS = (8, 6, 4, 3, 2)
MODES = ('direct_4', 'bridge_4', 'bridge_1')


def reduce_resolution(split, size):
    images, labels = split
    sampled = F.interpolate(images, size=(size, size), mode='area')
    restored_size = F.interpolate(sampled, size=(8, 8), mode='bilinear', align_corners=False)
    return restored_size, labels


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    current = load_uci_digits(device)
    earlier_path = ROOT / 'vision_bridge_results.json'
    earlier = json.loads(earlier_path.read_text(encoding='utf-8'))
    source_sha = hashlib.sha256((ROOT / 'vision_bridge_experiment.py').read_bytes()).hexdigest()
    assert earlier['script_sha256'] == source_sha
    assert earlier['datasets']['digits']['archive_sha256'] == current.metadata['archive_sha256']
    assert earlier['datasets']['digits']['test_targets'] == current.test[1].tolist()
    assert earlier['seeds'] == list(SEEDS)
    epochs = earlier['epochs']
    report = {
        'protocol': 'Paired train, validation and test examples at every spatial resolution. '
                    'Average downsample, then bilinear resize to the same 8x8 model interface. '
                    'Fit a new model at each size with the same hyperparameters and epoch budget.',
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'resolutions': RESOLUTIONS, 'epochs': epochs, 'seeds': SEEDS,
        'split_counts': [len(split[1]) for split in (current.train, current.validation, current.test)],
        'digits_archive_sha256': current.metadata['archive_sha256'], 'base_script_sha256': source_sha,
        'baseline_result_sha256': hashlib.sha256(earlier_path.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'test_targets': current.test[1].tolist(),
        'runs': [dict(run, resolution=8) for run in earlier['runs']
                 if run['dataset'] == 'digits' and run['mode'] in MODES],
    }
    assert len(report['runs']) == len(MODES)*len(SEEDS)
    target = ROOT / 'vision_resolution_results.json'
    for size in RESOLUTIONS[1:]:
        data = replace(current, train=reduce_resolution(current.train, size),
                       validation=reduce_resolution(current.validation, size),
                       test=reduce_resolution(current.test, size))
        for seed in SEEDS:
            for mode in MODES:
                outcome = fit(data, f'{size}x{size}', mode, seed, epochs, device)
                report['runs'].append(dict(outcome, resolution=size))
        partial = target.with_suffix('.tmp')
        partial.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        partial.replace(target)


if __name__ == '__main__':
    main()
