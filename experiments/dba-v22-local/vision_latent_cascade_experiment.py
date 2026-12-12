"""Compare two-stage visual resampling with direct one- and four-vector paths."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from vision_bridge_experiment import SEEDS, WIDTH, evaluate, load_uci_digits
from vision_latent_count_experiment import EPOCHS, LatentCountModel
from vision_resolution_sweep import RESOLUTIONS, reduce_resolution


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / 'vision_latent_count_results.json'
TARGET = ROOT / 'vision_latent_cascade_results.json'
BATCH_SIZE = 192
INTERMEDIATE_COUNT = 4


class FourToOneVisionModel(LatentCountModel):
    def __init__(self):
        super().__init__(1)

    def resample_tokens(self, queries, tokens):
        summaries, _ = self.resample(queries, tokens, tokens, need_weights=False)
        return self.resample_norm(queries + summaries)

    def forward(self, image, quantize_wire=False):
        grid = self.cnn(image).flatten(2).transpose(1, 2)
        source = torch.cat((self.summary.expand(len(grid), -1, -1), grid), dim=1) + self.positions
        visual = self.lower(source)
        queries = self.candidates.expand(len(grid), -1, -1)
        first_pass = self.resample_tokens(queries, visual)
        intermediate = first_pass[:, :INTERMEDIATE_COUNT]
        merge_query = queries[:, INTERMEDIATE_COUNT:INTERMEDIATE_COUNT + 1]
        wire = self.resample_tokens(merge_query, intermediate)
        if quantize_wire:
            wire = wire.to(torch.float16).to(torch.float32)
        received = self.upper(torch.cat((wire, self.readout.expand(len(grid), -1, -1)), dim=1))
        return self.classify(received[:, -1])


@torch.no_grad()
def verify_cascade(image, device):
    model = FourToOneVisionModel().to(device).eval()
    attention_shapes = []
    receiver_input = []

    def record_attention(_module, args):
        attention_shapes.append([len(args[0][0]), len(args[1][0])])

    def record_receiver(_module, args):
        receiver_input.append(len(args[0][0]))

    attention_hook = model.resample.register_forward_pre_hook(record_attention)
    receiver_hook = model.upper.register_forward_pre_hook(record_receiver)
    try:
        assert model(image).shape == (len(image), 10)
    finally:
        attention_hook.remove()
        receiver_hook.remove()
    assert attention_shapes == [[32, 20], [1, 4]]
    assert receiver_input == [2]  # one transmitted token and the receiver's readout token
    return {'attention_query_key_counts': attention_shapes, 'receiver_tokens': receiver_input[0]}


def fit(data, resolution, mode, seed, device):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = LatentCountModel(1) if mode == 'direct_1' else FourToOneVisionModel()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    images, labels = data.train
    best = None
    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        decay = (1 + math.cos(math.pi * (epoch - 1) / EPOCHS)) / 2
        optimizer.param_groups[0]['lr'] = 0.002 * (0.2 + 0.8 * decay)
        for batch in torch.randperm(len(images), generator=rng).split(BATCH_SIZE):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images[batch]), labels[batch])
            loss.backward()
            optimizer.step()
        correct, loss, _ = evaluate(model, data.validation)
        metric = correct, -loss
        if best is None or metric > best[0]:
            best = metric, epoch, {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best[2])
    correct, _, predictions = evaluate(model, data.test)
    half_correct, _, _ = evaluate(model, data.test, quantize_wire=True)
    print(f'{resolution}x{resolution} {mode} seed={seed} epoch={best[1]} '
          f'test={correct}/{len(predictions)} fp16={half_correct}', flush=True)
    return {
        'resolution': resolution, 'mode': mode, 'seed': seed, 'count': 1,
        'trainable_parameters': sum(p.numel() for p in model.parameters()),
        'fp16_payload_bytes': WIDTH * 2, 'selected_epoch': best[1], 'validation_correct': best[0][0],
        'test_correct': correct, 'test_n': len(predictions), 'test_predictions': predictions.tolist(),
        'fp16_test_correct': half_correct, 'seconds': time.perf_counter() - start,
    }


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    base = load_uci_digits(device)
    baseline_bytes = BASELINE.read_bytes()
    baseline = json.loads(baseline_bytes)
    assert baseline['archive_sha256'] == base.metadata['archive_sha256']
    assert baseline['test_targets'] == base.test[1].tolist()
    assert baseline['epochs'] == EPOCHS and baseline['batch_size'] == BATCH_SIZE
    assert baseline['seeds'] == list(SEEDS) and baseline['resolutions'] == list(RESOLUTIONS)
    for script, hash_field in (('vision_latent_count_experiment.py', 'script_sha256'),
                               ('vision_bridge_experiment.py', 'inherited_model_sha256'),
                               ('vision_resolution_sweep.py', 'resolution_helper_sha256')):
        assert hashlib.sha256((ROOT / script).read_bytes()).hexdigest() == baseline[hash_field]

    runs = [dict(run, mode='direct_4') for run in baseline['runs'] if run['count'] == 4]
    assert len(runs) == len(SEEDS) * len(RESOLUTIONS)
    expected_parameters = {run['trainable_parameters'] for run in runs}
    result = {
        'protocol': 'Train independent models with matched settings. The staged model shares its cross-attention '
                    'and normalization weights across both passes. Its final query reads only four intermediate '
                    'vectors. The receiver reads one transmitted vector and its local readout token.',
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'torch': torch.__version__, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'width': WIDTH, 'seeds': SEEDS, 'resolutions': RESOLUTIONS,
        'split_counts': [len(split[1]) for split in (base.train, base.validation, base.test)],
        'archive_sha256': base.metadata['archive_sha256'], 'test_targets': base.test[1].tolist(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'direct_4_baseline': BASELINE.name, 'direct_4_baseline_sha256': hashlib.sha256(baseline_bytes).hexdigest(),
        'cascade_forward_check': verify_cascade(base.test[0][:2], device), 'runs': runs,
    }
    for size in RESOLUTIONS:
        data = base if size == 8 else replace(base, train=reduce_resolution(base.train, size),
                                              validation=reduce_resolution(base.validation, size),
                                              test=reduce_resolution(base.test, size))
        for seed in SEEDS:
            for mode in ('direct_1', 'cascade_4_to_1'):
                run = fit(data, size, mode, seed, device)
                assert {run['trainable_parameters']} == expected_parameters
                runs.append(run)
        stage = TARGET.with_suffix('.tmp')
        stage.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        stage.replace(TARGET)


if __name__ == '__main__':
    main()
