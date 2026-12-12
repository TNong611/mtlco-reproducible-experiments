"""Synthetic RGB gate camera and a supervised, shared two-lane CPU CNN."""

from itertools import product

import numpy as np
import torch
from torch import nn


def render_frame(mask: int, hidden_mask: int, seed: int) -> torch.Tensor:
    """Return [1,3,32,64] RGB in [0,1]. Low bit is the left gate.

    Camera motion, illumination and sensor noise depend only on the seed.
    The opaque screen replaces the entire gate, including the raised arm.
    """
    rng = np.random.default_rng(seed)
    dx, dy = rng.integers(-2, 3, size=2)
    rgb = np.empty((32, 64, 3), dtype=np.float32)
    rgb[:12] = (0.61, 0.77, 0.86)
    rgb[12:] = (0.31, 0.33, 0.34)
    for lane in range(2):
        x = 16 + lane * 32 + dx
        y = 24 + dy
        for row in range(y, 32):
            radius = 9 + (row - y) // 2
            rgb[row, x - radius:x + radius] = (0.42, 0.43, 0.43)
            rgb[row, [x - radius, x + radius - 1]] = (0.86, 0.82, 0.66)
        rgb[y - 19:y, x - 12:x + 12] = (0.64, 0.61, 0.54)
        rgb[y - 16:y, x - 9:x + 9] = (0.11, 0.16, 0.18)
        rgb[y - 4:y, x - 9:x + 9] = (0.25, 0.26, 0.27)
        bit = 1 << lane
        if hidden_mask & bit:
            rgb[y - 20:y + 2, x - 13:x + 13] = (0.19, 0.37, 0.56)
            rgb[y - 20:y + 2:4, x - 13:x + 13] = (0.39, 0.55, 0.68)
        else:
            # The same striped barrier rotates up to open the passage.
            arm = rgb[y - 10:y - 7, x - 10:x + 10]
            if mask & bit:
                arm = rgb[y - 20:y, x - 10:x - 7].transpose(1, 0, 2)
            arm[:] = (0.93, 0.29, 0.08)
            arm[:, ::4] = (0.96, 0.93, 0.84)
            rgb[y - 7:y, x - 11:x - 7] = (0.85, 0.54, 0.14)
    rgb *= rng.uniform(0.83, 1.14)
    rgb += rng.normal(0, 0.025, rgb.shape)
    return torch.from_numpy(rgb.clip(0, 1)).permute(2, 0, 1).unsqueeze(0).contiguous()


class GateVision(nn.Module):
    """Apply one convolutional classifier to each half of the camera frame."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.AvgPool2d(2), nn.Flatten(), nn.Linear(16 * 4 * 4, 3),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        crops = torch.stack(image.chunk(2, dim=-1), dim=1).flatten(0, 1)
        return self.encoder((crops - 0.4) * 4).reshape(-1, 2, 3)


def _fixtures(start: int, count: int):
    # Show all nine visible combinations for each camera setting. This
    # prevents pose, exposure or noise from predicting either label.
    images, labels = [], []
    for seed in range(start, start + count):
        for left, right in product(range(3), repeat=2):
            mask = int(left == 1) | (int(right == 1) << 1)
            hidden = int(left == 2) | (int(right == 2) << 1)
            images.append(render_frame(mask, hidden, seed))
            labels.append((left, right))
    return torch.cat(images), torch.tensor(labels)


def fit_vision(seed: int):
    """Use disjoint camera seeds for fitting and reporting. Preserve CPU RNG."""
    train_start = (1 << 40) + seed * 128
    test_start = train_start + 64
    images, labels = _fixtures(train_start, 40)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = GateVision().cpu()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
        for _ in range(12):
            for ids in torch.randperm(len(images)).split(36):
                logits = model(images[ids])
                loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels[ids].flatten())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    model.eval()
    check, target = _fixtures(test_start, 24)
    with torch.no_grad():
        probs = model(check).softmax(dim=-1)
        correct = probs.argmax(dim=-1) == target
        stats = {
            "seed": seed,
            "train_camera_seed_start": train_start,
            "heldout_camera_seed_start": test_start,
            "train_frames": len(images),
            "heldout_frames": len(check),
            "heldout_gate_accuracy": correct.float().mean().item(),
            "heldout_frame_accuracy": correct.all(dim=1).float().mean().item(),
            "heldout_min_true_probability": probs.gather(-1, target.unsqueeze(-1)).min().item(),
        }
    return model, stats


@torch.no_grad()
def encode_percept(model, image, gate_codes, wheel_code):
    """Mix the existing closed/open/hidden code vectors with CNN posteriors."""
    probs = model(image).softmax(dim=-1)
    gates = (probs.unsqueeze(-1) * gate_codes).sum(dim=-2)
    return torch.cat((gates, wheel_code.expand(len(image), 1, -1)), dim=1)
