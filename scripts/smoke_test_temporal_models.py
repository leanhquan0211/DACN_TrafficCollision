"""Phase 4 technical smoke test on v013_pair_temporal_pseudo (NOT model evaluation).

Verifies DataLoader, forward/backward pass, BCEWithLogitsLoss, CausalGRU masking,
checkpoint save/load, and inference compatibility for T0-last, T0-agg, and B3-GRU.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pair_temporal_dataset import T0_AGG_FEATURE_NAMES, make_pair_dataloaders
from src.temporal_verifiers import FEATURE_NAMES, make_model


def smoke_test_mode(data_path: Path, mode: str, tmp_dir: Path) -> dict:
    train_loader, val_loader = make_pair_dataloaders(data_path, mode=mode, batch_size=16)
    if mode == 'b3_gru':
        model = make_model('gru', input_size=len(FEATURE_NAMES) + 1, hidden_size=32)
    elif mode == 't0_last':
        model = make_model('mlp', input_size=len(FEATURE_NAMES) + 1, hidden_size=32)
    else:
        model = make_model('mlp', input_size=len(T0_AGG_FEATURE_NAMES), hidden_size=32)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    xb, yb = next(iter(train_loader))
    opt.zero_grad()
    logits = model(xb)
    loss = loss_fn(logits, yb)
    loss.backward()
    opt.step()

    ckpt = tmp_dir / f'{mode}_smoke.pt'
    torch.save(model.state_dict(), ckpt)

    if mode == 'b3_gru':
        reloaded = make_model('gru', input_size=len(FEATURE_NAMES) + 1, hidden_size=32)
    elif mode == 't0_last':
        reloaded = make_model('mlp', input_size=len(FEATURE_NAMES) + 1, hidden_size=32)
    else:
        reloaded = make_model('mlp', input_size=len(T0_AGG_FEATURE_NAMES), hidden_size=32)
    reloaded.load_state_dict(torch.load(ckpt, weights_only=True))
    reloaded.eval()

    vx, vy = next(iter(val_loader))
    with torch.no_grad():
        v_logits = reloaded(vx)
        v_loss = float(loss_fn(v_logits, vy).item())

    return {
        'mode': mode,
        'train_batch': list(xb.shape),
        'val_batch': list(vx.shape),
        'train_loss': round(float(loss.item()), 4),
        'val_loss': round(v_loss, 4),
        'ckpt_bytes': ckpt.stat().st_size,
    }


def main() -> None:
    data_path = ROOT / 'outputs/data_audits/v013_pair_temporal_pseudo/temporal_data.json'
    tmp_dir = ROOT / '.tmp/smoke_test_temporal'
    tmp_dir.mkdir(parents=True, exist_ok=True)
    results = [smoke_test_mode(data_path, m, tmp_dir) for m in ('t0_last', 't0_agg', 'b3_gru')]
    print(json.dumps({
        'scope': 'technical_smoke_test_only_not_evaluation',
        'results': results,
    }, indent=2))


if __name__ == '__main__':
    main()
