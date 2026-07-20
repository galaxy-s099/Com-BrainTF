"""Protocol-aligned Com-BrainTF baseline for ModelA's CC200 FC matrices."""

from __future__ import annotations

import argparse
import copy
import os
import random
from pathlib import Path
from types import SimpleNamespace

# The released Com-BrainTF implementation creates prompt tokens with `.cuda()`.
# Restrict visibility before importing PyTorch so every such tensor uses one GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("COM_BRAINTF_GPU", "0")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from source.models.COMTF.comtf import ComBrainTF


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(node_count: int) -> nn.Module:
    # These are the authors' released Com-BrainTF settings for CC200.
    config = SimpleNamespace(
        dataset=SimpleNamespace(node_sz=node_count, node_feature_sz=node_count),
        model=SimpleNamespace(
            sizes=[node_count, 8], pooling=[False, True], pos_encoding="none",
            orthogonal=True, freeze_center=True, project_assignment=True,
            pos_embed_dim=node_count, nhead=8, num_MHSA=1,
        ),
    )
    return ComBrainTF(config).cuda()


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    prediction = (probabilities >= 0.5).astype(np.int64)
    tp = int(((prediction == 1) & (labels == 1)).sum())
    tn = int(((prediction == 0) & (labels == 0)).sum())
    fp = int(((prediction == 1) & (labels == 0)).sum())
    fn = int(((prediction == 0) & (labels == 1)).sum())
    return {
        "ACC": accuracy_score(labels, prediction),
        "AUC": roc_auc_score(labels, probabilities),
        "SEN": tp / max(tp + fn, 1),
        "SPE": tn / max(tn + fp, 1),
        "F1": f1_score(labels, prediction, zero_division=0),
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels, probabilities = [], []
    for fc, label in loader:
        logits, _ = model(None, fc.cuda(non_blocking=True))
        labels.append(label.numpy())
        probabilities.append(logits.softmax(dim=1)[:, 1].cpu().numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def make_loader(fc: np.ndarray, labels: np.ndarray, index: np.ndarray, batch_size: int, shuffle: bool, workers: int) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(fc[index]), torch.from_numpy(labels[index]).long())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=True)


def train_fold(fc: np.ndarray, labels: np.ndarray, train_index: np.ndarray, test_index: np.ndarray,
               args: argparse.Namespace, split_seed: int) -> dict[str, float]:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.validation_fraction, random_state=split_seed)
    train_relative, validation_relative = next(splitter.split(train_index, labels[train_index]))
    fitting_index, validation_index = train_index[train_relative], train_index[validation_relative]
    train_loader = make_loader(fc, labels, fitting_index, args.batch_size, True, args.workers)
    validation_loader = make_loader(fc, labels, validation_index, args.batch_size, False, args.workers)
    test_loader = make_loader(fc, labels, test_index, args.batch_size, False, args.workers)
    model = build_model(fc.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.1)
    scaler = torch.amp.GradScaler("cuda")
    best_auc, best_state, best_epoch = -np.inf, None, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_fc, batch_label in train_loader:
            optimizer.zero_grad(set_to_none=True)
            batch_fc, batch_label = batch_fc.cuda(non_blocking=True), batch_label.cuda(non_blocking=True)
            with torch.autocast(device_type="cuda"):
                logits, _ = model(None, batch_fc)
                loss = F.cross_entropy(logits, batch_label)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        validation_labels, validation_probabilities = evaluate(model, validation_loader)
        validation_auc = roc_auc_score(validation_labels, validation_probabilities)
        if validation_auc > best_auc:
            best_auc, best_epoch, best_state = validation_auc, epoch, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_labels, test_probabilities = evaluate(model, test_loader)
    result = metrics(test_labels, test_probabilities)
    result["BestValEpoch"] = best_epoch
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/modela_com_braintf"))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--validation-fraction", type=float, default=0.125)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Com-BrainTF requires CUDA because the released model creates CUDA prompt tokens.")
    print(f"Device: cuda:0 | visible CUDA GPUs: {torch.cuda.device_count()} | physical GPU selector: {os.environ['CUDA_VISIBLE_DEVICES']}")
    fc = np.load(args.data_root / "X_cc200.npy").astype(np.float32)
    labels = np.load(args.data_root / "labels.npy").astype(np.int64)
    if fc.ndim != 3 or fc.shape[1] != fc.shape[2] or fc.shape[1] != 200:
        raise ValueError("Com-BrainTF's released community map requires X_cc200.npy with shape [subjects, 200, 200].")
    invalid_entries = int((~np.isfinite(fc)).sum())
    if invalid_entries:
        print(f"Replacing {invalid_entries} non-finite FC entries with 0.")
    fc = np.nan_to_num(fc, nan=0.0, posinf=0.0, neginf=0.0)
    fc = (fc + np.swapaxes(fc, 1, 2)) * 0.5
    diagonal = np.arange(fc.shape[1])
    fc[:, diagonal, diagonal] = 0
    records = []
    for seed in [int(value) for value in args.seeds.split(",") if value.strip()]:
        print(f"\n===== Seed {seed} =====")
        set_seed(seed)
        outer_splitter = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=seed)
        for fold, (train_index, test_index) in enumerate(outer_splitter.split(fc, labels), start=1):
            result = train_fold(fc, labels, train_index, test_index, args, seed * 100 + fold)
            result.update({"Seed": seed, "Fold": fold})
            records.append(result)
            print("Seed {seed} | Fold {fold}: ACC={ACC:.4f}, AUC={AUC:.4f}, SEN={SEN:.4f}, "
                  "SPE={SPE:.4f}, F1={F1:.4f}, BestValEpoch={BestValEpoch}".format(seed=seed, fold=fold, **result))
    result_frame = pd.DataFrame(records)
    metric_names = ["ACC", "AUC", "SEN", "SPE", "F1"]
    summary = {f"{metric}_mean": result_frame[metric].mean() for metric in metric_names}
    summary.update({f"{metric}_std": result_frame[metric].std(ddof=0) for metric in metric_names})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_frame.to_csv(args.output_dir / "com_braintf_cc200_all_folds.csv", index=False)
    pd.DataFrame([summary]).to_csv(args.output_dir / "com_braintf_cc200_summary.csv", index=False)
    print("\n========== Final Result ==========")
    for metric in metric_names:
        print(f"{metric}_mean: {summary[f'{metric}_mean']:.4f}")
        print(f"{metric}_std: {summary[f'{metric}_std']:.4f}")


if __name__ == "__main__":
    main()
