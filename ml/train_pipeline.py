from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
import zipfile
import argparse
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import timm
import torch
from kaggle.api.kaggle_api_extended import KaggleApi
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import label_binarize
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

EMOTION_MAP = {
    'angry': 'angry',
    'anger': 'angry',
    'disgust': 'disgust',
    'fear': 'fear',
    'happy': 'happy',
    'neutral': 'neutral',
    'sad': 'sad',
    'surprise': 'surprise',
    'surprised': 'surprise',
}
CLASS_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
PRIMARY_DATASET = 'msambare/fer2013'
BACKUP_DATASET = 'jonathanoheix/face-expression-recognition-dataset'


@dataclass
class TrainingConfig:
    seed: int = 42
    img_size: int = 224
    epochs: int = 40
    patience: int = 10
    num_folds: int = 5
    num_trials: int = 8
    num_workers: int = 4
    gradient_clip_norm: float = 1.0
    min_delta: float = 1e-4

    architectures: tuple[str, ...] = (
        'tf_efficientnet_b3_ns',
        'vit_base_patch16_224',
        'convnext_base',
        'resnet50',
    )


@dataclass
class TrialParams:
    architecture: str
    lr: float
    weight_decay: float
    dropout: float
    batch_size: int
    label_smoothing: float


@dataclass
class DatasetBundle:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


class EmotionDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, class_to_idx: dict[str, int], transform=None) -> None:
        self.rows = rows.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows.iloc[idx]
        image_path = row['path']
        label_name = row['label']
        label = self.class_to_idx[label_name]

        image = Image.open(image_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_gpu_or_fail() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError('GPU is mandatory. CUDA GPU not detected. Training aborted.')
    device = torch.device('cuda')
    print(f'[GPU] Using: {torch.cuda.get_device_name(0)}')
    return device


def ensure_kaggle_credentials(project_root: Path) -> None:
    kaggle_json = project_root / 'kaggle.json'
    if not kaggle_json.exists():
        raise FileNotFoundError('kaggle.json not found in project root.')

    # Use project-scoped kaggle.json to avoid OS-level permission issues.
    os.environ['KAGGLE_CONFIG_DIR'] = str(project_root)


def initialize_kaggle_api() -> KaggleApi:
    api = KaggleApi()
    api.authenticate()
    return api


def verify_dataset_exists(api: KaggleApi, dataset_slug: str, metadata_dir: Path) -> bool:
    metadata_dir.mkdir(parents=True, exist_ok=True)
    try:
        api.dataset_metadata(dataset_slug, str(metadata_dir))
        return True
    except Exception:
        return False


def download_dataset(api: KaggleApi, dataset_slug: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    api.dataset_download_files(dataset_slug, path=str(output_dir), unzip=False, quiet=False)

    zips = sorted(output_dir.glob('*.zip'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not zips:
        raise FileNotFoundError(f'No zip downloaded for dataset {dataset_slug}')

    latest_zip = zips[0]
    extract_dir = output_dir / dataset_slug.replace('/', '_')
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(latest_zip, 'r') as zf:
        zf.extractall(extract_dir)

    return extract_dir


def choose_and_download_dataset(project_root: Path, api: KaggleApi) -> tuple[str, Path]:
    metadata_dir = project_root / 'ml' / 'datasets' / 'metadata'
    data_root = project_root / 'ml' / 'datasets'

    primary_ok = verify_dataset_exists(api, PRIMARY_DATASET, metadata_dir / 'primary')
    if primary_ok:
        try:
            path = download_dataset(api, PRIMARY_DATASET, data_root)
            return PRIMARY_DATASET, path
        except Exception as exc:
            print(f'[DATA] Primary download failed: {exc}')

    backup_ok = verify_dataset_exists(api, BACKUP_DATASET, metadata_dir / 'backup')
    if not backup_ok:
        raise RuntimeError('Both primary and backup datasets are unavailable on Kaggle.')

    path = download_dataset(api, BACKUP_DATASET, data_root)
    return BACKUP_DATASET, path


def normalize_label(raw: str) -> str | None:
    key = raw.strip().lower()
    return EMOTION_MAP.get(key)


def infer_split(parts: list[str]) -> str | None:
    for item in parts:
        token = item.lower()
        if token in {'train', 'training'}:
            return 'train'
        if token in {'val', 'valid', 'validation'}:
            return 'val'
        if token in {'test', 'testing'}:
            return 'test'
    return None


def collect_image_rows(dataset_dir: Path) -> list[dict[str, Any]]:
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    rows: list[dict[str, Any]] = []

    for path in dataset_dir.rglob('*'):
        if not path.is_file() or path.suffix.lower() not in image_exts:
            continue

        parts = [p for p in path.parts]
        split_hint = infer_split(parts)

        label = None
        for part in reversed(parts):
            mapped = normalize_label(part)
            if mapped is not None:
                label = mapped
                break

        if label is None:
            continue

        rows.append(
            {
                'path': str(path.resolve()),
                'label': label,
                'split_hint': split_hint,
            }
        )

    return rows


def is_valid_image(path: str) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def clean_corrupted(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    removed = 0
    for row in tqdm(rows, desc='Validating images'):
        if is_valid_image(row['path']):
            cleaned.append(row)
        else:
            removed += 1
    print(f'[DATA] Removed corrupted images: {removed}')
    return cleaned


def split_dataset(rows: list[dict[str, Any]], seed: int) -> DatasetBundle:
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError('No valid images found after cleaning.')

    if set(frame['split_hint'].dropna().unique()).intersection({'train', 'test'}):
        train_df = frame[frame['split_hint'] == 'train'].copy()
        val_df = frame[frame['split_hint'] == 'val'].copy()
        test_df = frame[frame['split_hint'] == 'test'].copy()

        if val_df.empty:
            train_df, val_df = train_test_split(
                train_df,
                test_size=0.15,
                stratify=train_df['label'],
                random_state=seed,
            )
    else:
        train_val, test_df = train_test_split(
            frame,
            test_size=0.15,
            stratify=frame['label'],
            random_state=seed,
        )
        train_df, val_df = train_test_split(
            train_val,
            test_size=0.15,
            stratify=train_val['label'],
            random_state=seed,
        )

    return DatasetBundle(train=train_df.reset_index(drop=True), val=val_df.reset_index(drop=True), test=test_df.reset_index(drop=True))


def balance_train_rows(train_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    counts = train_df['label'].value_counts()
    max_count = int(counts.max())

    balanced_parts = []
    for label, count in counts.items():
        class_rows = train_df[train_df['label'] == label]
        if count < max_count:
            sample_indices = rng.choice(class_rows.index.to_numpy(), size=max_count - count, replace=True)
            sampled_rows = class_rows.loc[sample_indices].copy()
            sampled_rows['oversampled'] = True
            class_rows = pd.concat([class_rows, sampled_rows], ignore_index=True)
        else:
            class_rows = class_rows.copy()
        class_rows['oversampled'] = class_rows.get('oversampled', False)
        balanced_parts.append(class_rows)

    balanced = pd.concat(balanced_parts, ignore_index=True)
    balanced = balanced.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return balanced


def save_manifests(bundle: DatasetBundle, manifest_dir: Path) -> None:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    bundle.train.to_csv(manifest_dir / 'train.csv', index=False)
    bundle.val.to_csv(manifest_dir / 'val.csv', index=False)
    bundle.test.to_csv(manifest_dir / 'test.csv', index=False)


def get_transforms(img_size: int):
    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, eval_transform


def create_model(architecture: str, num_classes: int, dropout: float) -> nn.Module:
    model = timm.create_model(
        architecture,
        pretrained=True,
        num_classes=num_classes,
        drop_rate=dropout,
    )
    return model


def weighted_sampler(labels: Iterable[str], class_to_idx: dict[str, int]) -> WeightedRandomSampler:
    label_indices = [class_to_idx[label] for label in labels]
    class_count = np.bincount(label_indices, minlength=len(class_to_idx))
    class_count = np.maximum(class_count, 1)
    weights_per_class = 1.0 / class_count
    sample_weights = [weights_per_class[idx] for idx in label_indices]
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    losses = []
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast(enabled=True):
                logits = model(images)
                loss = criterion(logits, targets)

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            losses.append(loss.item())
            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())

    return (
        float(np.mean(losses)) if losses else 0.0,
        np.concatenate(all_preds),
        np.concatenate(all_targets),
        np.concatenate(all_probs),
    )


def train_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    class_to_idx: dict[str, int],
    params: TrialParams,
    config: TrainingConfig,
    device: torch.device,
) -> tuple[float, dict[str, list[float]], dict[str, Any]]:
    train_t, eval_t = get_transforms(config.img_size)

    train_ds = EmotionDataset(train_df, class_to_idx, transform=train_t)
    val_ds = EmotionDataset(val_df, class_to_idx, transform=eval_t)

    sampler = weighted_sampler(train_df['label'].tolist(), class_to_idx)
    train_loader = DataLoader(
        train_ds,
        batch_size=params.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=params.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )

    model = create_model(params.architecture, len(class_to_idx), params.dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=params.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    scaler = GradScaler(enabled=True)

    best_f1 = -1.0
    best_state = None
    patience_counter = 0

    logs = {'train_loss': [], 'val_loss': [], 'val_f1': [], 'val_acc': []}

    for epoch in range(config.epochs):
        model.train()
        epoch_losses = []

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=True):
                logits = model(images)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            epoch_losses.append(loss.item())

        scheduler.step()

        train_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        val_loss, val_preds, val_targets, _ = evaluate_model(model, val_loader, criterion, device)
        val_f1 = f1_score(val_targets, val_preds, average='macro')
        val_acc = accuracy_score(val_targets, val_preds)

        logs['train_loss'].append(train_loss)
        logs['val_loss'].append(val_loss)
        logs['val_f1'].append(float(val_f1))
        logs['val_acc'].append(float(val_acc))

        if val_f1 > best_f1 + config.min_delta:
            best_f1 = float(val_f1)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= config.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    final_loss, final_preds, final_targets, final_probs = evaluate_model(model, val_loader, criterion, device)
    metrics = {
        'accuracy': float(accuracy_score(final_targets, final_preds)),
        'precision': float(precision_score(final_targets, final_preds, average='macro', zero_division=0)),
        'recall': float(recall_score(final_targets, final_preds, average='macro', zero_division=0)),
        'f1': float(f1_score(final_targets, final_preds, average='macro', zero_division=0)),
        'loss': float(final_loss),
        'targets': final_targets.tolist(),
        'preds': final_preds.tolist(),
        'probs': final_probs.tolist(),
    }

    del model
    torch.cuda.empty_cache()

    return metrics['f1'], logs, metrics


def optuna_search(
    dev_df: pd.DataFrame,
    class_to_idx: dict[str, int],
    config: TrainingConfig,
    device: torch.device,
) -> tuple[TrialParams, dict[str, Any], list[dict[str, Any]]]:
    labels = dev_df['label'].values
    indices = np.arange(len(dev_df))

    study = optuna.create_study(direction='maximize')
    all_trial_summaries: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = TrialParams(
            architecture=trial.suggest_categorical('architecture', list(config.architectures)),
            lr=trial.suggest_float('lr', 1e-5, 5e-4, log=True),
            weight_decay=trial.suggest_float('weight_decay', 1e-6, 5e-3, log=True),
            dropout=trial.suggest_float('dropout', 0.1, 0.5),
            batch_size=trial.suggest_categorical('batch_size', [16, 24, 32]),
            label_smoothing=trial.suggest_float('label_smoothing', 0.05, 0.2),
        )

        skf = StratifiedKFold(n_splits=config.num_folds, shuffle=True, random_state=config.seed)
        fold_scores = []
        fold_metrics = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(indices, labels), start=1):
            train_fold_df = dev_df.iloc[train_idx].reset_index(drop=True)
            val_fold_df = dev_df.iloc[val_idx].reset_index(drop=True)

            score, _, metrics = train_fold(
                train_df=train_fold_df,
                val_df=val_fold_df,
                class_to_idx=class_to_idx,
                params=params,
                config=config,
                device=device,
            )
            fold_scores.append(score)
            fold_metrics.append({'fold': fold_idx, 'f1': score, 'accuracy': metrics['accuracy']})

        mean_score = float(np.mean(fold_scores))
        trial.set_user_attr('params', asdict(params))
        trial.set_user_attr('fold_metrics', fold_metrics)

        all_trial_summaries.append(
            {
                'trial_number': trial.number,
                'params': asdict(params),
                'fold_metrics': fold_metrics,
                'mean_f1': mean_score,
            }
        )
        return mean_score

    study.optimize(objective, n_trials=config.num_trials)

    best = study.best_trial
    best_params = TrialParams(**best.user_attrs['params'])
    best_summary = {
        'best_value': best.value,
        'best_trial_number': best.number,
        'best_params': best.user_attrs['params'],
        'best_fold_metrics': best.user_attrs.get('fold_metrics', []),
    }
    return best_params, best_summary, all_trial_summaries


def final_train_and_evaluate(
    bundle: DatasetBundle,
    class_to_idx: dict[str, int],
    params: TrialParams,
    config: TrainingConfig,
    device: torch.device,
    artifact_dir: Path,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    train_t, eval_t = get_transforms(config.img_size)

    train_ds = EmotionDataset(bundle.train, class_to_idx, transform=train_t)
    val_ds = EmotionDataset(bundle.val, class_to_idx, transform=eval_t)
    test_ds = EmotionDataset(bundle.test, class_to_idx, transform=eval_t)

    sampler = weighted_sampler(bundle.train['label'].tolist(), class_to_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=params.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=params.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=params.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )

    model = create_model(params.architecture, len(class_to_idx), params.dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=params.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    scaler = GradScaler(enabled=True)

    best_state = None
    best_f1 = -1.0
    patience_counter = 0

    history = {'train_loss': [], 'val_loss': [], 'val_f1': [], 'val_acc': []}

    for epoch in range(config.epochs):
        model.train()
        train_losses = []

        loop = tqdm(train_loader, desc=f'Final Train Epoch {epoch + 1}/{config.epochs}', leave=False)
        for images, targets in loop:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=True):
                logits = model(images)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(loss.item())
            loop.set_postfix(loss=float(np.mean(train_losses)))

        scheduler.step()

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        val_loss, val_preds, val_targets, _ = evaluate_model(model, val_loader, criterion, device)
        val_f1 = f1_score(val_targets, val_preds, average='macro')
        val_acc = accuracy_score(val_targets, val_preds)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(float(val_loss))
        history['val_f1'].append(float(val_f1))
        history['val_acc'].append(float(val_acc))

        if val_f1 > best_f1 + config.min_delta:
            best_f1 = float(val_f1)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= config.patience:
            print(f'[TRAIN] Early stopping at epoch {epoch + 1}')
            break

    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    test_loss, test_preds, test_targets, test_probs = evaluate_model(model, test_loader, criterion, device)

    precision = precision_score(test_targets, test_preds, average='macro', zero_division=0)
    recall = recall_score(test_targets, test_preds, average='macro', zero_division=0)
    f1 = f1_score(test_targets, test_preds, average='macro', zero_division=0)
    accuracy = accuracy_score(test_targets, test_preds)

    y_true_bin = label_binarize(test_targets, classes=list(range(len(class_to_idx))))
    roc_auc = roc_auc_score(y_true_bin, test_probs, average='macro', multi_class='ovr')

    cm = confusion_matrix(test_targets, test_preds)

    checkpoint = {
        'state_dict': model.state_dict(),
        'architecture': params.architecture,
        'drop_rate': params.dropout,
        'img_size': config.img_size,
        'class_names': CLASS_NAMES,
        'metrics': {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'roc_auc': float(roc_auc),
            'loss': float(test_loss),
        },
        'trained_at': datetime.now(UTC).isoformat(),
    }

    torch.save(checkpoint, artifact_dir / 'best_model.pt')

    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'roc_auc': float(roc_auc),
        'loss': float(test_loss),
        'confusion_matrix': cm.tolist(),
        'class_names': CLASS_NAMES,
        'test_targets': test_targets.tolist(),
        'test_predictions': test_preds.tolist(),
        'test_probabilities': test_probs.tolist(),
    }

    _save_graphs(history, metrics, y_true_bin, np.array(test_probs), artifact_dir)

    return metrics, history


def _save_graphs(
    history: dict[str, list[float]],
    metrics: dict[str, Any],
    y_true_bin: np.ndarray,
    probs: np.ndarray,
    artifact_dir: Path,
) -> None:
    graph_dir = artifact_dir / 'graphs'
    graph_dir.mkdir(parents=True, exist_ok=True)

    # Loss and F1 history
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(history['train_loss'], label='train_loss')
    ax[0].plot(history['val_loss'], label='val_loss')
    ax[0].set_title('Loss Curve')
    ax[0].set_xlabel('Epoch')
    ax[0].set_ylabel('Loss')
    ax[0].legend()

    ax[1].plot(history['val_f1'], label='val_f1', color='green')
    ax[1].plot(history['val_acc'], label='val_acc', color='orange')
    ax[1].set_title('Validation Metrics')
    ax[1].set_xlabel('Epoch')
    ax[1].set_ylabel('Score')
    ax[1].legend()

    plt.tight_layout()
    plt.savefig(graph_dir / 'training_curves.png', dpi=200)
    plt.close(fig)

    # Confusion matrix
    cm = np.array(metrics['confusion_matrix'])
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    plt.tight_layout()
    plt.savefig(graph_dir / 'confusion_matrix.png', dpi=200)
    plt.close(fig)

    # ROC curves
    fig, ax = plt.subplots(figsize=(9, 7))
    for idx, class_name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_true_bin[:, idx], probs[:, idx])
        ax.plot(fpr, tpr, label=class_name)
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray')
    ax.set_title('ROC Curve (One-vs-Rest)')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='lower right', fontsize=8)
    plt.tight_layout()
    plt.savefig(graph_dir / 'roc_curve.png', dpi=200)
    plt.close(fig)


def run_pipeline(config: TrainingConfig | None = None) -> None:
    project_root = Path(__file__).resolve().parents[1]
    artifact_dir = project_root / 'ml' / 'artifacts'
    manifest_dir = project_root / 'ml' / 'datasets' / 'manifests'
    logs_dir = project_root / 'ml' / 'logs'

    artifact_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    config = config or TrainingConfig()
    set_seed(config.seed)

    print('[STEP 1/9] Checking GPU')
    device = check_gpu_or_fail()

    print('[STEP 2/9] Initializing Kaggle credentials')
    ensure_kaggle_credentials(project_root)

    print('[STEP 3/9] Verifying dataset availability')
    api = initialize_kaggle_api()

    print('[STEP 4/9] Downloading dataset with fallback')
    selected_dataset, dataset_path = choose_and_download_dataset(project_root, api)
    print(f'[DATA] Selected dataset: {selected_dataset}')

    print('[STEP 5/9] Preprocessing and balancing dataset')
    rows = collect_image_rows(dataset_path)
    rows = clean_corrupted(rows)
    bundle = split_dataset(rows, seed=config.seed)
    bundle.train = balance_train_rows(bundle.train, seed=config.seed)
    save_manifests(bundle, manifest_dir)

    class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    print('[STEP 6/9] Hyperparameter + architecture search with K-Fold CV')
    dev_df = pd.concat([bundle.train, bundle.val], ignore_index=True)
    best_params, best_summary, trials = optuna_search(dev_df, class_to_idx, config, device)

    print('[STEP 7/9] Final validation/test training run')
    metrics, history = final_train_and_evaluate(bundle, class_to_idx, best_params, config, device, artifact_dir)

    print('[STEP 8/9] Saving artifacts')
    with open(artifact_dir / 'metrics.json', 'w', encoding='utf-8') as f:
        json.dump(
            {
                'dataset': selected_dataset,
                'best_hyperparameters': asdict(best_params),
                'search_summary': best_summary,
                'metrics': metrics,
            },
            f,
            indent=2,
        )

    with open(artifact_dir / 'training_logs.json', 'w', encoding='utf-8') as f:
        json.dump(
            {
                'config': asdict(config),
                'best_hyperparameters': asdict(best_params),
                'optuna_trials': trials,
                'history': history,
                'completed_at': datetime.now(UTC).isoformat(),
            },
            f,
            indent=2,
        )

    backend_model_path = project_root / 'backend' / 'models' / 'best_model.pt'
    shutil.copy2(artifact_dir / 'best_model.pt', backend_model_path)

    print('[STEP 9/9] Training complete')
    metric_summary = {key: metrics[key] for key in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'loss']}
    print(json.dumps({'metrics': metric_summary, 'best_params': asdict(best_params)}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train emotion recognition model with transfer learning + CV')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--num-folds', type=int, default=5)
    parser.add_argument('--num-trials', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--img-size', type=int, default=224)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    cfg = TrainingConfig(
        epochs=args.epochs,
        patience=args.patience,
        num_folds=args.num_folds,
        num_trials=args.num_trials,
        num_workers=args.num_workers,
        img_size=args.img_size,
    )
    try:
        run_pipeline(cfg)
    except Exception as exc:
        print(f'[ERROR] {exc}')
        sys.exit(1)
