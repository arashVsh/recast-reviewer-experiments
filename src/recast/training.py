from __future__ import annotations

import math
import time
from itertools import islice
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional
from tqdm.auto import tqdm

from .attacks import classifier_pgd, detector_aware_pgd, generate_attack, stress_test
from .backbones import FeatureBackbone, freeze
from .detector import SourceDetector, TransferDetector, detector_trainable
from .metrics import balanced_accuracy_threshold, low_fpr_metrics, roc_auc
from .utils import atomic_json, atomic_torch_save, capture_rng, restore_rng


def _component_state(detector: nn.Module) -> dict[str, Any]:
    if isinstance(detector, TransferDetector):
        return detector.adaptable_state_dict()
    if isinstance(detector, SourceDetector):
        return {
            key: value
            for key, value in detector.state_dict().items()
            if not key.startswith("backbone.")
        }
    raise TypeError(type(detector))


def load_detector_components(detector: nn.Module, state: dict[str, Any]) -> None:
    if isinstance(detector, TransferDetector):
        detector.load_adaptable_state_dict(state)
        return
    if isinstance(detector, SourceDetector):
        missing, unexpected = detector.load_state_dict(state, strict=False)
        if unexpected or any(not key.startswith("backbone.") for key in missing):
            raise RuntimeError(
                f"Invalid detector checkpoint; missing={missing}, unexpected={unexpected}"
            )
        return
    raise TypeError(type(detector))


def train_classifier(
    model: FeatureBackbone,
    train_loader,
    validation_loader,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    device: str,
    best_path: Path,
    last_path: Path,
    progress_label: str | None = None,
    max_batches_per_epoch: int = 0,
    max_validation_examples: int = 0,
) -> None:
    complete_path = best_path.parent / "complete.json"
    if best_path.exists() and complete_path.exists():
        return
    model.to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        learning_rate,
        momentum=0.9,
        weight_decay=weight_decay,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    start_epoch = 0
    best_accuracy = -math.inf
    if last_path.exists():
        payload = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        start_epoch = int(payload["epoch"]) + 1
        best_accuracy = float(payload["best_accuracy"])
        restore_rng(payload["rng"], train_loader)

    epoch_progress = tqdm(
        range(start_epoch, epochs),
        desc=progress_label or "Classifier",
        unit="epoch",
        leave=False,
        disable=progress_label is None,
    )
    for epoch in epoch_progress:
        model.train()
        batch_total = len(train_loader)
        if max_batches_per_epoch:
            batch_total = min(batch_total, max_batches_per_epoch)
        batch_source = (
            islice(train_loader, batch_total) if max_batches_per_epoch else train_loader
        )
        batches = tqdm(
            batch_source,
            total=batch_total,
            desc=f"{progress_label or 'Classifier'} epoch {epoch + 1}/{epochs}",
            unit="batch",
            leave=False,
            disable=progress_label is None,
        )
        for batch_index, (images, labels) in enumerate(batches, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = functional.cross_entropy(model(images), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss; checkpoint was not advanced")
            loss.backward()
            optimizer.step()
            if batch_index == 1 or batch_index % 20 == 0:
                batches.set_postfix(loss=f"{loss.item():.4f}", refresh=False)
        scheduler.step()
        accuracy = classifier_accuracy(
            model, validation_loader, device, max_examples=max_validation_examples
        )
        epoch_progress.set_postfix(val_acc=f"{accuracy:.4f}", refresh=True)
        payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_accuracy": max(best_accuracy, accuracy),
            "rng": capture_rng(train_loader),
        }
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            atomic_torch_save(
                best_path,
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "validation_accuracy": accuracy,
                },
            )
        atomic_torch_save(last_path, payload)
    if not best_path.exists():
        raise RuntimeError(
            f"Classifier training did not produce a best checkpoint: {best_path}"
        )
    atomic_json(complete_path, {"status": "complete", "epochs": epochs})


@torch.no_grad()
def classifier_accuracy(
    model: nn.Module, loader, device: str, max_examples: int = 0
) -> float:
    model.eval()
    correct = 0
    total = 0
    total_batches = len(loader)
    if max_examples:
        total_batches = min(
            total_batches, math.ceil(max_examples / max(int(loader.batch_size or 1), 1))
        )
    batch_source = islice(loader, total_batches) if max_examples else loader
    for images, labels in batch_source:
        if max_examples:
            remaining = max_examples - total
            images, labels = images[:remaining], labels[:remaining]
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite classifier logits")
        correct += int((logits.argmax(dim=1) == labels).sum())
        total += labels.numel()
    if total == 0:
        raise ValueError("Classifier evaluation loader is empty")
    return correct / total


def _weak_augment(images: torch.Tensor, mean, std, horizontal_flip: bool = True) -> torch.Tensor:
    """Independent padded crops and optional flips in pixel space (Sections 3.2/4.1)."""
    mean_tensor = torch.tensor(mean, device=images.device, dtype=images.dtype).view(
        1, -1, 1, 1
    )
    std_tensor = torch.tensor(std, device=images.device, dtype=images.dtype).view(
        1, -1, 1, 1
    )
    pixels = (images * std_tensor + mean_tensor).clamp(0, 1)
    padded = functional.pad(pixels, (4, 4, 4, 4))
    height, width = images.shape[-2:]
    crops = []
    for index in range(len(images)):
        top, left = torch.randint(0, 9, (2,)).tolist()
        crop = padded[index, :, top:top + height, left:left + width]
        if horizontal_flip and torch.rand(()) < 0.5:
            crop = crop.flip(-1)
        crops.append(crop)
    return (torch.stack(crops) - mean_tensor) / std_tensor


def _detector_loss(
    clean, augmented, adversarial, settings: dict[str, Any]
) -> torch.Tensor:
    logits = torch.cat([clean.logit, adversarial.logit])
    labels = torch.cat(
        [torch.zeros_like(clean.logit), torch.ones_like(adversarial.logit)]
    )
    detection = functional.binary_cross_entropy_with_logits(logits, labels)
    positive_distance = (
        (clean.representation - augmented.representation).square().sum(dim=1).mean()
    )
    negative_distance = torch.linalg.vector_norm(
        clean.representation - adversarial.representation, dim=1
    )
    contrastive = (
        positive_distance
        + functional.relu(float(settings["contrastive_margin"]) - negative_distance)
        .square()
        .mean()
    )
    energy = functional.relu(
        float(settings["energy_margin"]) - (adversarial.energy - clean.energy)
    ).mean()
    return (
        detection
        + float(settings["contrastive_weight"]) * contrastive
        + float(settings["energy_weight"])
        * energy
    )


def _adaptive_settings(detector, settings: dict[str, Any]) -> dict[str, Any] | None:
    adaptive = settings.get("adaptive", {})
    if not adaptive.get("enabled", False) or not isinstance(detector, TransferDetector):
        return None
    if detector.variant not in adaptive.get("variants", ["recast"]):
        return None
    return adaptive


def _transfer_baseline_loss(detector, clean, adversarial, clean_output, adv_output, settings):
    variant = getattr(detector, "variant", "")
    if variant not in {"distill", "feature_align", "coral"}:
        return 0.0
    if variant == "distill":
        temperature = float(settings.get("distill_temperature", 2.0))
        student_logits = torch.cat((clean_output.logit, adv_output.logit))
        with torch.no_grad():
            teacher_logits = torch.cat((
                detector.source_detector(clean).logit, detector.source_detector(adversarial).logit,
            ))
        return float(settings.get("distill_weight", 1.0)) * temperature**2 * (
            functional.binary_cross_entropy_with_logits(
                student_logits / temperature, (teacher_logits / temperature).sigmoid(),
            )
        )
    losses = []
    for inputs in (clean, adversarial):
        target = detector.target_nodes(inputs)
        with torch.no_grad():
            source = detector.source_detector.nodes(inputs)
        if variant == "feature_align":
            losses.append(functional.mse_loss(target, source))
        else:
            n = len(inputs)
            source, target = source.transpose(0, 1), target.transpose(0, 1)
            source = source - source.mean(dim=1, keepdim=True)
            target = target - target.mean(dim=1, keepdim=True)
            difference = (target.transpose(1, 2) @ target - source.transpose(1, 2) @ source)
            losses.append(0.25 * (difference / max(1, n - 1)).square().mean())
    weight = settings.get("coral_weight", 10.0) if variant == "coral" else settings.get("alignment_weight", 1.0)
    return float(weight) * sum(losses) / len(losses)


def train_detector(
    detector: nn.Module,
    classifier: FeatureBackbone,
    train_loader,
    validation_loader,
    mean,
    std,
    epochs: int,
    training_settings: dict[str, Any],
    attack_settings: dict[str, Any],
    device: str,
    best_path: Path,
    last_path: Path,
    progress_label: str | None = None,
    max_batches_per_epoch: int = 0,
    max_validation_examples: int = 0,
    validation_interval: int = 1,
    horizontal_flip: bool = True,
) -> None:
    complete_path = best_path.parent / "complete.json"
    if best_path.exists() and complete_path.exists():
        return
    detector.to(device)
    freeze(classifier.to(device))
    if isinstance(detector, TransferDetector):
        parameters = list(detector.adaptable_parameters())
    else:
        parameters = [
            parameter for parameter in detector.parameters() if parameter.requires_grad
        ]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(training_settings["detector_lr"]),
        weight_decay=float(training_settings["detector_weight_decay"]),
    )
    start_epoch = 0
    best_auc = -math.inf
    elapsed_seconds = 0.0
    presentations = updates = 0
    adaptive = _adaptive_settings(detector, training_settings)
    warmup_epochs = (
        math.ceil(epochs * float(adaptive["warmup_fraction"])) if adaptive else epochs
    )
    if last_path.exists():
        payload = torch.load(last_path, map_location=device, weights_only=False)
        load_detector_components(detector, payload["detector"])
        optimizer.load_state_dict(payload["optimizer"])
        start_epoch = int(payload["epoch"]) + 1
        best_auc = float(payload["best_auc"])
        elapsed_seconds = payload["elapsed_seconds"]
        presentations, updates = payload["presentations"], payload["updates"]
        restore_rng(payload["rng"], train_loader)

    epoch_progress = tqdm(
        range(start_epoch, epochs),
        desc=progress_label or "Detector",
        unit="epoch",
        leave=False,
        disable=progress_label is None,
    )
    for epoch in epoch_progress:
        started = time.perf_counter()
        detector_trainable(detector)
        adaptive_batches = 0
        batch_total = len(train_loader)
        if max_batches_per_epoch:
            batch_total = min(batch_total, max_batches_per_epoch)
        batch_source = (
            islice(train_loader, batch_total) if max_batches_per_epoch else train_loader
        )
        batches = tqdm(
            batch_source,
            total=batch_total,
            desc=f"{progress_label or 'Detector'} epoch {epoch + 1}/{epochs}",
            unit="batch",
            leave=False,
            disable=progress_label is None,
        )
        for batch_index, (images, labels) in enumerate(batches, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            use_adaptive = (
                adaptive is not None
                and epoch >= warmup_epochs
                and torch.rand(()).item() < float(adaptive["probability"])
            )
            if use_adaptive:
                weights = adaptive["detector_weights"]
                detector_weight = float(
                    weights[int(torch.randint(len(weights), ()).item())]
                )
                detector.eval()
                adversarial = detector_aware_pgd(
                    images,
                    labels,
                    classifier,
                    detector,
                    mean,
                    std,
                    attack_settings,
                    steps=int(attack_settings["train_steps"]),
                    detector_weight=detector_weight,
                )
                detector_trainable(detector)
                adaptive_batches += 1
            else:
                adversarial = classifier_pgd(
                    images,
                    labels,
                    classifier,
                    mean,
                    std,
                    attack_settings,
                    steps=int(attack_settings["train_steps"]),
                )
            augmented = _weak_augment(images, mean, std, horizontal_flip)
            optimizer.zero_grad(set_to_none=True)
            clean_output = detector(images)
            augmented_output = detector(augmented)
            adversarial_output = detector(adversarial)
            loss = _detector_loss(
                clean_output, augmented_output, adversarial_output, training_settings
            )
            loss = loss + _transfer_baseline_loss(
                detector, images, adversarial, clean_output, adversarial_output, training_settings
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss; checkpoint was not advanced")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, float(training_settings["gradient_clip"]), error_if_nonfinite=True
            )
            optimizer.step()
            presentations += len(images)
            updates += 1
            if batch_index == 1 or batch_index % 20 == 0:
                batches.set_postfix(
                    loss=f"{loss.item():.4f}", adaptive=adaptive_batches, refresh=False
                )

        should_validate = (epoch + 1) % max(validation_interval, 1) == 0 or (
            epoch + 1 == epochs
        )
        validation_auc = None
        validation_threshold = 0.0
        if should_validate:
            validation_auc, validation_threshold = _validate_detector_statistics(
                detector,
                classifier,
                validation_loader,
                mean,
                std,
                attack_settings,
                device,
                progress_label=(
                    f"{progress_label} validation" if progress_label else None
                ),
                max_examples=max_validation_examples,
                detector_aware=bool(
                    adaptive and adaptive.get("adaptive_validation", True)
                ),
                detector_weight=float(
                    adaptive.get("validation_detector_weight", 1.0)
                    if adaptive else 1.0
                ),
            )
            epoch_progress.set_postfix(val_auc=f"{validation_auc:.4f}", refresh=True)
        elapsed_seconds += time.perf_counter() - started
        payload = {
            "epoch": epoch,
            "detector": _component_state(detector),
            "optimizer": optimizer.state_dict(),
            "best_auc": (
                best_auc if validation_auc is None else max(best_auc, validation_auc)
            ),
            "rng": capture_rng(train_loader),
            "elapsed_seconds": elapsed_seconds,
            "presentations": presentations,
            "updates": updates,
        }
        if validation_auc is not None and validation_auc > best_auc:
            best_auc = validation_auc
            atomic_torch_save(
                best_path,
                {
                    "epoch": epoch,
                    "detector": _component_state(detector),
                    "validation_roc_auc": validation_auc,
                    "detection_threshold": validation_threshold,
                    "validation_attack": (
                        "detector_aware_pgd"
                        if adaptive and adaptive.get("adaptive_validation", True)
                        else "classifier_pgd"
                    ),
                },
            )
        atomic_torch_save(last_path, payload)
    if not best_path.exists():
        raise RuntimeError(
            f"Detector training did not produce a best checkpoint: {best_path}"
        )
    selected = torch.load(best_path, map_location="cpu", weights_only=False)
    atomic_json(complete_path, {
        "status": "complete", "epochs": epochs, "best_epoch": int(selected["epoch"]) + 1,
        "best_validation_auc": float(selected["validation_roc_auc"]),
        "elapsed_seconds": elapsed_seconds, "presentations": presentations, "updates": updates,
    })


def validate_detector(
    detector,
    classifier,
    loader,
    mean,
    std,
    attack_settings,
    device,
    progress_label: str | None = None,
    max_examples: int = 0,
) -> float:
    return _validate_detector_statistics(
        detector,
        classifier,
        loader,
        mean,
        std,
        attack_settings,
        device,
        progress_label=progress_label,
        max_examples=max_examples,
    )[0]


def _validate_detector_statistics(
    detector,
    classifier,
    loader,
    mean,
    std,
    attack_settings,
    device,
    progress_label: str | None = None,
    max_examples: int = 0,
    detector_aware: bool = False,
    detector_weight: float = 1.0,
) -> tuple[float, float]:
    detector.eval()
    classifier.eval()
    scores: list[float] = []
    labels_out: list[int] = []
    total_batches = len(loader)
    if max_examples:
        total_batches = min(
            total_batches, math.ceil(max_examples / max(int(loader.batch_size or 1), 1))
        )
    batch_source = islice(loader, total_batches) if max_examples else loader
    examples = 0
    batches = tqdm(
        batch_source,
        total=total_batches,
        desc=progress_label or "Validation",
        unit="batch",
        leave=False,
        disable=progress_label is None,
    )
    for images, labels in batches:
        if max_examples:
            remaining = max_examples - examples
            images, labels = images[:remaining], labels[:remaining]
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if detector_aware:
            adversarial = detector_aware_pgd(
                images,
                labels,
                classifier,
                detector,
                mean,
                std,
                attack_settings,
                steps=int(attack_settings["validation_steps"]),
                detector_weight=detector_weight,
            )
        else:
            adversarial = classifier_pgd(
                images,
                labels,
                classifier,
                mean,
                std,
                attack_settings,
                steps=int(attack_settings["validation_steps"]),
            )
        with torch.no_grad():
            clean_scores = detector(images).logit
            adversarial_scores = detector(adversarial).logit
        scores.extend(clean_scores.cpu().tolist())
        scores.extend(adversarial_scores.cpu().tolist())
        labels_out.extend([0] * len(images))
        labels_out.extend([1] * len(images))
        examples += len(images)
    threshold, _ = balanced_accuracy_threshold(labels_out, scores)
    return roc_auc(labels_out, scores), threshold


def evaluate_detector(
    detector,
    classifier,
    loader,
    attack_name: str,
    mean,
    std,
    attack_settings: dict[str, Any],
    device: str,
    max_examples: int = 0,
    progress_label: str | None = None,
    submitted_prefix: int = 0,
) -> dict[str, Any]:
    detector.eval()
    classifier.eval()

    scores: list[float] = []
    detection_labels: list[int] = []
    clean_classifier_correct = 0
    adversarial_classifier_correct = 0
    detection_correct = 0
    calibrated_detection_correct = 0
    detection_threshold = float(getattr(detector, "detection_threshold", 0.0))
    clean_pool, perturbed_pool = [], []
    prefix = None
    eligible = successes = 0
    perturbation = 0.0
    convergence = {}
    examples = 0
    total_batches = len(loader)
    if max_examples:
        total_batches = min(
            total_batches, math.ceil(max_examples / max(int(loader.batch_size or 1), 1))
        )
    batch_source = islice(loader, total_batches) if max_examples else loader
    batches = tqdm(
        batch_source,
        total=total_batches,
        desc=progress_label or f"Evaluate {attack_name}",
        unit="batch",
        leave=False,
        disable=progress_label is None,
    )
    for images, labels in batches:
        if max_examples and examples >= max_examples:
            break
        if max_examples:
            remaining = max_examples - examples
            images, labels = images[:remaining], labels[:remaining]
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if attack_name.startswith("pgd_stress_"):
            adversarial, diagnostics = stress_test(
                attack_name, images, labels, classifier, detector, mean, std, attack_settings
            )
        else:
            diagnostics = {}
            adversarial = generate_attack(
                attack_name, images, labels, classifier, detector, mean, std, attack_settings
            )
        with torch.no_grad():
            clean_logits = classifier(images)
            adversarial_logits = classifier(adversarial)
            if not (torch.isfinite(clean_logits).all() and torch.isfinite(adversarial_logits).all()):
                raise FloatingPointError("Non-finite classifier logits")
            clean_scores = detector(images).logit
            adversarial_scores = detector(adversarial).logit
        batch_size = labels.numel()
        initially_correct = clean_logits.argmax(1) == labels
        clean_classifier_correct += int(initially_correct.sum())
        eligible += int(initially_correct.sum())
        successes += int((initially_correct & (adversarial_logits.argmax(1) != labels)
                          & (adversarial_scores < 0)).sum())
        for key, (value, missed) in diagnostics.items():
            totals = convergence.setdefault(key, [0.0, 0])
            totals[0] += float(value.sum())
            totals[1] += int((missed & initially_correct).sum())
        pixel_delta = (adversarial - images) * images.new_tensor(std)[None, :, None, None]
        perturbation = max(perturbation, float(pixel_delta.abs().max()))
        if perturbation > float(attack_settings["epsilon"]) + 1e-5:
            raise ValueError("Evaluation exceeded the pixel-space perturbation budget")
        adversarial_classifier_correct += int(
            (adversarial_logits.argmax(1) == labels).sum()
        )
        detection_correct += int((clean_scores < 0.0).sum()) + int(
            (adversarial_scores >= 0.0).sum()
        )
        calibrated_detection_correct += int(
            (clean_scores < detection_threshold).sum()
        ) + int((adversarial_scores >= detection_threshold).sum())
        scores.extend(clean_scores.cpu().tolist())
        scores.extend(adversarial_scores.cpu().tolist())
        detection_labels.extend([0] * batch_size)
        detection_labels.extend([1] * batch_size)
        clean_pool.extend(clean_scores.cpu().tolist())
        perturbed_pool.extend(adversarial_scores.cpu().tolist())
        examples += batch_size
        if submitted_prefix and examples == submitted_prefix:
            prefix = {
                "roc_auc": roc_auc(detection_labels, scores),
                "detection_accuracy": detection_correct / (2 * examples),
                "calibrated_detection_accuracy": calibrated_detection_correct / (2 * examples),
                "clean_classifier_accuracy": clean_classifier_correct / examples,
                "adversarial_classifier_accuracy": adversarial_classifier_correct / examples,
                "eval_examples": examples,
                **low_fpr_metrics(clean_pool, perturbed_pool),
            }

    return {
        "roc_auc": roc_auc(detection_labels, scores),
        "detection_accuracy": detection_correct / max(2 * examples, 1),
        "calibrated_detection_accuracy": calibrated_detection_correct
        / max(2 * examples, 1),
        "detection_threshold": detection_threshold,
        "clean_classifier_accuracy": clean_classifier_correct / max(examples, 1),
        "adversarial_classifier_accuracy": adversarial_classifier_correct
        / max(examples, 1),
        "eval_examples": examples,
        "max_pixel_linf": perturbation,
        "joint_evasion_on_clean_correct": successes / eligible if eligible else None,
        "clean_correct_count": eligible,
        "convergence": {
            key: {"objective_mean": total / examples,
                  "joint_evasion_on_clean_correct": count / eligible if eligible else None}
            for key, (total, count) in convergence.items()
        },
        "submitted_1024": prefix,
        **low_fpr_metrics(clean_pool, perturbed_pool),
    }
