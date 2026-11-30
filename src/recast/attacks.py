from __future__ import annotations

import torch
from torch.nn import functional


def _bounds(mean, std, device, dtype):
    mean_tensor = torch.tensor(mean, device=device, dtype=dtype).view(1, -1, 1, 1)
    std_tensor = torch.tensor(std, device=device, dtype=dtype).view(1, -1, 1, 1)
    lower = (0.0 - mean_tensor) / std_tensor
    upper = (1.0 - mean_tensor) / std_tensor
    return lower, upper, std_tensor


def _project(candidate, original, epsilon, lower, upper, std):
    normalized_epsilon = epsilon / std
    candidate = torch.maximum(
        torch.minimum(candidate, original + normalized_epsilon),
        original - normalized_epsilon,
    )
    return torch.maximum(torch.minimum(candidate, upper), lower)


def _classifier_objective(
    logits: torch.Tensor, labels: torch.Tensor, cw: bool
) -> torch.Tensor:
    if not cw:
        return functional.cross_entropy(logits, labels, reduction="none")
    true_logits = logits.gather(1, labels[:, None]).squeeze(1)
    masked = logits.clone()
    masked.scatter_(1, labels[:, None], -torch.inf)
    return masked.max(dim=1).values - true_logits


def _objective(
    candidate: torch.Tensor,
    labels: torch.Tensor,
    classifier,
    detector,
    classifier_weight: float,
    detector_weight: float,
    cw: bool = False,
) -> torch.Tensor:
    classifier_loss = _classifier_objective(classifier(candidate), labels, cw)
    if detector is None or detector_weight == 0:
        return classifier_weight * classifier_loss
    detector_logits = detector(candidate).logit
    clean_targets = torch.zeros_like(detector_logits)
    evasion_penalty = functional.binary_cross_entropy_with_logits(
        detector_logits, clean_targets, reduction="none"
    )
    return classifier_weight * classifier_loss - detector_weight * evasion_penalty


def projected_attack(
    images: torch.Tensor,
    labels: torch.Tensor,
    classifier,
    detector,
    mean,
    std,
    epsilon: float,
    step_size: float,
    steps: int,
    classifier_weight: float = 1.0,
    detector_weight: float = 1.0,
    random_start: bool = True,
    cw: bool = False,
    checkpoints: dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:
    lower, upper, std_tensor = _bounds(mean, std, images.device, images.dtype)
    if random_start:
        noise = torch.empty_like(images).uniform_(-1.0, 1.0) * (epsilon / std_tensor)
        candidate = _project(images + noise, images, epsilon, lower, upper, std_tensor)
    else:
        candidate = images.clone()

    normalized_step = step_size / std_tensor
    best = candidate.detach().clone()
    with torch.no_grad():
        best_loss = _objective(best, labels, classifier, detector,
                               classifier_weight, detector_weight, cw)
    for step_index in range(1, steps + 1):
        candidate = candidate.detach().requires_grad_(True)
        loss = _objective(
            candidate,
            labels,
            classifier,
            detector,
            classifier_weight,
            detector_weight,
            cw,
        ).sum()
        gradient = torch.autograd.grad(loss, candidate, only_inputs=True)[0]
        candidate = candidate.detach() + normalized_step * gradient.sign()
        candidate = _project(candidate, images, epsilon, lower, upper, std_tensor)
        with torch.no_grad():
            current_loss = _objective(candidate, labels, classifier, detector,
                                      classifier_weight, detector_weight, cw)
            improved = current_loss > best_loss
            best[improved] = candidate[improved]
            best_loss = torch.maximum(best_loss, current_loss)
            if checkpoints is not None and step_index in checkpoints:
                checkpoints[step_index] = best.clone()
    # Preserve the definition of single-step FGSM; iterative attacks retain
    # each example's strongest visited point under the configured objective.
    return (candidate if not random_start and steps == 1 else best).detach()


def stress_test(name, images, labels, classifier, detector, mean, std, settings):
    """Evaluate the existing projected benchmark over multiple budgets and starts."""
    weight = float(name.removeprefix("pgd_stress_w").replace("p", "."))
    budgets = tuple(settings["stress_steps"])
    restarts = int(settings["stress_restarts"])
    selected = {}
    diagnostic = {}
    for restart in range(1, restarts + 1):
        checkpoints = dict.fromkeys(budgets)
        projected_attack(
            images, labels, classifier, detector, mean, std,
            epsilon=float(settings["epsilon"]), step_size=float(settings["step_size"]),
            steps=max(budgets), detector_weight=weight, checkpoints=checkpoints,
        )
        with torch.no_grad():
            for steps, candidate in checkpoints.items():
                logits = classifier(candidate)
                suspicion = detector(candidate).logit
                missed = (logits.argmax(1) != labels) & (suspicion < 0)
                value = _classifier_objective(logits, labels, False) - weight * functional.softplus(suspicion)
                previous_budgets = [budget for budget in budgets if budget < steps]
                if previous_budgets:
                    earlier, earlier_value, earlier_missed = selected[max(previous_budgets)]
                    keep = (earlier_missed & ~missed) | ((earlier_missed == missed) & (earlier_value > value))
                    candidate = torch.where(keep[:, None, None, None], earlier, candidate)
                    value = torch.where(keep, earlier_value, value)
                    missed = missed | earlier_missed
                if steps in selected:
                    before, old_value, old_missed = selected[steps]
                    keep = (missed & ~old_missed) | ((missed == old_missed) & (value > old_value))
                    candidate = torch.where(keep[:, None, None, None], candidate, before)
                    value = torch.where(keep, value, old_value)
                    missed = missed | old_missed
                selected[steps] = candidate, value, missed
                diagnostic[f"steps_{steps}_starts_{restart}"] = (value, missed)
    return selected[max(budgets)][0], diagnostic


def adaptive_apgd_style(
    images: torch.Tensor,
    labels: torch.Tensor,
    classifier,
    detector,
    mean,
    std,
    epsilon: float,
    steps: int,
    classifier_weight: float,
    detector_weight: float,
) -> torch.Tensor:
    """Detector-aware APGD-style attack with per-example best tracking and step decay."""
    lower, upper, std_tensor = _bounds(mean, std, images.device, images.dtype)
    normalized_epsilon = epsilon / std_tensor
    noise = torch.empty_like(images).uniform_(-1.0, 1.0) * normalized_epsilon
    candidate = _project(images + noise, images, epsilon, lower, upper, std_tensor)
    previous = candidate.clone()
    best = candidate.clone()
    with torch.no_grad():
        best_loss = _objective(
            best, labels, classifier, detector, classifier_weight, detector_weight
        )
    step = (2.0 * normalized_epsilon).expand(images.shape[0], -1, -1, -1).clone()
    checkpoints = {
        max(1, round(steps * value)) for value in (0.22, 0.40, 0.58, 0.74, 0.86)
    }
    last_checkpoint_loss = best_loss.clone()

    for iteration in range(steps):
        candidate = candidate.detach().requires_grad_(True)
        losses = _objective(
            candidate, labels, classifier, detector, classifier_weight, detector_weight
        )
        gradient = torch.autograd.grad(losses.sum(), candidate, only_inputs=True)[0]
        proposal = candidate.detach() + step * gradient.sign()
        proposal = (
            candidate.detach()
            + 0.75 * (proposal - candidate.detach())
            + 0.25 * (candidate.detach() - previous)
        )
        previous = candidate.detach()
        candidate = _project(proposal, images, epsilon, lower, upper, std_tensor)
        with torch.no_grad():
            current_loss = _objective(
                candidate,
                labels,
                classifier,
                detector,
                classifier_weight,
                detector_weight,
            )
            improved = current_loss > best_loss
            best[improved] = candidate[improved]
            best_loss = torch.maximum(best_loss, current_loss)
            if iteration + 1 in checkpoints:
                stalled = best_loss <= last_checkpoint_loss + 1e-7
                if stalled.any():
                    step[stalled] *= 0.5
                    candidate[stalled] = best[stalled]
                    previous[stalled] = best[stalled]
                last_checkpoint_loss = best_loss.clone()
    return best.detach()


def generate_attack(
    name: str,
    images: torch.Tensor,
    labels: torch.Tensor,
    classifier,
    detector,
    mean,
    std,
    settings: dict,
) -> torch.Tensor:
    common = {
        "images": images,
        "labels": labels,
        "classifier": classifier,
        "detector": detector,
        "mean": mean,
        "std": std,
        "epsilon": float(settings["epsilon"]),
        "classifier_weight": float(settings.get("classifier_weight", 1.0)),
        "detector_weight": float(settings.get("detector_weight", 1.0)),
    }
    if name == "fgsm":
        return projected_attack(
            **common,
            step_size=float(settings["epsilon"]),
            steps=1,
            random_start=False,
        )
    if name == "pgd20":
        return projected_attack(
            **common,
            step_size=float(settings["step_size"]),
            steps=int(settings["pgd_steps"]),
        )
    if name == "cw":
        return projected_attack(
            **common,
            step_size=float(settings["step_size"]),
            steps=int(settings["cw_steps"]),
            cw=True,
        )
    if name == "apgd_style":
        return adaptive_apgd_style(
            **common, steps=int(settings["apgd_style_steps"])
        )
    raise ValueError(f"Unknown attack: {name}")


def classifier_pgd(
    images: torch.Tensor,
    labels: torch.Tensor,
    classifier,
    mean,
    std,
    settings: dict,
    steps: int,
) -> torch.Tensor:
    return projected_attack(
        images,
        labels,
        classifier,
        detector=None,
        mean=mean,
        std=std,
        epsilon=float(settings["epsilon"]),
        step_size=float(settings["step_size"]),
        steps=steps,
        classifier_weight=1.0,
        detector_weight=0.0,
    )


def detector_aware_pgd(
    images: torch.Tensor,
    labels: torch.Tensor,
    classifier,
    detector,
    mean,
    std,
    settings: dict,
    steps: int,
    detector_weight: float,
) -> torch.Tensor:
    """PGD hard negatives that jointly seek misclassification and evasion."""
    return projected_attack(
        images,
        labels,
        classifier,
        detector=detector,
        mean=mean,
        std=std,
        epsilon=float(settings["epsilon"]),
        step_size=float(settings["step_size"]),
        steps=steps,
        classifier_weight=float(settings.get("classifier_weight", 1.0)),
        detector_weight=detector_weight,
    )
