from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_DATASETS = {"cifar10", "stl10", "svhn", "food101"}
SUPPORTED_MODELS = {"resnet18", "resnet34", "mobilenet_v2", "swin_t"}
SUPPORTED_ATTACKS = {"pgd20", "fgsm", "apgd_style", "cw"}
STRESS_ATTACKS = {
    f"pgd_stress_w{weight}" for weight in ("0", "0p25", "1", "4", "16")
}
REVIEW_VARIANTS = {
    "graph_free", "fresh_graph", "distill", "feature_align", "coral",
    "scale_0p05", "scale_0p2",
}
SUPPORTED_VARIANTS = {
    "direct",
    "target_only",
    "no_rectifier",
    "no_source_reference",
    "recast",
    *REVIEW_VARIANTS,
}
ABLATION_VARIANTS = {"no_rectifier", "no_source_reference", "recast"}


@dataclass(frozen=True)
class Transfer:
    name: str
    source: str
    target: str


@dataclass(frozen=True)
class Experiment:
    dataset: str
    transfer: Transfer
    fraction: float
    variant: str
    seed: int
    attack: str

    @property
    def key(self) -> str:
        fraction = str(float(self.fraction)).removesuffix(".0")
        return "__".join(
            [
                self.dataset,
                self.transfer.name,
                f"fraction-{fraction}",
                self.variant,
                f"seed-{self.seed}",
                self.attack,
            ]
        )


@dataclass
class Config:
    source_path: Path
    raw: dict[str, Any]
    seeds: tuple[int, ...]
    datasets: tuple[str, ...]
    attacks: tuple[str, ...]
    fractions: tuple[float, ...]
    variants: tuple[str, ...]
    transfers: tuple[Transfer, ...]

    @property
    def fingerprint(self) -> str:
        # The selected seed subset controls scheduling, not the scientific
        # protocol. Excluding it lets a completed one-seed run be extended to
        # seeds 22 and 33 without duplicating seed 11.
        protocol = {key: value for key, value in self.raw.items() if key not in {"seeds", "paths"}}
        # A source change must not silently reuse numerically incompatible artifacts.
        source_hash = hashlib.sha256()
        for name in ("attacks", "backbones", "config", "data", "detector", "metrics",
                     "runner", "training", "utils", "profiling"):
            path = Path(__file__).parent / f"{name}.py"
            source_hash.update(path.name.encode())
            source_hash.update(path.read_bytes().replace(b"\r\n", b"\n"))
        protocol["implementation_sha256"] = source_hash.hexdigest()
        payload = json.dumps(protocol, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    @property
    def root(self) -> Path:
        # Configs live below the project root by convention.
        return self.source_path.resolve().parent.parent

    def path(self, key: str) -> Path:
        value = Path(self.raw["paths"][key])
        return value if value.is_absolute() else self.root / value

    def experiments(self) -> list[Experiment]:
        return [
            Experiment(dataset, transfer, fraction, variant, seed, attack)
            for dataset in self.datasets
            for transfer in self.transfers
            for fraction in self.fractions
            for variant in self.variants
            for seed in self.seeds
            for attack in self.case_attacks(dataset, transfer, fraction, variant)
        ]

    def case_attacks(self, dataset, transfer, fraction, variant):
        if not self.raw["runtime"].get("review_matrix"):
            return self.attacks
        cross_family = transfer.name == "r18_to_mobilenet_v2"
        low_stl = dataset == "stl10" and fraction in (0.01, 0.05)
        if variant.startswith("scale_"):
            return self.attacks if low_stl or (cross_family and fraction == 0.25) else ()
        if variant in REVIEW_VARIANTS:
            return self.attacks if low_stl or (cross_family and fraction in (0.01, 0.25, 1.0)) else ()
        if cross_family and fraction in (0.01, 0.25) and variant in ("recast", "target_only"):
            return (*self.attacks, *sorted(STRESS_ATTACKS))
        return self.attacks

    def training_value(
        self, table: str, dataset: str, default_key: str | None = None
    ) -> int:
        training = self.raw["training"]
        values = training.get(table, {})
        if dataset in values:
            return int(values[dataset])
        if default_key and default_key in training:
            return int(training[default_key])
        raise KeyError(f"No training value for {table}.{dataset}")

    def classifier_epochs(self, dataset: str, model: str) -> int:
        overrides = self.raw["training"].get("classifier_epochs_by_model", {})
        if dataset in overrides and model in overrides[dataset]:
            return int(overrides[dataset][model])
        return self.training_value("classifier_epochs", dataset)


def load_config(path: str | Path) -> Config:
    source = Path(path)
    with source.open("rb") as stream:
        raw = tomllib.load(stream)

    config = Config(
        source_path=source,
        raw=raw,
        seeds=tuple(int(x) for x in raw["seeds"]),
        datasets=tuple(str(x) for x in raw["datasets"]),
        attacks=tuple(str(x) for x in raw["attacks"]),
        fractions=tuple(float(x) for x in raw["fractions"]),
        variants=tuple(str(x) for x in raw["variants"]),
        transfers=tuple(Transfer(**item) for item in raw["transfers"]),
    )
    validate_config(config)
    return config


def validate_config(config: Config) -> None:
    def number(table, key, minimum=0.0, strict=False, integer=False):
        value = table[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise ValueError(f"{key} must be numeric")
        if not math.isfinite(value) or value < minimum or (strict and value == minimum):
            raise ValueError(f"Invalid value for {key}: {value}")
        if integer and (not isinstance(value, int)):
            raise ValueError(f"{key} must be an integer")

    if not config.transfers or not config.fractions:
        raise ValueError("Transfers and fractions must be non-empty.")
    for value in config.raw["fractions"]:
        number({"fraction": value}, "fraction", strict=True)
    for key in ("seeds",):
        for value in config.raw[key]:
            number({"seed": value}, "seed", integer=True)
    for table, positive, nonnegative in (
        (config.raw["model"], ("node_dim", "graph_layers", "rectifier_hidden_dim"), ()),
        (config.raw["training"], ("classifier_lr", "detector_lr", "gradient_clip",
                                  "contrastive_margin", "energy_margin"),
         ("classifier_weight_decay", "detector_weight_decay", "contrastive_weight", "energy_weight")),
        (config.raw["attack"], ("step_size",), ("epsilon", "classifier_weight", "detector_weight")),
    ):
        for key in positive:
            number(table, key, strict=True, integer=key in {"node_dim", "graph_layers", "rectifier_hidden_dim"})
        for key in nonnegative:
            number(table, key)
    for key in ("train_steps", "validation_steps", "pgd_steps", "apgd_style_steps", "cw_steps"):
        number(config.raw["attack"], key, strict=True, integer=True)
    model = config.raw["model"]
    number(model, "graph_dropout")
    number(model, "rectifier_scale")
    if model["graph_dropout"] >= 1:
        raise ValueError("graph_dropout must be less than one")
    if "zero_initialize_rectifiers" in model and not isinstance(
        model["zero_initialize_rectifiers"], bool
    ):
        raise ValueError("model.zero_initialize_rectifiers must be boolean.")
    for key in ("batch_size", "workers", "split_seed", "max_eval_samples",
                "max_classifier_batches_per_epoch", "max_classifier_validation_samples",
                "max_detector_batches_per_epoch", "max_detector_validation_samples",
                "detector_validation_interval"):
        if key in config.raw["runtime"]:
            number(config.raw["runtime"], key, integer=True,
                   strict=key in {"batch_size", "detector_validation_interval"})
    if not 1 <= len(config.seeds) <= 3 or any(seed > 2**32 - 1 for seed in config.seeds):
        raise ValueError("Use one to three seeds between 0 and 2^32 - 1.")
    if not config.datasets or not set(config.datasets) <= SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported datasets: {set(config.datasets) - SUPPORTED_DATASETS}"
        )
    if not config.attacks or not set(config.attacks) <= SUPPORTED_ATTACKS:
        raise ValueError(
            f"Unsupported attacks: {set(config.attacks) - SUPPORTED_ATTACKS}"
        )
    if not config.variants or not set(config.variants) <= SUPPORTED_VARIANTS:
        raise ValueError(
            f"Unsupported variants: {set(config.variants) - SUPPORTED_VARIANTS}"
        )
    if "recast" not in config.variants:
        raise ValueError("The experiment matrix must include the recast variant.")
    if len(set(config.seeds)) != len(config.seeds):
        raise ValueError("Seeds must be unique.")
    for name, values in (
        ("datasets", config.datasets),
        ("attacks", config.attacks),
        ("fractions", config.fractions),
        ("variants", config.variants),
    ):
        if len(set(values)) != len(values):
            raise ValueError(f"{name.capitalize()} must be unique.")
    if any(not 0 < fraction <= 1 for fraction in config.fractions):
        raise ValueError("Fractions must be in (0, 1].")

    runtime = config.raw["runtime"]
    if int(runtime["batch_size"]) <= 0:
        raise ValueError("runtime.batch_size must be positive.")
    for key in (
        "workers",
        "max_eval_samples",
        "max_classifier_batches_per_epoch",
        "max_classifier_validation_samples",
        "max_detector_batches_per_epoch",
        "max_detector_validation_samples",
    ):
        if key in runtime and int(runtime[key]) < 0:
            raise ValueError(f"runtime.{key} cannot be negative.")
    if int(runtime.get("detector_validation_interval", 1)) <= 0:
        raise ValueError("runtime.detector_validation_interval must be positive.")
    for key in (
        "minimum_classifier_validation_accuracy",
    ):
        if key in runtime and not 0 <= float(runtime[key]) <= 1:
            raise ValueError(f"runtime.{key} must be between 0 and 1.")

    training = config.raw["training"]
    adaptive = training.get("adaptive", {})
    if adaptive:
        if not isinstance(adaptive.get("enabled", False), bool):
            raise ValueError("training.adaptive.enabled must be boolean.")
        number(adaptive, "warmup_fraction")
        if not 0 <= float(adaptive["warmup_fraction"]) < 1:
            raise ValueError("training.adaptive.warmup_fraction must be in [0, 1).")
        number(adaptive, "probability")
        if not 0 <= float(adaptive["probability"]) <= 1:
            raise ValueError("training.adaptive.probability must be in [0, 1].")
        weights = adaptive.get("detector_weights", [])
        if not isinstance(weights, list) or not weights:
            raise ValueError("training.adaptive.detector_weights must be non-empty.")
        for weight in weights:
            number({"detector_weight": weight}, "detector_weight", strict=True)
        variants = adaptive.get("variants", ["recast"])
        if not isinstance(variants, list) or not set(variants) <= SUPPORTED_VARIANTS:
            raise ValueError("training.adaptive.variants contains an unsupported variant.")
        if not isinstance(adaptive.get("adaptive_validation", True), bool):
            raise ValueError("training.adaptive.adaptive_validation must be boolean.")
        if "validation_detector_weight" in adaptive:
            number(adaptive, "validation_detector_weight", strict=True)

    reuse = config.raw.get("reuse", {})
    if reuse:
        if not isinstance(reuse.get("require_artifacts", False), bool):
            raise ValueError("reuse.require_artifacts must be boolean.")
        if reuse.get("run") != "latest_complete" and not re.fullmatch(
            r"[a-f0-9]{12}", str(reuse.get("run", ""))
        ):
            raise ValueError("reuse.run must be 'latest_complete' or a 12-character run id.")
        result_variants = reuse.get("result_variants", [])
        if not isinstance(result_variants, list) or not set(result_variants) <= set(config.variants):
            raise ValueError("reuse.result_variants must be selected experiment variants.")
        artifact_variants = reuse.get("artifact_variants", [])
        if not isinstance(artifact_variants, list) or not set(artifact_variants) <= set(config.variants):
            raise ValueError("reuse.artifact_variants must be selected experiment variants.")
        reuse_seeds = reuse.get("seeds", list(config.seeds))
        if not isinstance(reuse_seeds, list) or not set(reuse_seeds) <= set(config.seeds):
            raise ValueError("reuse.seeds must be selected experiment seeds.")

    analysis = config.raw.get("analysis", {})
    if analysis:
        confirmation_seeds = analysis.get("confirmation_seeds", [])
        if not isinstance(confirmation_seeds, list) or not confirmation_seeds:
            raise ValueError("analysis.confirmation_seeds must be non-empty.")
        if not set(confirmation_seeds) <= set(config.seeds):
            raise ValueError("analysis.confirmation_seeds must be selected seeds.")
        if analysis.get("primary_metric", "roc_auc") != "roc_auc":
            raise ValueError("analysis.primary_metric must be 'roc_auc'.")
        if analysis.get(
            "primary_comparison", "recast_minus_target_only"
        ) != "recast_minus_target_only":
            raise ValueError(
                "analysis.primary_comparison must be 'recast_minus_target_only'."
            )
        if not {"target_only", "recast"} <= set(config.variants):
            raise ValueError(
                "Confirmation analysis requires target_only and recast variants."
            )
    for table in (
        "classifier_epochs",
        "source_detector_epochs",
        "adaptation_epochs_by_dataset",
    ):
        for dataset in config.datasets:
            value = training.get(table, {}).get(dataset)
            if value is None and table == "adaptation_epochs_by_dataset":
                value = training.get("adaptation_epochs")
            number({table: value}, table, strict=True, integer=True)
        if any(int(value) <= 0 for value in training.get(table, {}).values()):
            raise ValueError(f"training.{table} values must be positive.")
    for dataset, models in training.get("classifier_epochs_by_model", {}).items():
        if dataset not in SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset in classifier epoch overrides: {dataset}"
            )
        for model, epochs in models.items():
            number({"classifier_epochs": epochs}, "classifier_epochs", strict=True, integer=True)
            if model not in SUPPORTED_MODELS:
                raise ValueError(
                    f"Unsupported model in classifier epoch overrides: {model}"
                )
            if int(epochs) <= 0:
                raise ValueError(
                    "training.classifier_epochs_by_model values must be positive."
                )
    transfer_names: set[str] = set()
    for transfer in config.transfers:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", transfer.name) or transfer.name.upper() in {
            "CON", "PRN", "AUX", "NUL", *[f"COM{i}" for i in range(1, 10)], *[f"LPT{i}" for i in range(1, 10)]
        }:
            raise ValueError(f"Unsafe transfer name: {transfer.name}")
        if transfer.name in transfer_names:
            raise ValueError(f"Duplicate transfer name: {transfer.name}")
        transfer_names.add(transfer.name)
        if (
            transfer.source not in SUPPORTED_MODELS
            or transfer.target not in SUPPORTED_MODELS
        ):
            raise ValueError(f"Unsupported transfer: {transfer}")
        if transfer.source == transfer.target:
            raise ValueError(f"Source and target must differ: {transfer}")


def matrix_summary(config: Config) -> dict[str, int]:
    return {
        "seeds": len(config.seeds),
        "datasets": len(config.datasets),
        "transfers": len(config.transfers),
        "attacks": len(config.attacks),
        "fractions": len(config.fractions),
        "variants": len(config.variants),
        "evaluation_rows": len(config.experiments()),
    }
