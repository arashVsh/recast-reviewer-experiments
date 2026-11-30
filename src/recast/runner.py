from __future__ import annotations

import gc
import hashlib
import json
import math
import platform
import sys
from itertools import product
from pathlib import Path

import torch
import torchvision
from tqdm.auto import tqdm

from .backbones import FeatureBackbone, freeze
from .config import Config, Experiment, matrix_summary
from .data import DatasetRepository, download_dataset
from .detector import SourceDetector, TransferDetector
from .profiling import profile_inference
from .results import ResultStore
from .training import (
    evaluate_detector,
    load_detector_components,
    train_classifier,
    train_detector,
)
from .utils import atomic_json, choose_device, seed_everything, exclusive_lock


class ProjectRunner:
    def __init__(
        self,
        config: Config,
        device_override: str | None = None,
        workers_override: int | None = None,
        force_evaluation: bool = False,
        max_eval_samples: int | None = None,
    ):
        if max_eval_samples is not None:
            if max_eval_samples < 0:
                raise ValueError("max_eval_samples cannot be negative")
            config.raw["runtime"]["max_eval_samples"] = max_eval_samples
        if workers_override is not None:
            if workers_override < 0:
                raise ValueError("workers cannot be negative")
            config.raw["runtime"]["workers"] = int(workers_override)
        self.config = config
        runtime = config.raw["runtime"]
        self.device = choose_device(device_override or str(runtime["device"]))
        self.force_evaluation = force_evaluation
        configured_max = int(runtime.get("max_eval_samples", 0))
        self.max_eval_samples = (
            configured_max if max_eval_samples is None else max_eval_samples
        )
        self.deterministic = bool(runtime.get("deterministic", True))
        self.workers = (
            int(runtime["workers"])
            if workers_override is None
            else max(int(workers_override), 0)
        )
        torch.set_float32_matmul_precision("high")
        self.run_dir = config.path("artifacts") / config.fingerprint
        self.reuse_run_id = self._resolve_reuse_run_id()
        self.reuse_run_dir = (
            config.path("artifacts") / self.reuse_run_id
            if self.reuse_run_id else None
        )
        self.result_store = ResultStore(
            config.path("results"), self.run_dir, config.seeds,
            (e.key for e in config.experiments())
        )
        self._active_dataset: str | None = None
        self._repository: DatasetRepository | None = None

    def _resolve_reuse_run_id(self) -> str | None:
        reuse = self.config.raw.get("reuse", {})
        requested = reuse.get("run")
        if not requested:
            return None
        results_path = self.config.path("results")
        if not results_path.exists():
            return None
        document = json.loads(results_path.read_text(encoding="utf-8"))
        runs = document.get("runs", {})
        if requested != "latest_complete":
            return requested if requested in runs else None
        reused_variants = set(reuse.get("result_variants", []))
        reused_seeds = set(reuse.get("seeds", self.config.seeds))
        required = {
            experiment.key
            for experiment in self.config.experiments()
            if experiment.variant in reused_variants
            and experiment.seed in reused_seeds
        }
        candidates = [
            (str(run.get("updated_at", "")), run_id)
            for run_id, run in runs.items()
            if run_id != self.config.fingerprint
            and run.get("progress", {}).get("status") == "complete"
            and required <= {
                key
                for key, record in run.get("experiments", {}).items()
                if record.get("status") == "complete"
            }
        ]
        return max(candidates)[1] if candidates else None

    def _reused_component_dir(self, relative: Path) -> Path:
        current = self.run_dir / relative
        reuse_run_dir = getattr(self, "reuse_run_dir", None)
        if reuse_run_dir is None:
            return current
        reused = reuse_run_dir / relative
        if (reused / "best.pt").exists() and (reused / "complete.json").exists():
            return reused
        return current

    def _import_reused_results(self) -> None:
        variants = set(self.config.raw.get("reuse", {}).get("result_variants", []))
        seeds = set(self.config.raw.get("reuse", {}).get("seeds", self.config.seeds))
        if not variants or not self.reuse_run_id:
            return
        source_run = self.result_store.document.get("runs", {}).get(
            self.reuse_run_id, {}
        )
        source_experiments = source_run.get("experiments", {})
        imported = 0
        for experiment in self.config.experiments():
            if (
                experiment.variant not in variants
                or experiment.seed not in seeds
                or self.result_store.completed(experiment.key)
            ):
                continue
            source = source_experiments.get(experiment.key, {})
            if source.get("status") != "complete":
                continue
            record = dict(source)
            record["reused_from_run"] = self.reuse_run_id
            record["source_run_fingerprint"] = record.get("run_fingerprint", "")
            record["run_fingerprint"] = self.config.fingerprint
            self.result_store.run["experiments"][experiment.key] = record
            imported += 1
        if imported:
            self._log(
                f"Reused {imported} completed baseline evaluations from run "
                f"{self.reuse_run_id}."
            )

    def _require_reused_prerequisites(self) -> None:
        if not self.config.raw.get("reuse", {}).get("require_artifacts", False):
            return
        if self.reuse_run_dir is None:
            raise RuntimeError(
                "This follow-up requires a compatible complete run, "
                "but none was found in the configured results file."
            )
        reuse_seeds = tuple(
            int(seed)
            for seed in self.config.raw.get("reuse", {}).get(
                "seeds", self.config.seeds
            )
        )
        models = sorted(
            {
                model
                for transfer in self.config.transfers
                for model in (transfer.source, transfer.target)
            }
        )
        sources = sorted({transfer.source for transfer in self.config.transfers})
        relative_paths = [
            Path("classifiers") / dataset / model / f"seed-{seed}"
            for dataset, model, seed in product(
                self.config.datasets, models, reuse_seeds
            )
        ] + [
            Path("source_detectors") / dataset / model / f"seed-{seed}"
            for dataset, model, seed in product(
                self.config.datasets, sources, reuse_seeds
            )
        ]
        missing = [
            str(relative)
            for relative in relative_paths
            if not (self.reuse_run_dir / relative / "best.pt").exists()
            or not (self.reuse_run_dir / relative / "complete.json").exists()
        ]
        if missing:
            preview = "; ".join(missing[:5])
            suffix = f"; and {len(missing) - 5} more" if len(missing) > 5 else ""
            raise RuntimeError(
                f"Run {self.reuse_run_id} is missing reusable prerequisites: "
                f"{preview}{suffix}. Keep the original artifacts directory in place."
            )

    @staticmethod
    def _log(message: str) -> None:
        tqdm.write(message)

    def run(self) -> None:
        with exclusive_lock(self.config.path("results").with_suffix(".run.lock")):
            # Reload under the lock: construction may predate another completed run.
            self.result_store = ResultStore(
                self.config.path("results"), self.run_dir, self.config.seeds,
                (e.key for e in self.config.experiments()),
            )
            self._run_locked()

    def _run_locked(self) -> None:
        self._require_reused_prerequisites()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(
            self.run_dir / "run_manifest.json",
            {
                "run_fingerprint": self.config.fingerprint,
                "reused_run_id": self.reuse_run_id,
                "config": self.config.raw,
                "matrix": matrix_summary(self.config),
                "environment": {
                    "python": sys.version,
                    "platform": platform.platform(),
                    "torch": torch.__version__,
                    "torchvision": torchvision.__version__,
                    "device": self.device,
                    "data_loader_workers": self.workers,
                },
            },
        )
        self._log(f"RECAST run {self.config.fingerprint} on {self.device}")
        self.result_store.run["protocol"] = self.config.raw.get("study", self.config.source_path.stem)
        self.result_store.run["config"] = self.config.raw
        self._import_reused_results()
        self.result_store.aggregate()
        self._download_data()
        self._train_all_classifiers()
        self._audit_all_classifiers()
        self._train_all_source_detectors()
        self._run_experiments()
        self.result_store.aggregate()
        from .reporting import write_report

        write_report(self.config, self.result_store)
        self._log(f"Complete. Consolidated results: {self.config.path('results')}")

    def _download_data(self) -> None:
        if not bool(self.config.raw["runtime"].get("download", True)):
            return
        for dataset in tqdm(
            self.config.datasets, desc="Datasets", unit="dataset", dynamic_ncols=True
        ):
            tqdm.write(f"[data] ensuring {dataset}")
            download_dataset(dataset, self.config.path("data"))

    def _bundle(self, dataset: str, seed: int, fraction: float = 1.0):
        runtime = self.config.raw["runtime"]
        if self._active_dataset != dataset or self._repository is None:
            self._repository = None
            gc.collect()
            self._repository = DatasetRepository(
                dataset,
                self.config.path("data"),
                split_seed=int(runtime["split_seed"]),
                download=False,
            )
            self._active_dataset = dataset
        return self._repository.bundle(
            batch_size=int(runtime["batch_size"]),
            workers=self.workers,
            seed=seed,
            fraction=fraction,
        )

    def _classifier_dir(self, dataset: str, model: str, seed: int) -> Path:
        return self._reused_component_dir(
            Path("classifiers") / dataset / model / f"seed-{seed}"
        )

    def _source_dir(self, dataset: str, model: str, seed: int) -> Path:
        return self._reused_component_dir(
            Path("source_detectors") / dataset / model / f"seed-{seed}"
        )

    def _adaptation_dir(
        self, dataset: str, transfer: str, fraction: float, variant: str, seed: int
    ) -> Path:
        fraction_name = "fraction-" + str(float(fraction)).removesuffix(".0")
        relative = (
            Path("adaptations")
            / dataset
            / transfer
            / fraction_name
            / variant
            / f"seed-{seed}"
        )
        artifact_variants = set(
            self.config.raw.get("reuse", {}).get("artifact_variants", [])
        )
        return (
            self._reused_component_dir(relative)
            if variant in artifact_variants
            else self.run_dir / relative
        )

    def _train_all_classifiers(self) -> None:
        models = sorted(
            {
                model
                for transfer in self.config.transfers
                for model in (transfer.source, transfer.target)
            }
        )
        training = self.config.raw["training"]
        runtime = self.config.raw["runtime"]
        tasks = list(product(self.config.datasets, models, self.config.seeds))
        progress = tqdm(tasks, desc="Classifiers", unit="task", dynamic_ncols=True)
        for dataset, model_name, seed in progress:
            label = f"{dataset}/{model_name}/seed-{seed}"
            progress.set_postfix_str(label, refresh=True)
            directory = self._classifier_dir(dataset, model_name, seed)
            best_path, last_path = directory / "best.pt", directory / "last.pt"
            if best_path.exists() and (directory / "complete.json").exists():
                continue
            seed_everything(seed, self.deterministic)
            bundle = self._bundle(dataset, seed)
            classifier_options = {"pretrained": not last_path.exists()} if dataset == "food101" else {}
            model = FeatureBackbone(model_name, bundle.num_classes, **classifier_options)
            train_classifier(
                model,
                bundle.train,
                bundle.validation,
                epochs=self.config.classifier_epochs(dataset, model_name),
                learning_rate=float(training["classifier_lr"]),
                weight_decay=float(training["classifier_weight_decay"]),
                device=self.device,
                best_path=best_path,
                last_path=last_path,
                progress_label=f"Classifier {label}",
                max_batches_per_epoch=int(
                    runtime.get("max_classifier_batches_per_epoch", 0)
                ),
                max_validation_examples=int(
                    runtime.get("max_classifier_validation_samples", 0)
                ),
            )

    def _load_classifier(
        self, dataset: str, model_name: str, seed: int
    ) -> FeatureBackbone:
        path = self._classifier_dir(dataset, model_name, seed) / "best.pt"
        if not path.exists():
            raise FileNotFoundError(f"Classifier checkpoint missing: {path}")
        model = FeatureBackbone(model_name, 101 if dataset == "food101" else 10)
        payload = torch.load(path, map_location=self.device, weights_only=False)
        model.load_state_dict(payload["model"])
        return freeze(model.to(self.device))

    def _audit_all_classifiers(self) -> None:
        """Section 4.2: selection uses validation only, never test observations."""
        models = sorted({m for t in self.config.transfers for m in (t.source, t.target)})
        minimum = float(self.config.raw["runtime"].get("minimum_classifier_validation_accuracy", 0.5))
        audits, failures = [], []
        for dataset, model, seed in product(self.config.datasets, models, self.config.seeds):
            checkpoint = self._classifier_dir(dataset, model, seed) / "best.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            accuracy = float(payload["validation_accuracy"])
            audits.append(dict(dataset=dataset, model=model, seed=seed,
                               validation_accuracy=accuracy if math.isfinite(accuracy) else None,
                               checkpoint=str(checkpoint)))
            if not math.isfinite(accuracy) or accuracy < minimum:
                failures.append(f"{dataset}/{model}/seed-{seed}: validation={accuracy:.4f}")
        atomic_json(self.run_dir / "classifier_audit.json", {
            "minimum_validation_accuracy": minimum, "classifiers": audits,
            "status": "failed" if failures else "complete", "failures": failures,
        })
        if failures:
            raise RuntimeError("Classifier validation audit failed: " + "; ".join(failures))

    def _new_source_detector(self, backbone: FeatureBackbone, graph_free=False) -> SourceDetector:
        model = self.config.raw["model"]
        return SourceDetector(
            backbone,
            node_dim=int(model["node_dim"]),
            graph_layers=int(model["graph_layers"]),
            dropout=float(model["graph_dropout"]),
            graph_free=graph_free,
        ).to(self.device)

    def _train_all_source_detectors(self) -> None:
        sources = sorted({transfer.source for transfer in self.config.transfers})
        runtime = self.config.raw["runtime"]
        tasks = list(product(self.config.datasets, sources, self.config.seeds, [False]))
        if "graph_free" in self.config.variants:
            tasks += [
                (dataset, source, seed, True)
                for dataset, source, seed in product(self.config.datasets, sources, self.config.seeds)
                if any(
                    transfer.source == source and self.config.case_attacks(dataset, transfer, f, "graph_free")
                    for transfer in self.config.transfers for f in self.config.fractions
                )
            ]
        progress = tqdm(tasks, desc="Source detectors", unit="task", dynamic_ncols=True)
        for dataset, source_name, seed, graph_free in progress:
            label = f"{dataset}/{source_name}/seed-{seed}" + ("/mlp" if graph_free else "")
            progress.set_postfix_str(label, refresh=True)
            directory = self._source_dir(dataset, source_name, seed)
            if graph_free:
                directory = directory / "mlp"
            best_path, last_path = directory / "best.pt", directory / "last.pt"
            if best_path.exists() and (directory / "complete.json").exists():
                continue
            seed_everything(seed, self.deterministic)
            bundle = self._bundle(dataset, seed)
            backbone = self._load_classifier(dataset, source_name, seed)
            detector = self._new_source_detector(backbone, graph_free)
            train_detector(
                detector,
                backbone,
                bundle.train,
                bundle.validation,
                bundle.mean,
                bundle.std,
                epochs=self.config.training_value("source_detector_epochs", dataset),
                horizontal_flip=dataset != "svhn",
                training_settings=self.config.raw["training"],
                attack_settings=self.config.raw["attack"],
                device=self.device,
                best_path=best_path,
                last_path=last_path,
                progress_label=f"Source {label}",
                max_batches_per_epoch=int(
                    runtime.get("max_detector_batches_per_epoch", 0)
                ),
                max_validation_examples=int(
                    runtime.get("max_detector_validation_samples", 0)
                ),
                validation_interval=int(runtime.get("detector_validation_interval", 1)),
            )

    def _load_source_detector(
        self, dataset: str, model_name: str, seed: int, graph_free=False
    ) -> SourceDetector:
        backbone = self._load_classifier(dataset, model_name, seed)
        detector = self._new_source_detector(backbone, graph_free)
        directory = self._source_dir(dataset, model_name, seed)
        checkpoint = (directory / "mlp" if graph_free else directory) / "best.pt"
        payload = torch.load(checkpoint, map_location=self.device, weights_only=False)
        load_detector_components(detector, payload["detector"])
        return freeze(detector.to(self.device))

    def _build_experiment_detector(
        self,
        dataset: str,
        transfer,
        fraction: float,
        variant: str,
        seed: int,
        bundle,
        target_classifier: FeatureBackbone,
        source_detector: SourceDetector | None,
    ):
        runtime = self.config.raw["runtime"]
        directory = self._adaptation_dir(
            dataset, transfer.name, fraction, variant, seed
        )
        best_path, last_path = directory / "best.pt", directory / "last.pt"
        if variant == "target_only":
            detector = self._new_source_detector(target_classifier)
            if not (best_path.exists() and (directory / "complete.json").exists()):
                label = (
                    f"{dataset}/{transfer.name}/{fraction:g}/target_only/seed-{seed}"
                )
                train_detector(
                    detector,
                    target_classifier,
                    bundle.train,
                    bundle.validation,
                    bundle.mean,
                    bundle.std,
                    epochs=self.config.training_value(
                        "adaptation_epochs_by_dataset", dataset, "adaptation_epochs"
                    ),
                    horizontal_flip=dataset != "svhn",
                    training_settings=self.config.raw["training"],
                    attack_settings=self.config.raw["attack"],
                    device=self.device,
                    best_path=best_path,
                    last_path=last_path,
                    progress_label=f"Target-only {label}",
                    max_batches_per_epoch=int(
                        runtime.get("max_detector_batches_per_epoch", 0)
                    ),
                    max_validation_examples=int(
                        runtime.get("max_detector_validation_samples", 0)
                    ),
                    validation_interval=int(
                        runtime.get("detector_validation_interval", 1)
                    ),
                )
            payload = torch.load(
                best_path, map_location=self.device, weights_only=False
            )
            load_detector_components(detector, payload["detector"])
            detector.detection_threshold = float(
                payload.get("detection_threshold", 0.0)
            )
            return detector

        if source_detector is None:
            raise ValueError(f"Source detector required for variant {variant}")
        model_settings = self.config.raw["model"]
        detector = TransferDetector(
            source_detector,
            target_classifier,
            target_classifier.stage_channels,
            node_dim=int(model_settings["node_dim"]),
            rectifier_hidden_dim=int(model_settings["rectifier_hidden_dim"]),
            rectifier_scale=(float(variant.removeprefix("scale_").replace("p", "."))
                             if variant.startswith("scale_") else float(model_settings["rectifier_scale"])),
            variant=variant,
            zero_initialize_rectifiers=bool(
                model_settings.get("zero_initialize_rectifiers", False)
            ),
        ).to(self.device)
        if variant == "direct":
            return detector
        if not (best_path.exists() and (directory / "complete.json").exists()):
            label = f"{dataset}/{transfer.name}/{fraction:g}/{variant}/seed-{seed}"
            train_detector(
                detector,
                target_classifier,
                bundle.train,
                bundle.validation,
                bundle.mean,
                bundle.std,
                epochs=self.config.training_value(
                    "adaptation_epochs_by_dataset", dataset, "adaptation_epochs"
                ),
                horizontal_flip=dataset != "svhn",
                training_settings=self.config.raw["training"],
                attack_settings=self.config.raw["attack"],
                device=self.device,
                best_path=best_path,
                last_path=last_path,
                progress_label=f"Adapt {label}",
                max_batches_per_epoch=int(
                    runtime.get("max_detector_batches_per_epoch", 0)
                ),
                max_validation_examples=int(
                    runtime.get("max_detector_validation_samples", 0)
                ),
                validation_interval=int(runtime.get("detector_validation_interval", 1)),
            )
        payload = torch.load(best_path, map_location=self.device, weights_only=False)
        load_detector_components(detector, payload["detector"])
        detector.detection_threshold = float(payload.get("detection_threshold", 0.0))
        return detector

    @staticmethod
    def _evaluation_seed(experiment: Experiment) -> int:
        # Every method in a paired comparison must see the same random attack
        # initialization. Variant and fraction are excluded so reused direct
        # results remain paired with all fractions.
        evaluation_key = "__".join(
            [
                experiment.dataset,
                experiment.transfer.name,
                f"seed-{experiment.seed}",
                "pgd_stress" if experiment.attack.startswith("pgd_stress_") else experiment.attack,
            ]
        )
        digest = hashlib.sha256(evaluation_key.encode("utf-8")).digest()
        return experiment.seed + int.from_bytes(digest[:4], "big")

    def _reuse_fraction_independent_direct_results(
        self, pending: list[Experiment]
    ) -> list[Experiment]:
        """Materialize rectangular direct rows without repeating identical attacks."""
        canonical_fraction = self.config.fractions[0]
        remaining: list[Experiment] = []
        for experiment in pending:
            canonical = Experiment(
                experiment.dataset,
                experiment.transfer,
                canonical_fraction,
                experiment.variant,
                experiment.seed,
                experiment.attack,
            )
            if (
                experiment.fraction == canonical_fraction
                or not self.result_store.completed(canonical.key)
            ):
                remaining.append(experiment)
                continue
            record = self.result_store.read(canonical.key)
            record["fraction"] = experiment.fraction
            record["reused_from"] = canonical.key
            self.result_store.write(experiment.key, record)
        return remaining

    def _run_experiments(self) -> None:
        task_total = (
            len(self.config.datasets)
            * len(self.config.transfers)
            * len(self.config.seeds)
            * len(self.config.fractions)
            * len(self.config.variants)
        )
        task_progress = tqdm(
            total=task_total,
            desc="Experiment tasks",
            unit="task",
            dynamic_ncols=True,
        )
        for dataset in self.config.datasets:
            for transfer in self.config.transfers:
                for seed in self.config.seeds:
                    target_classifier = self._load_classifier(
                        dataset, transfer.target, seed
                    )
                    source_detectors: dict[bool, SourceDetector] = {}
                    for fraction in self.config.fractions:
                        for variant in self.config.variants:
                            task_label = f"{dataset}/{transfer.name}/{fraction:g}/{variant}/seed-{seed}"
                            task_progress.set_postfix_str(task_label, refresh=True)
                            pending = [
                                Experiment(
                                    dataset, transfer, fraction, variant, seed, attack
                                )
                                for attack in self.config.case_attacks(dataset, transfer, fraction, variant)
                                if self.force_evaluation
                                or not self.result_store.completed(
                                    Experiment(
                                        dataset,
                                        transfer,
                                        fraction,
                                        variant,
                                        seed,
                                        attack,
                                    ).key
                                )
                            ]
                            if variant == "direct" and pending:
                                pending = (
                                    self._reuse_fraction_independent_direct_results(
                                        pending
                                    )
                                )
                            if not pending:
                                task_progress.update()
                                continue
                            seed_everything(seed, self.deterministic)
                            # Recreate the loader for every variant so all methods see
                            # the same subset and the same seeded shuffle sequence.
                            bundle = self._bundle(dataset, seed, fraction)
                            graph_free = variant == "graph_free"
                            if variant != "target_only" and graph_free not in source_detectors:
                                source_detectors[graph_free] = self._load_source_detector(
                                    dataset, transfer.source, seed, graph_free
                                )
                            seed_everything(seed, self.deterministic)
                            detector = self._build_experiment_detector(
                                dataset,
                                transfer,
                                fraction,
                                variant,
                                seed,
                                bundle,
                                target_classifier,
                                source_detectors.get(graph_free),
                            )
                            metadata = self._experiment_metadata(
                                dataset, transfer, fraction, variant, seed, bundle, detector, target_classifier
                            )
                            for experiment in pending:
                                seed_everything(
                                    self._evaluation_seed(experiment),
                                    self.deterministic,
                                )
                                metrics = evaluate_detector(
                                    detector,
                                    target_classifier,
                                    bundle.test,
                                    experiment.attack,
                                    bundle.mean,
                                    bundle.std,
                                    self.config.raw["attack"],
                                    self.device,
                                    (int(self.config.raw["attack"]["stress_max_eval_samples"])
                                     if experiment.attack.startswith("pgd_stress_") else self.max_eval_samples),
                                    progress_label=f"{task_label}/{experiment.attack}",
                                    submitted_prefix=int(self.config.raw["runtime"].get("submitted_prefix", 0)),
                                )
                                record = {
                                    "dataset": dataset,
                                    "transfer": transfer.name,
                                    "source_model": transfer.source,
                                    "target_model": transfer.target,
                                    "fraction": fraction,
                                    "variant": variant,
                                    "attack": experiment.attack,
                                    "seed": seed,
                                    "run_fingerprint": self.config.fingerprint,
                                    **metadata,
                                    **metrics,
                                }
                                self.result_store.write(experiment.key, record)
                            del detector
                            task_progress.update()
        task_progress.close()

    def _experiment_metadata(self, dataset, transfer, fraction, variant, seed,
                             bundle, detector, classifier):
        if not self.config.raw["runtime"].get("profile_inference"):
            return {}
        directory = self._adaptation_dir(dataset, transfer.name, fraction, variant, seed)
        profile_path = directory / "inference.json"
        if not profile_path.exists():
            atomic_json(profile_path, profile_inference(detector, classifier, bundle.test, self.device))
        profile = json.loads(profile_path.read_text())
        completion_path = directory / "complete.json"
        fit = json.loads(completion_path.read_text()) if completion_path.exists() else {}
        source_path = self._source_dir(dataset, transfer.source, seed)
        if variant == "graph_free":
            source_path /= "mlp"
        source_fit = (
            json.loads((source_path / "complete.json").read_text()) if variant != "target_only" else {}
        )
        return {
            "inference": profile,
            "target_training": {
                **fit, "available_examples": 0 if variant == "direct" else len(bundle.train.dataset),
            },
            "source_detector_training": source_fit,
        }
