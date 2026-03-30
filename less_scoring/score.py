from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer

from .io_utils import iter_sampled_train_examples, materialize_test_examples, safe_json_dumps, seed_everything
from .messages import IGNORE_INDEX, render_and_tokenize_messages


@dataclass
class ScoringConfig:
    model_path: str
    train_sources_path: str
    test_path: str
    output_dir: str
    max_length: int = 4096
    test_batch_size: int = 1
    seed: int = 42
    sample_size_test: int | None = None
    learning_rate: float = 1.0
    trust_remote_code: bool = True
    dtype: str = "bfloat16"
    device: str = "cuda"
    gradient_storage_device: str = "cpu"
    gradient_storage_dtype: str = "float32"
    last_n_layers: int | None = None
    parameter_name_patterns: Tuple[str, ...] = ()
    gradient_checkpointing: bool = False
    tensor_parallel: bool = False
    resume: bool = True


def _pick_best_cuda_device() -> str | None:
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible_devices:
        visible_count = torch.cuda.device_count()
        if visible_count <= 0:
            return None
        return "cuda:0"

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None

    best_index: int | None = None
    best_free_mb = -1
    best_total_mb = -1

    for raw_line in result.stdout.strip().splitlines():
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) != 3:
            continue
        try:
            index = int(parts[0])
            free_mb = int(parts[1])
            total_mb = int(parts[2])
        except ValueError:
            continue

        if (free_mb, total_mb, -index) > (best_free_mb, best_total_mb, -(best_index or 0)):
            best_index = index
            best_free_mb = free_mb
            best_total_mb = total_mb

    if best_index is None:
        return None
    return f"cuda:{best_index}"


def _resolve_runtime_device(device: str) -> str:
    if device != "cuda":
        return device
    if not torch.cuda.is_available():
        raise RuntimeError("Requested device='cuda', but torch.cuda.is_available() is False.")
    auto_device = _pick_best_cuda_device()
    if auto_device is not None:
        return auto_device
    return "cuda"


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def _get_rank() -> int:
    if not _is_distributed():
        return 0
    return dist.get_rank()


def _get_world_size() -> int:
    if not _is_distributed():
        return 1
    return dist.get_world_size()


def _is_main_process() -> bool:
    return _get_rank() == 0


def _log(message: str) -> None:
    prefix = f"[LESS][rank{_get_rank()}]"
    print(f"{prefix} {message}", flush=True)


def _init_distributed_and_device(config: ScoringConfig) -> str:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))

    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if config.device.startswith("cuda") else "gloo"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    if _is_distributed():
        if not config.device.startswith("cuda"):
            raise RuntimeError("Distributed tensor parallel currently expects a CUDA device.")
        torch.cuda.set_device(local_rank)
        return f"cuda:{local_rank}"

    return _resolve_runtime_device(config.device)


def _distributed_sum_scalar(value: float, device: str) -> float:
    if not _is_distributed():
        return value
    tensor = torch.tensor(value, device=device, dtype=torch.float32)
    dist.reduce(tensor, dst=0, op=dist.ReduceOp.SUM)
    dist.broadcast(tensor, src=0)
    return float(tensor.item())


def _resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return mapping[dtype_name]


def _collate_features(features: Sequence[Dict[str, Any]], pad_token_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(len(feature["input_ids"]) for feature in features)
    batch_input_ids: List[List[int]] = []
    batch_attention_mask: List[List[int]] = []
    batch_labels: List[List[int]] = []
    batch_valid_counts: List[int] = []

    for feature in features:
        pad_len = max_len - len(feature["input_ids"])
        batch_input_ids.append(feature["input_ids"] + [pad_token_id] * pad_len)
        batch_attention_mask.append(feature["attention_mask"] + [0] * pad_len)
        batch_labels.append(feature["labels"] + [IGNORE_INDEX] * pad_len)
        batch_valid_counts.append(int(feature["num_valid_labels"]))

    return {
        "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
        "labels": torch.tensor(batch_labels, dtype=torch.long),
        "num_valid_labels": torch.tensor(batch_valid_counts, dtype=torch.long),
    }


def _infer_layer_id(parameter_name: str) -> int | None:
    match = re.search(r"\.(?:layers|h)\.(\d+)\.", parameter_name)
    if not match:
        return None
    return int(match.group(1))


def _build_selected_parameter_names(model: torch.nn.Module, config: ScoringConfig) -> set[str] | None:
    all_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    selected_names = set(all_names)

    if config.last_n_layers is not None:
        layer_ids = sorted({layer_id for name in all_names if (layer_id := _infer_layer_id(name)) is not None})
        if layer_ids:
            kept_layer_ids = set(layer_ids[-config.last_n_layers :])
            selected_names = {
                name
                for name in selected_names
                if (
                    (_infer_layer_id(name) in kept_layer_ids)
                    or ("lm_head" in name)
                    or (".norm" in name)
                    or name.endswith("norm.weight")
                )
            }

    if config.parameter_name_patterns:
        pattern_filtered = {
            name
            for name in selected_names
            if any(pattern in name for pattern in config.parameter_name_patterns)
        }
        if pattern_filtered:
            selected_names = pattern_filtered

    if len(selected_names) == len(all_names):
        return None
    return selected_names


def _iter_named_trainable_parameters(model: torch.nn.Module, selected_parameter_names: set[str] | None = None):
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if selected_parameter_names is not None and name not in selected_parameter_names:
                continue
            yield name, parameter


def _store_gradient_snapshot(
    model: torch.nn.Module,
    storage_device: str,
    storage_dtype: torch.dtype,
    selected_parameter_names: set[str] | None = None,
) -> Dict[str, torch.Tensor]:
    snapshot: Dict[str, torch.Tensor] = {}
    for name, parameter in _iter_named_trainable_parameters(model, selected_parameter_names):
        if parameter.grad is None:
            continue
        snapshot[name] = parameter.grad.detach().to(device=storage_device, dtype=storage_dtype).clone()
    return snapshot


def _masked_loss(model: torch.nn.Module, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        use_cache=False,
    )
    return outputs.loss


def _move_batch_to_device(batch: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def _prepare_feature(tokenizer: Any, config: ScoringConfig, messages: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rendered = render_and_tokenize_messages(
        tokenizer=tokenizer,
        model_path=config.model_path,
        messages=messages,
        max_length=config.max_length,
    )
    return {
        "input_ids": rendered.input_ids,
        "attention_mask": rendered.attention_mask,
        "labels": rendered.labels,
        "num_valid_labels": rendered.num_valid_labels,
        "rendered_text": rendered.rendered_text,
    }


def _batched(items: Sequence[Dict[str, Any]], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def build_test_gradient(
    model: torch.nn.Module,
    tokenizer: Any,
    config: ScoringConfig,
    test_examples: Sequence[Dict[str, Any]],
    selected_parameter_names: set[str] | None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    test_features = [_prepare_feature(tokenizer, config, example["messages"]) for example in test_examples]
    total_valid = sum(int(feature["num_valid_labels"]) for feature in test_features)
    if total_valid == 0:
        raise ValueError("Test set contains no assistant tokens after masking.")

    model.zero_grad(set_to_none=True)
    model.train()

    processed_examples = 0
    for feature_batch in _batched(test_features, config.test_batch_size):
        batch = _collate_features(feature_batch, tokenizer.pad_token_id)
        valid_count = int(batch["num_valid_labels"].sum().item())
        if valid_count == 0:
            continue
        batch = _move_batch_to_device(batch, config.device)
        loss = _masked_loss(model, batch)
        scaled_loss = loss * (valid_count / total_valid)
        scaled_loss.backward()
        processed_examples += len(feature_batch)

    _log("Computing test gradient norm")
    test_grad_norm_sq = 0.0
    with torch.no_grad():
        for _, parameter in _iter_named_trainable_parameters(model, selected_parameter_names):
            if parameter.grad is None:
                continue
            test_grad_norm_sq += float((parameter.grad.detach() ** 2).sum().item())
    _log(f"Local test grad norm sq: {test_grad_norm_sq}")
    test_grad_norm_sq = _distributed_sum_scalar(test_grad_norm_sq, config.device)
    _log(f"Global test grad norm sq: {test_grad_norm_sq}")

    grad_snapshot = _store_gradient_snapshot(
        model=model,
        storage_device=config.gradient_storage_device,
        storage_dtype=_resolve_torch_dtype(config.gradient_storage_dtype),
        selected_parameter_names=selected_parameter_names,
    )
    model.zero_grad(set_to_none=True)
    if config.device.startswith("cuda"):
        torch.cuda.empty_cache()
    metadata = {
        "num_test_examples": len(test_features),
        "num_test_examples_with_valid_tokens": processed_examples,
        "total_valid_test_labels": total_valid,
        "test_grad_norm": test_grad_norm_sq**0.5,
    }
    return grad_snapshot, metadata


def score_train_example(
    model: torch.nn.Module,
    tokenizer: Any,
    config: ScoringConfig,
    test_gradient: Dict[str, torch.Tensor],
    test_grad_norm: float,
    example: Dict[str, Any],
    selected_parameter_names: set[str] | None,
) -> Dict[str, Any]:
    feature = _prepare_feature(tokenizer, config, example["messages"])
    if feature["num_valid_labels"] == 0:
        return {
            **example,
            "num_valid_labels": 0,
            "grad_dot": 0.0,
            "train_grad_norm": 0.0,
            "cosine_score": 0.0,
            "benefit_score": 0.0,
            "loss_change_score": -0.0,
        }

    batch = _collate_features([feature], tokenizer.pad_token_id)
    batch = _move_batch_to_device(batch, config.device)

    model.zero_grad(set_to_none=True)
    model.train()
    loss = _masked_loss(model, batch)
    loss.backward()

    grad_dot = 0.0
    train_grad_norm_sq = 0.0
    with torch.no_grad():
        for name, parameter in _iter_named_trainable_parameters(model, selected_parameter_names):
            if parameter.grad is None:
                continue
            test_grad = test_gradient.get(name)
            if test_grad is None:
                continue
            train_grad_norm_sq += float((parameter.grad.detach() ** 2).sum().item())
            dot = (parameter.grad.detach() * test_grad.to(parameter.grad.device, dtype=parameter.grad.dtype)).sum()
            grad_dot += float(dot.item())

    model.zero_grad(set_to_none=True)
    if config.device.startswith("cuda"):
        torch.cuda.empty_cache()

    train_grad_norm_sq = _distributed_sum_scalar(train_grad_norm_sq, config.device)
    grad_dot = _distributed_sum_scalar(grad_dot, config.device)
    train_grad_norm = train_grad_norm_sq**0.5
    denom = test_grad_norm * train_grad_norm
    cosine_score = grad_dot / denom if denom > 0 else 0.0

    return {
        **example,
        "num_valid_labels": int(feature["num_valid_labels"]),
        "grad_dot": grad_dot,
        "train_grad_norm": train_grad_norm,
        "cosine_score": cosine_score,
        "benefit_score": cosine_score,
        "loss_change_score": -config.learning_rate * cosine_score,
    }


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    tmp_path.replace(path)


def _sample_key(payload: Dict[str, Any]) -> Tuple[str, int]:
    return str(payload["source_name"]), int(payload["source_local_index"])


def _load_existing_sample_scores(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []

    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_idx, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                _log(f"Skipping malformed resume row at {path}:{line_idx}: {exc}")
                continue
            if "source_name" not in payload or "source_local_index" not in payload:
                _log(f"Skipping incomplete resume row at {path}:{line_idx}")
                continue
            rows.append(payload)
    return rows


def _append_sample_score(path: Path, row: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        payload = {
            "source_name": row["source_name"],
            "source_path": row["source_path"],
            "source_local_index": row["source_local_index"],
            "num_valid_labels": row["num_valid_labels"],
            "grad_dot": row["grad_dot"],
            "train_grad_norm": row["train_grad_norm"],
            "cosine_score": row["cosine_score"],
            "benefit_score": row["benefit_score"],
            "loss_change_score": row["loss_change_score"],
            "messages": row["messages"],
        }
        handle.write(safe_json_dumps(payload))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_sample_scores(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            payload = {
                "source_name": row["source_name"],
                "source_path": row["source_path"],
                "source_local_index": row["source_local_index"],
                "num_valid_labels": row["num_valid_labels"],
                "grad_dot": row["grad_dot"],
                "train_grad_norm": row["train_grad_norm"],
                "cosine_score": row["cosine_score"],
                "benefit_score": row["benefit_score"],
                "loss_change_score": row["loss_change_score"],
                "messages": row["messages"],
            }
            handle.write(safe_json_dumps(payload))
            handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp_path.replace(path)


def _write_dataset_summary(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    summary: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "source_name": "",
            "num_samples": 0,
            "num_samples_with_valid_labels": 0,
            "sum_grad_dot": 0.0,
            "mean_grad_dot": 0.0,
            "sum_cosine_score": 0.0,
            "mean_cosine_score": 0.0,
            "sum_benefit_score": 0.0,
            "mean_benefit_score": 0.0,
            "sum_loss_change_score": 0.0,
            "mean_loss_change_score": 0.0,
        }
    )

    for row in rows:
        item = summary[row["source_name"]]
        item["source_name"] = row["source_name"]
        item["num_samples"] += 1
        if row["num_valid_labels"] > 0:
            item["num_samples_with_valid_labels"] += 1
        item["sum_grad_dot"] += row["grad_dot"]
        item["sum_cosine_score"] += row["cosine_score"]
        item["sum_benefit_score"] += row["benefit_score"]
        item["sum_loss_change_score"] += row["loss_change_score"]

    final_rows: List[Dict[str, Any]] = []
    for item in summary.values():
        denominator = max(item["num_samples"], 1)
        item["mean_grad_dot"] = item["sum_grad_dot"] / denominator
        item["mean_cosine_score"] = item["sum_cosine_score"] / denominator
        item["mean_benefit_score"] = item["sum_benefit_score"] / denominator
        item["mean_loss_change_score"] = item["sum_loss_change_score"] / denominator
        final_rows.append(item)

    final_rows.sort(key=lambda row: row["sum_benefit_score"], reverse=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(final_rows[0].keys()) if final_rows else [])
        if final_rows:
            writer.writeheader()
            writer.writerows(final_rows)
        handle.flush()
        os.fsync(handle.fileno())
    tmp_path.replace(path)


def _write_progress_metadata(
    path: Path,
    config: ScoringConfig,
    test_metadata: Dict[str, Any],
    num_scored_train_samples: int,
    total_train_samples: int,
    resumed_from_existing: int,
) -> None:
    _write_json(
        path,
        {
            "config": config.__dict__,
            "test_metadata": test_metadata,
            "num_scored_train_samples": num_scored_train_samples,
            "total_train_samples": total_train_samples,
            "remaining_train_samples": max(total_train_samples - num_scored_train_samples, 0),
            "resumed_from_existing": resumed_from_existing,
            "world_size": _get_world_size(),
        },
    )


def run_scoring(config: ScoringConfig) -> None:
    seed_everything(config.seed)
    output_dir = Path(config.output_dir)
    if _is_main_process() or int(os.environ.get("RANK", "0")) == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    runtime_device = _init_distributed_and_device(config)

    tokenizer = AutoTokenizer.from_pretrained(config.model_path, trust_remote_code=config.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "trust_remote_code": config.trust_remote_code,
        "torch_dtype": _resolve_torch_dtype(config.dtype),
    }
    if config.tensor_parallel and _get_world_size() > 1:
        model_kwargs["tp_plan"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(config.model_path, **model_kwargs)
    _log(f"Using device: {runtime_device}")
    if not (config.tensor_parallel and _get_world_size() > 1):
        model.to(runtime_device)
    config.device = runtime_device
    model.eval()
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        _log("Enabled gradient checkpointing")

    selected_parameter_names = _build_selected_parameter_names(model, config)
    total_trainable = sum(1 for _ in _iter_named_trainable_parameters(model))
    selected_trainable = sum(1 for _ in _iter_named_trainable_parameters(model, selected_parameter_names))
    _log(f"Trainable parameter tensors used for scoring: {selected_trainable}/{total_trainable}")

    test_examples = materialize_test_examples(
        config.test_path,
        sample_size=config.sample_size_test,
        seed=config.seed,
    )
    _log(f"Loaded {len(test_examples)} test examples")
    test_gradient, test_metadata = build_test_gradient(model, tokenizer, config, test_examples, selected_parameter_names)
    test_grad_norm = float(test_metadata["test_grad_norm"])

    sample_scores_path = output_dir / "sample_scores.jsonl"
    dataset_scores_path = output_dir / "dataset_scores.csv"
    run_metadata_path = output_dir / "run_metadata.json"

    train_specs = json.loads(Path(config.train_sources_path).read_text(encoding="utf-8"))
    total_train_samples = sum(int(spec["sample_size"]) for spec in train_specs)
    existing_rows = _load_existing_sample_scores(sample_scores_path) if config.resume else []
    completed_keys = {_sample_key(row) for row in existing_rows}
    train_rows: List[Dict[str, Any]] = list(existing_rows)
    resumed_from_existing = len(existing_rows)

    if _is_main_process() and existing_rows:
        _log(f"Resume enabled: found {len(existing_rows)} completed train samples in {sample_scores_path}")
        _write_dataset_summary(dataset_scores_path, train_rows)
        _write_progress_metadata(
            run_metadata_path,
            config=config,
            test_metadata=test_metadata,
            num_scored_train_samples=len(train_rows),
            total_train_samples=total_train_samples,
            resumed_from_existing=resumed_from_existing,
        )

    _log(f"Scoring {total_train_samples} sampled train examples across {len(train_specs)} sources")
    start_time = time.time()
    for example_idx, example in enumerate(iter_sampled_train_examples(train_specs, base_seed=config.seed), start=1):
        sample_key = _sample_key(example)
        if sample_key in completed_keys:
            if _is_main_process() and (example_idx <= 5 or example_idx % 50 == 0):
                _log(
                    f"Skipping completed train example {example_idx}/{total_train_samples}: "
                    f"{example['source_name']}#{example['source_local_index']}"
                )
            continue

        row = score_train_example(
            model,
            tokenizer,
            config,
            test_gradient,
            test_grad_norm,
            example,
            selected_parameter_names,
        )
        train_rows.append(row)
        completed_keys.add(sample_key)

        if _is_main_process():
            _append_sample_score(sample_scores_path, row)
            _write_dataset_summary(dataset_scores_path, train_rows)
            _write_progress_metadata(
                run_metadata_path,
                config=config,
                test_metadata=test_metadata,
                num_scored_train_samples=len(train_rows),
                total_train_samples=total_train_samples,
                resumed_from_existing=resumed_from_existing,
            )
            elapsed = time.time() - start_time
            _log(
                f"Scored train example {example_idx}/{total_train_samples}: "
                f"{example['source_name']}#{example['source_local_index']} "
                f"(elapsed {elapsed:.1f}s, completed {len(train_rows)}/{total_train_samples})"
            )

    if _is_main_process():
        _write_dataset_summary(dataset_scores_path, train_rows)
        _write_progress_metadata(
            run_metadata_path,
            config=config,
            test_metadata=test_metadata,
            num_scored_train_samples=len(train_rows),
            total_train_samples=total_train_samples,
            resumed_from_existing=resumed_from_existing,
        )

    if _is_distributed():
        dist.barrier()
        dist.destroy_process_group()
