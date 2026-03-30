from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List

from datasets import concatenate_datasets, load_dataset


SUPPORTED_SUFFIXES = {".json", ".jsonl", ".parquet"}


def load_source_specs(spec_path: str | Path) -> List[Dict[str, Any]]:
    with Path(spec_path).open("r", encoding="utf-8") as handle:
        specs = json.load(handle)
    if not isinstance(specs, list):
        raise ValueError("Source spec must be a JSON list.")
    return specs


def _collect_files(path: Path) -> List[Path]:
    if path.is_file():
        if path.suffix not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported file format: {path}")
        return [path]

    files = sorted(
        file_path
        for file_path in path.rglob("*")
        if file_path.is_file() and file_path.suffix in SUPPORTED_SUFFIXES
    )
    if not files:
        raise ValueError(f"No supported dataset files found under {path}")
    return files


def _load_single_file(file_path: Path):
    suffix = file_path.suffix
    if suffix in {".json", ".jsonl"}:
        return load_dataset("json", data_files=str(file_path), split="train")
    if suffix == ".parquet":
        return load_dataset("parquet", data_files=str(file_path), split="train")
    raise ValueError(f"Unsupported dataset file: {file_path}")


def load_dataset_from_path(path: str | Path):
    files = _collect_files(Path(path))
    if len(files) == 1:
        return _load_single_file(files[0])

    suffixes = {file_path.suffix for file_path in files}
    if len(suffixes) != 1:
        datasets_list = [_load_single_file(file_path) for file_path in files]
        return concatenate_datasets(datasets_list)

    suffix = next(iter(suffixes))
    data_files = [str(file_path) for file_path in files]
    if suffix in {".json", ".jsonl"}:
        return load_dataset("json", data_files=data_files, split="train")
    if suffix == ".parquet":
        return load_dataset("parquet", data_files=data_files, split="train")
    raise ValueError(f"Unsupported dataset suffixes: {sorted(suffixes)}")


def load_minimal_dataset_for_sampling(
    path: str | Path,
    sample_size: int,
    seed: int,
    oversample_factor: int = 8,
):
    files = _collect_files(Path(path))
    if len(files) == 1:
        return _load_single_file(files[0])

    shuffled_files = list(files)
    random.Random(seed).shuffle(shuffled_files)
    target_rows = max(sample_size * oversample_factor, sample_size)

    datasets_list = []
    loaded_rows = 0
    for file_path in shuffled_files:
        dataset = _load_single_file(file_path)
        datasets_list.append(dataset)
        loaded_rows += len(dataset)
        if loaded_rows >= target_rows:
            break

    if not datasets_list:
        raise ValueError(f"Unable to load any dataset shards from {path}")
    if len(datasets_list) == 1:
        return datasets_list[0]
    return concatenate_datasets(datasets_list)


def sample_dataset(dataset, sample_size: int, seed: int):
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if len(dataset) <= sample_size:
        return dataset
    return dataset.shuffle(seed=seed).select(range(sample_size))


def ensure_messages(example: Dict[str, Any]) -> List[Dict[str, Any]]:
    messages = example.get("messages")
    if not isinstance(messages, list):
        raise ValueError("Each example must contain a 'messages' list.")
    return messages


def iter_sampled_train_examples(source_specs: Iterable[Dict[str, Any]], base_seed: int):
    for source_idx, spec in enumerate(source_specs):
        name = spec["name"]
        path = spec["path"]
        sample_size = int(spec["sample_size"])
        dataset = load_minimal_dataset_for_sampling(path, sample_size=sample_size, seed=base_seed + source_idx)
        sampled = sample_dataset(dataset, sample_size=sample_size, seed=base_seed + source_idx)
        for local_idx, example in enumerate(sampled):
            yield {
                "source_name": name,
                "source_path": path,
                "source_local_index": local_idx,
                "messages": ensure_messages(example),
                "raw_example": example,
            }


def materialize_test_examples(test_path: str | Path, sample_size: int | None = None, seed: int = 42):
    dataset = load_dataset_from_path(test_path)
    if sample_size is not None:
        dataset = sample_dataset(dataset, sample_size=sample_size, seed=seed)
    return [{"messages": ensure_messages(example), "raw_example": example} for example in dataset]


def safe_json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def seed_everything(seed: int) -> None:
    random.seed(seed)
