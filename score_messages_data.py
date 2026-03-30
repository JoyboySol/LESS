from __future__ import annotations

import argparse

from less_scoring.score import ScoringConfig, run_scoring


def parse_args() -> ScoringConfig:
    parser = argparse.ArgumentParser(description="First-order instruction data scoring for messages datasets.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-sources-path", required=True, help="JSON file with [{'name','path','sample_size'}].")
    parser.add_argument("--test-path", required=True, help="Test dataset file or directory. Must contain messages.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--test-batch-size", type=int, default=1)
    parser.add_argument("--sample-size-test", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1.0)
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "fp32", "float16", "fp16", "bfloat16", "bf16"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gradient-storage-device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--gradient-storage-dtype",
        default="float32",
        choices=["float32", "fp32", "float16", "fp16", "bfloat16", "bf16"],
    )
    parser.add_argument("--last-n-layers", type=int, default=None)
    parser.add_argument(
        "--parameter-name-patterns",
        nargs="*",
        default=(),
        help="Optional substrings to keep only matching parameter names for scoring.",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--tensor-parallel", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-trust-remote-code", action="store_true")
    args = parser.parse_args()

    return ScoringConfig(
        model_path=args.model_path,
        train_sources_path=args.train_sources_path,
        test_path=args.test_path,
        output_dir=args.output_dir,
        max_length=args.max_length,
        test_batch_size=args.test_batch_size,
        seed=args.seed,
        sample_size_test=args.sample_size_test,
        learning_rate=args.learning_rate,
        trust_remote_code=not args.no_trust_remote_code,
        dtype=args.dtype,
        device=args.device,
        gradient_storage_device=args.gradient_storage_device,
        gradient_storage_dtype=args.gradient_storage_dtype,
        last_n_layers=args.last_n_layers,
        parameter_name_patterns=tuple(args.parameter_name_patterns),
        gradient_checkpointing=args.gradient_checkpointing,
        tensor_parallel=args.tensor_parallel,
        resume=not args.no_resume,
    )


def main() -> None:
    config = parse_args()
    run_scoring(config)


if __name__ == "__main__":
    main()
