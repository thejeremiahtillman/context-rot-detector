#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

from src.harness import run_eval
from src.models import AnthropicModel, OpenAIModel, SyntheticDecayModel
from src.probes import PROBES
from src.plot import plot_results
from src.rot_detector import detect_rot_point

DEFAULT_DEPTHS = [500, 2000, 5000, 10000, 20000, 35000, 50000]


def build_model(name: str):
    if name == "anthropic":
        return AnthropicModel()
    if name == "openai":
        return OpenAIModel()
    if name == "synthetic":
        return SyntheticDecayModel(PROBES, decay_start=8000, decay_span=15000, seed=42)
    raise ValueError(f"unknown model: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="context-rot-detector")
    parser.add_argument("--model", choices=["anthropic", "openai", "synthetic"], default="synthetic")
    parser.add_argument("--depths", type=str, default=",".join(str(d) for d in DEFAULT_DEPTHS))
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--out", type=str, default="report")
    args = parser.parse_args()

    if args.model in ("anthropic", "openai") and not os.environ.get(
        "ANTHROPIC_API_KEY" if args.model == "anthropic" else "OPENAI_API_KEY"
    ):
        print(
            f"No API key set for --model {args.model}; falling back to --model synthetic "
            "(a controllable test double, not a real model — see README)."
        )
        args.model = "synthetic"

    model = build_model(args.model)
    depths = [int(d) for d in args.depths.split(",")]

    results = run_eval(model, PROBES, depths, trials_per_depth=args.trials)
    rot_point = detect_rot_point(results, threshold=args.threshold)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "results.json").write_text(json.dumps({"model": args.model, "results": results, "rot_point": rot_point}, indent=2))
    plot_results(results, rot_point, args.threshold, str(out_dir / "context_rot.png"))

    print(f"model: {args.model}")
    for r in results:
        print(f"  depth ~{int(r['depth']):>6}  accuracy {r['accuracy']:.2f}")
    print(f"rot point: {rot_point}")
    print(f"wrote {out_dir / 'results.json'} and {out_dir / 'context_rot.png'}")


if __name__ == "__main__":
    main()
