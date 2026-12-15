"""Point d'entrée local du banc du notebook 09."""

import argparse
from pathlib import Path

import yaml

from src.agent import generation, models
from src.agent.benchmark import Experiment, run_experiment


def read_config(root: Path):
    values = yaml.safe_load((root / "configs" / "agent.yaml").read_text(encoding="utf-8-sig"))
    return {
        **{key: value for key, value in values.items() if key != "models"},
        "model_names": tuple(values["models"]),
        "methods": tuple(values["methods"]),
        "hybrid_adapters": tuple(values["hybrid_adapters"]),
    }


def main():
    root = Path(__file__).resolve().parents[2]
    config = read_config(root)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "quick", "full"))
    parser.add_argument("--models", dest="model_names", nargs="*", choices=tuple(models.MODEL_LABELS))
    parser.add_argument("--methods", nargs="+", choices=tuple(generation.METHODS))
    parser.add_argument("--hybrid", dest="hybrid_adapters", nargs="+", choices=tuple(models.HYBRID_LABELS))
    parser.add_argument("--development", action="store_true", default=None)
    parser.add_argument("--prompt-variant", choices=generation.PROMPT_VARIANTS)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--max-agent-iterations", type=int)
    parser.add_argument("--device")
    parser.add_argument("--offline", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=None)
    values = {key: tuple(value) if isinstance(value, list) else value
              for key, value in vars(parser.parse_args()).items() if value is not None}
    run = run_experiment(Experiment(**(config | values)), root, progress=lambda text: print(text, flush=True))
    print(run.predictions_path.relative_to(root))
    print(run.metrics_path.relative_to(root))
    if run.data["model_errors"] or sum(row["measured"] for row in run.data["summaries"]) != run.planned:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
