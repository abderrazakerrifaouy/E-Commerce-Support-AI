"""Benchmark du modèle BF16 final avec Transformers et le serveur vLLM du projet."""

import argparse
import csv
import gc
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean, quantiles
from threading import Event
from time import perf_counter

from src.inference import (
    FINAL_MODEL_DIR,
    VLLM_CONFIG_PATH,
    TimedGeneration,
    VLLMClient,
    _assert_vllm_port_available,
    _read_json,
    _write_json,
    inspect_final_model,
    measure_transformers_batch,
    start_vllm_server,
    stop_vllm_server,
    vllm_base_url,
    vllm_environment,
)

RESULTS_DIR = FINAL_MODEL_DIR.parents[1] / "results"
TASKS = (
    "How can I see my delivery status if I only have the order confirmation?",
    "I received a damaged item. What should I prepare before contacting the store?",
    "My payment is pending and I have no confirmation email. What should I check?",
    "Where can I find my invoice after I changed the email address on my account?",
    "I need to correct my shipping address. The dispatch status is unknown. What are my options?",
    "I returned my order. How can I check if the refund has been recorded?",
    "I cannot sign in and no longer have access to my old email. How do I contact support?",
    "I placed two orders by mistake. One might already have shipped. How can I check whether I can cancel it?",
)
GroupMeasure = Callable[[list[str], int, float], list[TimedGeneration]]
MemoryReader = Callable[[], int]


@contextmanager
def _gpu_memory(enabled: bool) -> Iterator[MemoryReader | None]:
    if not enabled:
        yield None
        return

    import pynvml
    import torch

    uuid = str(torch.cuda.get_device_properties(0).uuid)
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else f"GPU-{uuid}")

        def read_used_bytes() -> int:
            return int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)

        yield read_used_bytes
    finally:
        pynvml.nvmlShutdown()


@contextmanager
def _sample_peak(read_memory: MemoryReader | None) -> Iterator[list[int]]:
    if read_memory is None:
        yield []
        return

    samples = [read_memory()]
    done = Event()

    def collect() -> None:
        while not done.wait(0.05):
            samples.append(read_memory())

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(collect)
        try:
            yield samples
        finally:
            done.set()
        future.result()
    samples.append(read_memory())


def _prompts(count: int, concurrency: int, *, warmup: bool = False) -> list[str]:
    prefix = "WARM" if warmup else "DEMO"
    return [f"Order reference {prefix}-{concurrency:02d}-{i:04d}. {TASKS[i % len(TASKS)]}" for i in range(count)]


def _scenario(
    engine: str, measure: GroupMeasure, prompts: list[str], concurrency: int, max_tokens: int,
    read_memory: MemoryReader | None, idle_bytes: int | None, warmup_tokens: int,
) -> tuple[dict, list[dict]]:
    measure(_prompts(concurrency, concurrency, warmup=True), warmup_tokens, perf_counter())
    ready_bytes = read_memory() if read_memory else None
    rows, wave_seconds = [], []
    with _sample_peak(read_memory) as memory_samples:
        for offset in range(0, len(prompts), concurrency):
            group = prompts[offset:offset + concurrency]
            started = perf_counter()
            results = measure(group, max_tokens, started)
            wave_seconds.append(perf_counter() - started)
            for index, (prompt, result) in enumerate(zip(group, results, strict=True), start=offset):
                rows.append({
                    "engine": engine, "concurrency": concurrency, "index": index, "instruction": prompt,
                    "prompt_tokens": len(result.prompt_token_ids),
                    "prompt_sha256": sha256(str(result.prompt_token_ids).encode()).hexdigest(),
                    "generated_tokens": result.generated_tokens,
                    "ttft_seconds": result.ttft_seconds, "latency_seconds": result.latency_seconds,
                })
    seconds = sum(wave_seconds)
    tokens = sum(row["generated_tokens"] for row in rows)
    peak_bytes = max(memory_samples) if memory_samples else None
    summary = {
        "engine": engine, "concurrency": concurrency, "requests": len(rows), "seconds": seconds,
        "generated_tokens": tokens, "tokens_per_second": tokens / seconds, "requests_per_second": len(rows) / seconds,
        "gpu_idle_bytes": idle_bytes, "gpu_ready_bytes": ready_bytes, "gpu_peak_bytes": peak_bytes,
    }
    for field in ("latency_seconds", "ttft_seconds"):
        values = [row[field] for row in rows]
        summary[f"mean_{field}"] = mean(values)
        summary[f"p95_{field}"] = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
    return summary, rows


def _transformers_benchmark(
    directory: Path, *, request: dict, device: str, run_scenarios: Callable,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, dtype=torch.bfloat16,
                                               device_map={"": device}, use_safetensors=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, fix_mistral_regex=False)

    def measure(prompts: list[str], limit: int, started: float) -> list[TimedGeneration]:
        return measure_transformers_batch(prompts, model, tokenizer, system_message=request["messages"][0],
                                          stop_tokens=request["stop_token_ids"], max_tokens=limit, started=started)

    try:
        run_scenarios("transformers", measure)
    finally:
        del model, tokenizer
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


def _compare_prompts(rows: list[dict]) -> None:
    by_engine = {
        engine: {(row["concurrency"], row["index"]): row["prompt_sha256"] for row in rows if row["engine"] == engine}
        for engine in ("transformers", "vllm")
    }
    if by_engine["transformers"] != by_engine["vllm"]:
        raise RuntimeError("Transformers et vLLM n’ont pas généré à partir des mêmes tokens de prompt.")


def run_inference_benchmark(
    model_dir: str | Path = FINAL_MODEL_DIR, *, results_dir: str | Path = RESULTS_DIR, cpu_preview: bool = False,
) -> dict:
    """Exécute le benchmark CUDA, ou un diagnostic CPU Transformers de périmètre distinct."""
    from yaml import safe_load

    directory, root = Path(model_dir).resolve(), Path(results_dir)
    manifest = inspect_final_model(directory)
    environment = vllm_environment()
    if not cpu_preview and not environment["can_serve"]:
        raise RuntimeError("Le benchmark comparatif exige le noyau Linux vLLM avec un GPU CUDA BF16.")
    profile = safe_load(VLLM_CONFIG_PATH.read_text(encoding="utf-8"))
    concurrent_levels = (1, 2) if cpu_preview else (1, 4, 8)
    requests_per_level = 2 if cpu_preview else 16
    max_tokens = 16 if cpu_preview else manifest["request"]["max_tokens"]
    warmup_tokens = 4 if cpu_preview else max_tokens
    summaries, rows = [], []

    if not cpu_preview:
        _assert_vllm_port_available(vllm_base_url(profile))

    with _gpu_memory(not cpu_preview) as read_memory:
        idle = read_memory() if read_memory is not None else None

        def run_scenarios(engine: str, measure: GroupMeasure) -> None:
            for concurrency in concurrent_levels:
                print(f"{engine} · {concurrency} simultanées · {requests_per_level} demandes", flush=True)
                result, requests = _scenario(
                    engine, measure, _prompts(requests_per_level, concurrency), concurrency, max_tokens,
                    read_memory, idle, warmup_tokens,
                )
                summaries.append(result)
                rows.extend(requests)

        _transformers_benchmark(directory, request=manifest["request"], device="cpu" if cpu_preview else "cuda:0",
                                run_scenarios=run_scenarios)

        if not cpu_preview:
            idle = read_memory()
            client = VLLMClient(vllm_base_url(profile), model_dir=directory, model_name=profile["served-model-name"])
            process = start_vllm_server(directory)
            try:
                with ThreadPoolExecutor(max_workers=max(concurrent_levels)) as executor:
                    def measure_vllm(prompts: list[str], limit: int, started: float) -> list[TimedGeneration]:
                        futures = [executor.submit(client.measure_chat, prompt, max_tokens=limit, started=started)
                                   for prompt in prompts]
                        return [future.result() for future in futures]

                    run_scenarios("vllm", measure_vllm)
            finally:
                stop_vllm_server(process)
            _compare_prompts(rows)

    report = {
        "scope": "cpu_preview" if cpu_preview else "cuda_comparison",
        "measurement_device": "cpu" if cpu_preview else "cuda:0",
        "model": manifest["source"], "dtype": manifest["precision"], "environment": environment,
        "transformers_version": version("transformers"),
        "protocol": {
            "temperature": manifest["request"]["temperature"], "max_new_tokens": max_tokens,
            "stop_token_ids": manifest["request"]["stop_token_ids"], "warmup_new_tokens": warmup_tokens,
            "requests_per_level": requests_per_level, "concurrencies": list(concurrent_levels),
            "transformers_timing": "local_fixed_batches_until_last_token",
            "vllm_timing": None if cpu_preview else "localhost_http_sse_until_done",
            "vllm_profile": None if cpu_preview else {key: profile[key] for key in (
                "max-model-len", "gpu-memory-utilization", "max-num-seqs", "max-num-batched-tokens",
                "enable-prefix-caching", "enable-chunked-prefill",
            )},
            "gpu_probe": None if cpu_preview else {"source": "NVML device used memory", "interval_ms": 50},
        },
        "summary": summaries, "requests": rows,
    }
    metrics = root / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    stem = "inference_benchmark_cpu_preview" if cpu_preview else "inference_benchmark"
    _write_json(metrics / f"{stem}.json", report)
    with (metrics / f"{stem}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return report


def plot_inference_benchmark(metrics_path: str | Path, plots_dir: str | Path = RESULTS_DIR / "plots") -> Path:
    """Génère les graphiques avec Matplotlib dans l’environnement racine du projet."""
    from matplotlib.figure import Figure

    source = Path(metrics_path)
    report = _read_json(source)
    summaries = report["summary"]
    cpu_preview = report["scope"] == "cpu_preview"
    by_engine = {name: [row for row in summaries if row["engine"] == name] for name in ("transformers", "vllm")}
    levels = report["protocol"]["concurrencies"]
    figure = Figure(figsize=(13, 7.8) if not cpu_preview else (10, 7), layout="constrained")
    axes = figure.subplots(2, 2 if cpu_preview else 3).flat
    figure.suptitle("Diagnostic Transformers · CPU" if cpu_preview else
                   f"Transformers et vLLM · {report['environment']['gpu']}")
    panels = [
        ("Latence moyenne", "mean_latency_seconds", "s"),
        ("TTFT moyen", "mean_ttft_seconds", "s"),
        ("Débit de génération", "tokens_per_second", "tokens / s"),
        ("Débit de requêtes", "requests_per_second", "requêtes / s"),
    ]
    if not cpu_preview:
        panels.append(("Pic VRAM au-dessus du repos", "gpu_peak_bytes", "Gio"))
    colors = {"transformers": "#315979", "vllm": "#32856e"}
    for axis, (title, field, unit) in zip(axes, panels):
        for engine, rows in by_engine.items():
            if rows:
                values = [(row[field] - row["gpu_idle_bytes"]) / 2**30 if field == "gpu_peak_bytes"
                          else row[field] for row in rows]
                axis.plot([row["concurrency"] for row in rows], values, "o-", color=colors[engine],
                          label="Transformers" if engine == "transformers" else "vLLM")
        axis.set(title=title, ylabel=unit, xlabel="Requêtes simultanées", xticks=levels)
        axis.grid(axis="y", alpha=0.2)
    figure.axes[0].legend(frameon=False)

    if not cpu_preview:
        axis = figure.axes[-1]
        pairs = list(zip(by_engine["transformers"], by_engine["vllm"], strict=True))
        axis.plot(levels, [base["mean_latency_seconds"] / vllm["mean_latency_seconds"] for base, vllm in pairs],
                  "o-", label="Accélération latence", color="#ba6942")
        axis.plot(levels, [vllm["tokens_per_second"] / base["tokens_per_second"] for base, vllm in pairs],
                  "s-", label="Gain tokens / s", color="#66478a")
        axis.axhline(1, color="0.5", linestyle="--", linewidth=1)
        axis.set(title="Rapports vLLM / référence", ylabel="Facteur", xlabel="Requêtes simultanées", xticks=levels)
        axis.legend(frameon=False)
        axis.grid(axis="y", alpha=0.2)

    path = Path(plots_dir) / f"{source.stem}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparer l’inférence Transformers et vLLM sur le modèle final")
    parser.add_argument("--cpu-preview", action="store_true", help="Exécuter le diagnostic Transformers local")
    parser.add_argument("--model-dir", type=Path, default=FINAL_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--plot", type=Path, metavar="METRICS_JSON", help="Tracer un rapport déjà généré")
    args = parser.parse_args()
    if args.plot is not None:
        print(plot_inference_benchmark(args.plot, args.results_dir / "plots"))
        return
    report = run_inference_benchmark(args.model_dir, results_dir=args.results_dir, cpu_preview=args.cpu_preview)
    for summary in report["summary"]:
        print(f"{summary['engine']} ×{summary['concurrency']} · {summary['tokens_per_second']:.2f} tokens/s · "
              f"TTFT moyen {summary['mean_ttft_seconds']:.3f} s")


if __name__ == "__main__":
    main()
