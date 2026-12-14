"""Benchmark du modèle BF16 final avec Transformers et le serveur vLLM du projet."""

import argparse
import csv
import gc
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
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
    load_vllm_config,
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
@dataclass(frozen=True)
class RequestFailure:
    reason: str


GroupMeasure = Callable[[list[str], int, float], list[TimedGeneration | RequestFailure]]
GPUReader = Callable[[], tuple[int, int | None]]


@contextmanager
def _gpu_monitor(enabled: bool, environment: dict) -> Iterator[GPUReader | None]:
    if not enabled:
        yield None
        return

    import pynvml
    uuid = environment["gpu_uuid"]
    if not uuid:
        raise RuntimeError("Impossible d’identifier le GPU CUDA dans NVML.")
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else f"GPU-{uuid}")
        environment["nvidia_driver"] = pynvml.nvmlSystemGetDriverVersion()

        def read_gpu() -> tuple[int, int | None]:
            used = int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
            try:
                utilization = int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            except pynvml.NVMLError_NotSupported:
                utilization = None
            return used, utilization

        yield read_gpu
    finally:
        pynvml.nvmlShutdown()


@contextmanager
def _sample_gpu(read_gpu: GPUReader | None) -> Iterator[list[tuple[int, int | None]]]:
    if read_gpu is None:
        yield []
        return

    samples = [read_gpu()]
    done = Event()

    def collect() -> None:
        while not done.wait(0.05):
            samples.append(read_gpu())

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(collect)
        try:
            yield samples
        finally:
            done.set()
        future.result()
    samples.append(read_gpu())


def _prompts(count: int, concurrency: int, *, warmup: bool = False) -> list[str]:
    prefix = "WARM" if warmup else "DEMO"
    return [f"Order reference {prefix}-{concurrency:02d}-{i:04d}. {TASKS[i % len(TASKS)]}" for i in range(count)]


def _scenario(
    engine: str, measure: GroupMeasure, prompts: list[str], concurrency: int, max_tokens: int,
    read_gpu: GPUReader | None, idle_bytes: int | None, warmup_tokens: int,
) -> tuple[dict, list[dict]]:
    warmup = measure(_prompts(concurrency, concurrency, warmup=True), warmup_tokens, perf_counter())
    warmup_failures = [result.reason for result in warmup if isinstance(result, RequestFailure)]
    ready_bytes = read_gpu()[0] if read_gpu else None
    rows, wave_seconds = [], []
    with _sample_gpu(read_gpu) as samples:
        for offset in range(0, len(prompts), concurrency):
            group = prompts[offset:offset + concurrency]
            started = perf_counter()
            results = measure(group, max_tokens, started)
            wave_seconds.append(perf_counter() - started)
            for index, (prompt, result) in enumerate(zip(group, results, strict=True), start=offset):
                row = {"engine": engine, "concurrency": concurrency, "index": index, "instruction": prompt}
                if isinstance(result, RequestFailure):
                    rows.append({**row, "success": False, "error": result.reason})
                    continue
                last = result.last_token_seconds
                rows.append({**row, "success": True,
                    "prompt_tokens": len(result.prompt_token_ids),
                    "prompt_sha256": sha256(str(result.prompt_token_ids).encode()).hexdigest(),
                    "generated_tokens": result.generated_tokens,
                    "ttft_seconds": result.ttft_seconds, "latency_seconds": result.latency_seconds,
                    "tpot_seconds": ((last - result.ttft_seconds) / (result.generated_tokens - 1)
                                     if last is not None and result.generated_tokens > 1 else None),
                })
    seconds = sum(wave_seconds)
    successes = [row for row in rows if row["success"]]
    tokens = sum(row["generated_tokens"] for row in successes)
    utilization = [percent for _, percent in samples if percent is not None]
    summary = {
        "engine": engine, "concurrency": concurrency, "requests": len(rows), "seconds": seconds,
        "requests_succeeded": len(successes), "requests_failed": len(rows) - len(successes),
        "warmup_requests_failed": len(warmup_failures), "warmup_errors": sorted(set(warmup_failures)),
        "generated_tokens": tokens, "tokens_per_second": tokens / seconds,
        "requests_per_second": len(successes) / seconds,
        "gpu_idle_bytes": idle_bytes, "gpu_ready_bytes": ready_bytes,
        "gpu_peak_bytes": max((used for used, _ in samples), default=None),
        "mean_gpu_utilization_percent": mean(utilization) if utilization else None,
        "peak_gpu_utilization_percent": max(utilization, default=None),
    }
    for field in ("latency_seconds", "ttft_seconds", "tpot_seconds"):
        values = [row[field] for row in successes if row[field] is not None]
        summary[f"mean_{field}"] = mean(values) if values else None
        percentiles = quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
        for percentile in (50, 95, 99):
            summary[f"p{percentile}_{field}"] = percentiles[percentile - 1] if values else None
    return summary, rows


def _transformers_benchmark(
    directory: Path, *, request: dict, device: str, run_scenarios: Callable,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, dtype=torch.bfloat16,
                                               device_map={"": device}, use_safetensors=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, fix_mistral_regex=False)

    def measure(prompts: list[str], limit: int, started: float) -> list[TimedGeneration | RequestFailure]:
        try:
            return measure_transformers_batch(
                prompts, model, tokenizer, system_message=request["messages"][0], temperature=request["temperature"],
                stop_tokens=request["stop_token_ids"], max_tokens=limit, started=started,
            )
        except torch.cuda.OutOfMemoryError:
            pass
        # Leave the exception handler so its traceback no longer holds GPU tensors.
        torch.cuda.empty_cache()
        return [RequestFailure("CUDA out of memory")] * len(prompts)

    try:
        run_scenarios("transformers", measure)
    finally:
        del model, tokenizer
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


def _compare_prompts(rows: list[dict]) -> None:
    by_engine = {
        engine: {(row["concurrency"], row["index"]): row["prompt_sha256"] for row in rows
                 if row["engine"] == engine and "prompt_sha256" in row}
        for engine in ("transformers", "vllm")
    }
    baseline, target = by_engine["transformers"], by_engine["vllm"]
    if any(baseline[key] != target[key] for key in baseline.keys() & target.keys()):
        raise RuntimeError("Transformers et vLLM n’ont pas généré à partir des mêmes tokens de prompt.")


def run_inference_benchmark(
    model_dir: str | Path = FINAL_MODEL_DIR, *, results_dir: str | Path = RESULTS_DIR, cpu_preview: bool = False,
    profile: str = "smoke", max_concurrency: int = 32, config_path: str | Path = VLLM_CONFIG_PATH,
    save_results: bool = True,
) -> dict:
    """Exécute le benchmark CUDA, ou un diagnostic CPU Transformers de périmètre distinct."""
    import requests

    if profile not in ("smoke", "full") or max_concurrency not in (1, 4, 8, 16, 32):
        raise ValueError("Choisissez smoke ou full et une concurrence maximale parmi 1, 4, 8, 16, 32.")
    directory = Path(model_dir).resolve()
    manifest = inspect_final_model(directory)
    environment = vllm_environment()
    if not cpu_preview and not environment["can_serve"]:
        raise RuntimeError("Le benchmark comparatif exige le noyau Linux vLLM avec un GPU CUDA BF16.")
    config = load_vllm_config(config_path)
    request = {**manifest["request"], "temperature": config["temperature"]}
    system_message = next(message for message in request["messages"] if message["role"] == "system")
    levels = (1, 4) if profile == "smoke" else (1, 4, 8, 16, 32)
    concurrent_levels = (1, 2) if cpu_preview else tuple(level for level in levels if level <= max_concurrency)
    quick = cpu_preview or profile == "smoke"
    requests_per_level = 2 if cpu_preview else (4 if quick else 64)
    max_tokens = min(config["max-tokens"], 16) if quick else config["max-tokens"]
    warmup_tokens = min(4, max_tokens) if quick else max_tokens
    run_date = datetime.now(timezone.utc).isoformat()
    summaries, rows = [], []
    startup_error = None

    if not cpu_preview:
        _assert_vllm_port_available(vllm_base_url(config))

    with _gpu_monitor(not cpu_preview, environment) as read_gpu:
        idle = read_gpu()[0] if read_gpu else None

        def run_scenarios(engine: str, measure: GroupMeasure) -> None:
            for concurrency in concurrent_levels:
                print(f"{engine} · {concurrency} simultanées · {requests_per_level} demandes", flush=True)
                result, requests = _scenario(
                    engine, measure, _prompts(requests_per_level, concurrency), concurrency, max_tokens,
                    read_gpu, idle, warmup_tokens,
                )
                summaries.append(result)
                rows.extend(requests)

        _transformers_benchmark(directory, request=request, device="cpu" if cpu_preview else "cuda:0",
                                run_scenarios=run_scenarios)

        if not cpu_preview:
            idle = read_gpu()[0]
            client = VLLMClient.from_config(config, model_dir=directory)
            try:
                process = start_vllm_server(directory, config_path=config_path)
            except (OSError, RuntimeError, requests.RequestException) as error:
                startup_error = str(error)
            else:
                try:
                    with ThreadPoolExecutor(max_workers=max(concurrent_levels)) as executor:
                        def measure_one(prompt: str, limit: int, started: float) -> TimedGeneration | RequestFailure:
                            try:
                                return client.measure_chat(prompt, max_tokens=limit, started=started)
                            except requests.HTTPError as error:
                                return RequestFailure(f"HTTP {error.response.status_code}: {error.response.text[:300]}")
                            except (requests.RequestException, RuntimeError, ValueError) as error:
                                return RequestFailure(f"{type(error).__name__}: {error}")

                        def measure_vllm(prompts: list[str], limit: int, started: float):
                            futures = [executor.submit(measure_one, prompt, limit, started) for prompt in prompts]
                            return [future.result() for future in futures]

                        run_scenarios("vllm", measure_vllm)
                finally:
                    stop_vllm_server(process)
                _compare_prompts(rows)

    speedups = []
    by_level = {(row["engine"], row["concurrency"]): row for row in summaries}
    for level in concurrent_levels:
        base = by_level.get(("transformers", level))
        target = by_level.get(("vllm", level))
        factors = {"latency_speedup": None, "tokens_per_second_speedup": None, "requests_per_second_speedup": None}
        if base and target and all(not row["requests_failed"] and not row["warmup_requests_failed"]
                                   for row in (base, target)):
            factors = {
                "latency_speedup": base["mean_latency_seconds"] / target["mean_latency_seconds"],
                "tokens_per_second_speedup": target["tokens_per_second"] / base["tokens_per_second"],
                "requests_per_second_speedup": target["requests_per_second"] / base["requests_per_second"],
            }
        if not cpu_preview:
            speedups.append({"concurrency": level, **factors})
        for row in (base, target):
            if row is not None:
                row.update(factors)
    report = {
        "scope": "cpu_preview" if cpu_preview else "cuda_comparison",
        "profile": "cpu_preview" if cpu_preview else profile, "started_at_utc": run_date,
        "status": "partial" if startup_error or any(row["requests_failed"] or row["warmup_requests_failed"]
                                                    for row in summaries) else "complete",
        "vllm_startup_error": startup_error,
        "measurement_device": "cpu" if cpu_preview else "cuda:0",
        "model": manifest["source"], "dtype": manifest["precision"], "environment": environment,
        "transformers_version": version("transformers"),
        "protocol": {
            "system_prompt": system_message["content"], "temperature": request["temperature"],
            "max_new_tokens": max_tokens,
            "stop_token_ids": manifest["request"]["stop_token_ids"], "warmup_new_tokens": warmup_tokens,
            "requests_per_level": requests_per_level, "concurrencies": list(concurrent_levels),
            "transformers_timing": "local_fixed_batches_until_last_token",
            "vllm_timing": None if cpu_preview else "localhost_http_sse_until_done",
            "vllm_profile": None if cpu_preview else config,
            "gpu_probe": None if cpu_preview else {"source": "NVML device memory and utilization", "interval_ms": 50},
        },
        "summary": summaries, "requests": rows, "speedup": speedups,
    }
    if save_results:
        save_inference_benchmark(report, results_dir)
    return report


def save_inference_benchmark(report: dict, results_dir: str | Path = RESULTS_DIR) -> Path:
    """Écrit un rapport mesuré et conserve les résultats des exécutions précédentes."""
    from filelock import FileLock

    root = Path(results_dir)
    metrics = root / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    stem = "inference_benchmark_cpu_preview" if report["scope"] == "cpu_preview" else "inference_benchmark"
    with FileLock(metrics / f".{stem}.lock"):
        if any((metrics / f"{stem}.{ext}").exists() for ext in ("json", "csv")):
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            metrics = root / "runs" / f"{report['profile']}-{stamp}" / "metrics"
            metrics.mkdir(parents=True)
        csv_path = metrics / f"{stem}.csv"
        json_path = metrics / f"{stem}.json"
        summaries = report["summary"]
        with csv_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        _write_json(json_path, report)
    return json_path


def plot_inference_benchmark(metrics_path: str | Path, plots_dir: str | Path | None = None) -> list[Path]:
    """Génère les graphiques du run avec Matplotlib dans l’environnement racine."""
    from matplotlib.figure import Figure

    source = Path(metrics_path)
    report = _read_json(source)
    cpu_preview = report["scope"] == "cpu_preview"
    directory = Path(plots_dir) if plots_dir is not None else source.parent.parent / "plots"
    directory.mkdir(parents=True, exist_ok=True)
    by_engine = {name: [row for row in report["summary"] if row["engine"] == name]
                 for name in ("transformers", "vllm")}
    colors = {"transformers": "#315979", "vllm": "#32856e"}
    latency = ("Latence moyenne", "mean_latency_seconds", "s")
    ttft = ("TTFT moyen", "mean_ttft_seconds", "s")
    throughput = ("Débit de génération", "tokens_per_second", "tokens/s")
    request_rate = ("Débit de requêtes", "requests_per_second", "requêtes/s")
    figures = {
        "inference_latency_comparison": [latency, ("Latence P50", "p50_latency_seconds", "s"),
                                         ("Latence P95", "p95_latency_seconds", "s"),
                                         ("Latence P99", "p99_latency_seconds", "s")],
        "inference_throughput_comparison": [throughput, request_rate],
        "inference_ttft_comparison": [ttft, ("TTFT P95", "p95_ttft_seconds", "s"),
                                      ("TPOT moyen", "mean_tpot_seconds", "s/token")],
        "inference_memory_comparison": [("Pic VRAM au-dessus du repos", "gpu_peak_bytes", "Gio"),
                                        ("Utilisation GPU moyenne", "mean_gpu_utilization_percent", "%")],
        "inference_speedup": [("Accélération de la latence", "latency_speedup", "×"),
                              ("Gain de débit de génération", "tokens_per_second_speedup", "×"),
                              ("Gain de débit de requêtes", "requests_per_second_speedup", "×")],
    }
    if cpu_preview:
        figures = {source.stem: [latency, ttft, throughput, request_rate]}
    paths = []
    for name, panels in figures.items():
        figure = Figure(figsize=(5 * len(panels), 4), layout="constrained")
        figure.suptitle("Diagnostic CPU" if cpu_preview else f"{report['environment']['gpu']} · {report['profile']}")
        axes = figure.subplots(1, len(panels), squeeze=False)[0]
        for axis, (title, field, unit) in zip(axes, panels, strict=True):
            series = {"vllm": report["speedup"]} if name == "inference_speedup" else by_engine
            for engine, rows in series.items():
                values = [row.get(field) for row in rows]
                if field == "gpu_peak_bytes":
                    values = [(value - row["gpu_idle_bytes"]) / 2**30 if value is not None else None
                              for value, row in zip(values, rows, strict=True)]
                if any(value is not None for value in values):
                    axis.plot([row["concurrency"] for row in rows], values, "o-", color=colors[engine],
                              label="Transformers" if engine == "transformers" else "vLLM")
            axis.set(title=title, ylabel=unit, xlabel="Requêtes simultanées",
                     xticks=report["protocol"]["concurrencies"])
            axis.grid(axis="y", alpha=0.2)
            if axis.lines:
                axis.legend(frameon=False)
                if name == "inference_speedup":
                    axis.axhline(1, color="0.5", linestyle="--", linewidth=1)
            else:
                axis.text(0.5, 0.5, "Aucune mesure disponible", ha="center", transform=axis.transAxes)
        path = directory / f"{name}.png"
        try:
            with path.open("xb") as output:
                figure.savefig(output, format="png", dpi=140)
        except FileExistsError:
            pass
        paths.append(path)
    return paths


def main() -> None:
    import signal
    import subprocess

    parser = argparse.ArgumentParser(description="Comparer l’inférence Transformers et vLLM sur le modèle final")
    parser.add_argument("--cpu-preview", action="store_true", help="Exécuter le diagnostic Transformers local")
    parser.add_argument("--model-dir", type=Path, default=FINAL_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--config", type=Path, default=VLLM_CONFIG_PATH)
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--max-concurrency", type=int, choices=(1, 4, 8, 16, 32), default=32)
    parser.add_argument("--plot", type=Path, metavar="METRICS_JSON", help="Tracer un rapport déjà généré")
    parser.add_argument("--plot-python", type=Path, metavar="PYTHON", help="Python du projet avec Matplotlib")
    args = parser.parse_args()
    if args.plot is not None:
        for path in plot_inference_benchmark(args.plot):
            print(path)
        return

    def interrupt(*_) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        report = run_inference_benchmark(
            args.model_dir, profile=args.profile, max_concurrency=args.max_concurrency, config_path=args.config,
            cpu_preview=args.cpu_preview, save_results=False,
        )
        for summary in report["summary"]:
            print(f"{summary['engine']} ×{summary['concurrency']} · {summary['tokens_per_second']:.2f} tokens/s · "
                  f"{summary['requests_succeeded']}/{summary['requests']} requêtes réussies")
        path = save_inference_benchmark(report, args.results_dir)
        print(f"METRICS_JSON={path.resolve()}", flush=True)
        if args.plot_python is not None:
            subprocess.run([str(args.plot_python), "-m", "src.inference_benchmark", "--plot", str(path)], check=True)
        if report["status"] == "partial":
            parser.exit(2, f"Mesures partielles. {report['vllm_startup_error'] or 'Consultez le détail des échecs.'}\n")
    except KeyboardInterrupt:
        parser.exit(130)
    except (RuntimeError, ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
