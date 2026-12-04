import argparse
import concurrent.futures
import json
import math
import statistics
import time
import urllib.error
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser(description="Send concurrent requests to the SEC RAG API.")
    parser.add_argument("--url", default="http://localhost:8000/api/v1/ask")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--question", default="What supply-chain risks does NVIDIA describe?")
    parser.add_argument("--ticker", default="NVDA")
    args = parser.parse_args()
    if args.requests < 1 or args.concurrency < 1 or args.timeout <= 0:
        parser.error("requests, concurrency, and timeout must be positive")

    payload = json.dumps({"question": args.question, "ticker": args.ticker}).encode()

    def send(_: int) -> tuple[float, int, str | None]:
        request = urllib.request.Request(
            args.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                response.read()
                return time.perf_counter() - started, response.status, None
        except urllib.error.HTTPError as error:
            error.read()
            return time.perf_counter() - started, error.code, None
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            return time.perf_counter() - started, 0, str(error)

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(send, range(args.requests)))
    elapsed = time.perf_counter() - started

    latencies = [duration for duration, _, _ in results]
    status_counts: dict[str, int] = {}
    failures = 0
    for _, status, error in results:
        label = f"transport_error: {error}" if error else str(status)
        status_counts[label] = status_counts.get(label, 0) + 1
        failures += status == 0 or status >= 500

    print(f"Requests: {args.requests}; concurrency: {args.concurrency}; elapsed: {elapsed:.2f}s")
    print(f"Throughput: {args.requests / elapsed:.2f} req/s")
    print(
        f"Latency: mean {statistics.mean(latencies) * 1000:.1f} ms; "
        f"p95 {percentile(latencies, 0.95) * 1000:.1f} ms; "
        f"max {max(latencies) * 1000:.1f} ms"
    )
    print(f"Statuses: {json.dumps(status_counts, sort_keys=True)}")
    print(f"Server/transport failures (5xx or connection errors): {failures}")


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    # Nearest-rank: the smallest value at or above the quantile.
    return ordered[min(len(ordered) - 1, max(0, math.ceil(quantile * len(ordered)) - 1))]


if __name__ == "__main__":
    main()
