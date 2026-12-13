# Sample runs

These are nine real run folders from the open-loop sweep on vLLM 0.30.0
(Metal). They are the first repeat (`r1`) of each rate in the sweep that the
main README table and chart describe. The repository does not include the other
repeats. The README table gives the median of three repeats, so its numbers can
be a little different from the numbers that these runs give alone.

## Config that made these runs

- Machine: Apple M4 Pro, 64 GB, macOS 26.5. Client and server on the
  same machine.
- Server: vLLM 0.30.0 (Metal), started with:
  `vllm serve mlx-community/Meta-Llama-3.1-8B-Instruct-4bit --host 127.0.0.1 --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.60`
- Load: `scripts/sweep.py sweep` with base config [`smoke.json`](../../smoke.json):
  open loop, uniform arrivals, 60 s per run, 10 s warmup, `max_in_flight` 512,
  16 output tokens per request.
- Rates (req/s): 6.5, 9, 11, 12, 12.5, 13, 13.5, 14.5, 16.5.

Each `config.json` has the exact config and provenance. The host name in the
provenance is replaced with `redacted`. No other value was changed.

## Files in each run folder

| File | Content |
| --- | --- |
| `config.json` | Run config and provenance (tool version, server version, start time). |
| `records.csv` | One row for each request: `intended_ns`, `actual_ns`, `first_output_ns`, `last_output_ns`, `completed_ns`, `output_tokens`, `status`, `http_status`, `bytes`, `warmup`. |
| `stream_events.csv` | One row for each streamed token event: `req_id`, `event_index`, `emitted_ns`, `token_count`, `request_warmup`. |
| `summary.json` | Rates, counters, and percentiles that `satlab` calculated. |
| `server_metrics.csv` | vLLM `/metrics` gauges about once a second: `waiting`, `running`, `kv_cache_usage`. |

All times are in nanoseconds from the start of the run. The exact definitions
are in [`docs/measurement-contract.md`](../../docs/measurement-contract.md).

## Analyze them

From the repository root, after the Python setup in the main README:

```bash
.venv/bin/python analysis/analyze.py examples/sample-runs/2026* -o runs/sample-report
```

The script calculates each number in `summary.json` again from the CSV files
and stops if a number is different. It prints a table and writes
`request-knee.png`, which is the chart in the main README.
