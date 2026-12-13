# saturation-lab

[![CI](https://github.com/andyrobert3/saturation-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/andyrobert3/saturation-lab/actions/workflows/ci.yml)

> **Scope and limits.** All results come from narrow test conditions. Do not
> apply the numbers to other systems.
>
> - One Mac (Apple M4 Pro, 64 GB), vLLM 0.30.0 (Metal).
> - One model: Llama 3.1 8B, 4-bit.
> - 16 output tokens for each request, and one short prompt.
> - The client and the server run on the same machine.
> - The capacity margin is very small. At 12 req/s, the margin is about 0.2%.
>   A small change in GPU clock can move the server into overload.

![Served and good requests per second against offered rate. In these 60 s runs, served rate stops near 11.3 req/s; good requests fall to 0 at 12 req/s.](docs/img/saturation.png)

*Open-loop sweep on vLLM 0.30.0, one 60 s run for each rate, 11 Oct 2026. The data is in
[`examples/sample-runs/`](examples/sample-runs/).*

## 60-second quick start

You need Rust 1.85 or newer ([rustup.rs](https://rustup.rs)).

```bash
git clone https://github.com/andyrobert3/saturation-lab && cd saturation-lab
cargo build --release
./target/release/mock 4 0.05 8123      # terminal 1: mock server, capacity 80 req/s
./target/release/satlab --config config.json --rate 100 --duration 10 --runs-dir runs/demo   # terminal 2
```

`satlab` sends 100 req/s to a server that can serve 80 req/s. Expected output
(from a run on the M4 Pro; your numbers will be a little different):

```text
  sent:        100.0 req/s (fired 1000)
  served:      78.1 req/s (completed ok in window 547)
  records:     1000 (300 warmup, 700 in window, 547 completed ok in window)  clipped 0  dropped 0  late dispatches 0.00%
  E2E          p50 1869.6ms  p95 2757.8ms  p99 2835.3ms  p999 2856.3ms  max 2856.3ms  (n=700)
PASS
```

The served rate stays near capacity and the latency increases. `PASS` means
that the harness kept its schedule. If you get `FAILED` with a send-lag
message, the machine was busy. Close other programs and run it again.

## Reproduce the blog results

You need an Apple Silicon Mac and vLLM 0.30.0. Start the server with the
[runbook](docs/vllm-metal-runbook.md), section 1. Then:

```bash
./target/release/satlab --config smoke.json --runs-dir runs/smoke    # check the streaming contract
.venv/bin/python scripts/sweep.py sweep --runs-dir runs/my-sweep --server-notes "<launch flags>"   # 9 rates x 3 repeats, about 50 min
.venv/bin/python scripts/sweep.py analyze --runs-dir runs/my-sweep  # tables and charts
```

The Python setup is in [Start](#start).

## About

This project tests when an LLM server cannot keep up with its load. This
condition is saturation. The project also shows how to find saturation when the
server does not report it.

The repository has three parts:

1. `satlab`. This is a load generator written in Rust. It sends requests on a
   fixed schedule. It records each request and each token.
2. A mock server. Its capacity is known. You use it to check `satlab`.
3. A methodology review. It applies the method to one machine: an Apple M4 Pro
   that runs vLLM (Metal) with a 4-bit Llama 3.1 8B model.

The project started as a talk, "Fast Models, Slow Systems". The file
[`docs/talk.md`](docs/talk.md) is the outline of that talk.

## The main idea

A closed-loop benchmark uses a fixed number of workers. Each worker sends one
request and waits for the reply. The workers slow down when the server slows
down. For this reason, the benchmark cannot overload the server.

Real users send requests on their own schedule. This is open-loop load. An
open-loop test shows what a closed-loop test hides.

In the first test on the Mac, vLLM acted like a fixed pipe of about 190 output
tokens per second. It shared this pipe between all admitted requests. When the
load went above the limit, the requests did not wait in a visible queue. Each
request became slower at the same time.

60 s evenly spaced runs, 11 Oct 2026:

| Offered req/s | Served req/s | Good req/s | p95 E2E | Unfinished at end |
| ---: | ---: | ---: | ---: | ---: |
| 6.5 | 6.50 | 6.50 | 2.35 s | 14 |
| 11 | 11.00 | 11.00 | 4.39 s | 47 |
| 12 | 11.30 | 0.00 | 8.30 s | 96 |
| 13 | 10.22 | 0.00 | 16.13 s | 211 |
| 16.5 | 10.40 | 0.00 | 29.65 s | 433 |

Notes on the table:

- A good request has a time to first token (TTFT) of 1 s or less. Its
  end-to-end time (E2E) is 5 s or less.
- Each number is the median of 3 runs of 60 s, with a 10 s warmup. The first
  run at each rate is in [`examples/sample-runs/`](examples/sample-runs/).
- During this test, there were no errors. The server `waiting` gauge showed 0.
  The harness verdict was `PASS`.
- A closed loop with 32 workers gave 12.8 req/s at a p95 E2E of 2.6 s. This
  is the median of 3 runs of 60 s, on 28 Sep 2026.

The blog post uses later runs from Task 8 of the
[methodology review](docs/methodology-review.md) (18 Oct 2026). The run
folders for these runs are not in the repository.

- Overload: two runs of 120 s at 16.5 req/s served 11.92 and 11.93 req/s in
  the 60–120 s window. See "Results of the 8a re-run" in the review.
- SLO capacity: at 11 req/s, all requests were good in two runs of 120 s. At
  12 req/s, none were good. See "Results of 8a", result 8a.3.
- Closed loop: a separate 60 s run with 32 workers served 12.16 req/s with 0
  errors. Its E2E p50 was 2.66 s and its TTFT p50 was 1.04 s. The review gives
  this run only as 192 tok/s (result 8a.9).

The 120 s runs show more served requests under overload because they use a
30 s warmup. In the 60 s runs, the batch still grows during the measurement
window (threat 1 in the review).

The methodology review later checked these first results. It corrected some
of them. For example, the review did not confirm that throughput falls under
overload. The margin at 12 req/s is only about 0.2%. A GPU clock dip of 2 to 4%
can move the server into overload. The review tested 28 predictions in Task 8.
Of these, 20 held and 8 did not hold.

These numbers are for one Mac. They are not for production GPUs. The method
applies to other systems.

## Layout

```
src/
  main.rs       Command-line program. Loads the config, runs, prints the report.
  config.rs     Run configuration and checks.
  driver.rs     Arrival schedules (uniform, Poisson, gamma) and dispatch.
  target.rs     HTTP client and parser for streamed (SSE) replies.
  recorder.rs   Request records and summary histograms.
  runner.rs     Run steps, run folder, and PASS/FAIL verdict.
  clock.rs      Monotonic clock and timer measurement.
  bin/mock.rs   Mock server. Capacity = slots / service time.
analysis/       Python scripts for charts, checks, and queueing theory.
scripts/        Sweep runner and server checks.
examples/       Example configs.
docs/           Measurement contract, methodology review, runbook.
tests/          Rust integration tests and Python unit tests.
```

## Start

You need Rust 1.85 or newer. For the analysis, you also need Python 3 and
matplotlib.

```bash
cargo build --release
python3 -m venv .venv
.venv/bin/pip install -r analysis/requirements.txt
```

### Test with the mock

The mock has `slots` places. Each request holds one place for `service_time`
seconds. Capacity is `slots / service_time`.

Terminal 1. Start the mock. Its capacity is 4 / 0.05 = 80 req/s.

```bash
./target/release/mock 4 0.05 8123
```

Terminal 2. Run a closed loop with 4 workers.

```bash
./target/release/satlab --config examples/mock-closed.json --runs-dir runs/demo
```

Run an open loop at 100 req/s. The served rate stays near 78 req/s. The latency
increases.

```bash
./target/release/satlab --config config.json --rate 100 --duration 10 --runs-dir runs/demo
```

Make the charts.

```bash
.venv/bin/python analysis/analyze.py runs/demo/* -o runs/demo-report
```

The open-loop run still shows `PASS`. `PASS` means that the harness kept its
schedule. It does not mean that the latency target was met. To check the latency
target, read the good request rate in the report.

### Test a real server

The server must have a streaming `/v1/completions` endpoint. It must return
token IDs and usage data. vLLM does this. To set up vLLM on Apple Silicon, use
the [runbook](docs/vllm-metal-runbook.md). The file [`smoke.json`](smoke.json)
is a small test of the streaming contract.

## Configuration

A run uses one JSON file. These are the main fields.

| Field | Meaning |
| --- | --- |
| `mode` | `open` sends on a schedule. `closed` uses `concurrency` workers. |
| `rate` | Requests per second. Open mode only. |
| `arrival` | `uniform` (default), `poisson`, or `{"gamma": {"cv": 2.0}}` for bursty traffic. |
| `duration_s` | Time to send requests. |
| `warmup_s` | Start of the run. The statistics do not use it. |
| `max_in_flight` | Maximum number of open requests. See the note below. |
| `request_timeout_s` | Time limit for each request. |
| `target_notes` | Free text. Write the server launch flags here. |

If the `max_in_flight` limit is full, `satlab` records the arrival as
`clipped`. It does not put the arrival in a queue. A queue in the client would
change the open loop into a closed loop. A clipped arrival makes the verdict
fail.

You can change `--rate`, `--duration`, `--config`, and `--runs-dir` on the
command line. The exit code is 0 for `PASS`, 1 for a failed verdict, and 2 for a
setup error.

## Run records

Each run writes a folder in `runs/`. Git ignores this folder. Nine real run
folders are in [`examples/sample-runs/`](examples/sample-runs/).

| File | Content |
| --- | --- |
| `config.json` | The config and the provenance (git revision, host, seed). |
| `records.csv` | One row for each request. |
| `stream_events.csv` | One row for each streamed token event. |
| `summary.json` | Rates and percentiles. |
| `server_metrics.csv` | Server gauges. The sweep script saves this file when the server has `/metrics`. |

Each request has these times:

```text
intended_ns -> actual_ns -> first_output_ns -> last_output_ns -> completed_ns
planned        sent          first token       last token        finished
```

- TTFT is the first token time minus the send time.
- E2E is the last token time minus the send time.
- Send lag is the send time minus the planned time.

The file [`docs/measurement-contract.md`](docs/measurement-contract.md) gives
exact definitions. The script `analysis/analyze.py` calculates each number in
`summary.json` again from the CSV files. It stops if a number is different.

## Sweeps

A sweep runs many rates, with repeats. The server must already be on. The
script does not start it.

```bash
# 9 rates, 3 repeats, 60 s each. It continues after an interruption.
.venv/bin/python scripts/sweep.py sweep --runs-dir runs/my-sweep --server-notes "<launch flags>"

# 3 runs of 300 s at one rate. This tests stability.
.venv/bin/python scripts/sweep.py confirm --rate 12 --runs-dir runs/my-sweep --server-notes "<launch flags>"

# Make the tables and charts again. It sends no requests.
.venv/bin/python scripts/sweep.py analyze --runs-dir runs/my-sweep
```

## Analysis scripts

| Script | Use |
| --- | --- |
| `analysis/analyze.py` | Tables and charts. Checks the measurement contract. |
| `analysis/queue_theory.py` | Compares the mock with queueing theory. |
| `analysis/engine_steps.py` | Finds engine steps in closed-loop runs. |
| `analysis/trace.py` | Arrival and length statistics of the Azure LLM trace (2023). |
| `analysis/wire.py` | Compares client times with a packet capture. |
| `scripts/validate_server_metrics.py` | Compares client results with the server `/metrics`. |
| `scripts/mlx_step_bench.py` | Measures one decode step in MLX, without vLLM. |

## Tests

```bash
cargo test
.venv/bin/python -m unittest tests.test_open_sweep
```

The integration tests start a mock server and check timing. The file
`.cargo/config.toml` makes the tests run one at a time. Parallel tests compete
for CPU and cause false timing failures.

## More to read

- [`docs/methodology-review.md`](docs/methodology-review.md): the main
  document. It has the question card, 20 threats to validity, predictions, and
  the work log.
- [`docs/measurement-contract.md`](docs/measurement-contract.md): exact
  definitions of times, windows, and formulas.
- [`docs/vllm-metal-runbook.md`](docs/vllm-metal-runbook.md): commands to
  repeat the vLLM Metal runs.
- [`docs/talk.md`](docs/talk.md): the talk outline, objections, and known gaps.

## Limits

See [Scope and limits](#saturation-lab) at the top. Also:

- Only a sample of the saved run data is in the repository
  ([`examples/sample-runs/`](examples/sample-runs/)). Make your own runs for
  the full set.
- Long prompts and large models were not tested.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this project by you, as defined in the Apache-2.0 license,
shall be dual licensed as above, without any additional terms or conditions.
