# Changelog

## v0.1.0 - 2026-12-13

First public release.

- `satlab`: open-loop and closed-loop load generator for streaming
  `/v1/completions` servers, with uniform, Poisson, and gamma arrivals. It
  records each request and each token, and gives a PASS/FAIL verdict on its own
  schedule.
- `mock`: a server with known capacity (`slots / service_time`) to check the
  harness.
- Analysis scripts that check the measurement contract and make tables and
  charts.
- Methodology review and runbook for vLLM 0.30.0 (Metal) on an Apple M4 Pro.
- Sample run data from the open-loop sweep in `examples/sample-runs/`.
- CI for `cargo fmt`, `cargo clippy`, and `cargo test`.
- Dual license: MIT OR Apache-2.0.
