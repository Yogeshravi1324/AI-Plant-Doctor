# V1.1 analysis performance and reliability

V1.1 clears stale plant context when a photo changes, suppresses duplicate
weather lookups from the two location buttons, and excludes unsupported HTTP
methods from daily quota accounting. It also streams real analysis stages
to the website. Existing JSON API clients keep their response format.

The pipeline moves image validation off the event loop and starts weather
after validation, concurrently with Gemini, eligible Pl@ntNet verification
and eligible MobileNet screening. It retains the existing two processing
slots plus one waiter, provider timeouts, image resolution and quality,
model weights, and routing conditions. The model is initialized once per
server process. Gemini and weather already use persistent clients, and
Pl@ntNet already caches bounded candidate metadata for identical images.

## Measurement

Windows, CPU only, two OpenMP and MKL threads. The localhost benchmark
used the same PlantVillage tomato leaf, submitted with identical form
fields. The controlled case used the real validator, model, router, report,
and request guard with provider delays of 1.2, 0.4, and 0.6 seconds.
The live cases contacted the configured providers. Latencies exclude server
startup and browser work. p95 uses nearest rank. RAM is process peak working
set, cumulative within each run. CPU is process CPU time as a percentage of
one logical core. The live samples are too small to establish production p95.

| Scenario | Requests per version | Median before / after | p95 before / after | Median improvement | CPU before / after | Peak RAM before / after |
|---|---:|---:|---:|---:|---:|---:|
| Controlled, 1 user | 5 | 2.277 / 1.725 s | 2.819 / 1.811 s | 24.2% | 16.6 / 17.3% | 315 / 374 MiB |
| Controlled, 3 users | 15 | 2.365 / 1.768 s | 4.622 / 3.436 s | 25.2% | 19.5 / 28.3% | 323 / 392 MiB |
| Live, 1 user | 1 | 20.246 / 12.556 s | 20.246 / 12.556 s | 38.0% observed | 23.2 / 28.6% | 377 / 378 MiB |
| Live, 3 users | 3 | 14.141 / 10.919 s | 18.340 / 16.828 s | 22.8% observed | 5.3 / 7.9% | 383 / 389 MiB |

Single-user live stage times, before / after, in milliseconds:

- Validation and preprocessing: 131 / 91.
- MobileNet: 362 / 130. Controlled warm medians were 29 / 54, so these runs
  do not establish faster model inference.
- Gemini: 13,542 / 9,940.
- Pl@ntNet: 3,599 / 2,220.
- Open-Meteo: 2,431 / 2,149. The after run overlaps this work with vision.
- Identification reconciliation and hybrid routing combined: 0.35 / 0.27.
- Report generation: 0.30 / 0.11.
- Browser report DOM rendering in Edge with an identical intercepted response
  (10 renders each, median / p95): 5.60 / 32.40 before, 7.35 / 25.10 after.
  This measures DOM work, excluding paint.
- Post-change localhost upload receipt took 29 ms in the single-user live run.
  A separate controlled repeat measured 14.3 ms before and 20.0 ms after
  (single-user medians). The instrumented server span includes any admission wait before reading the
  body. This is not a measurement of public Funnel or mobile uplink speed.

Provider call counts matched, ordered Gemini / Pl@ntNet / weather:
**1 / 1 / 1** for the single-user live run and **3 / 0 / 3** for the three-user
live run. The latter reused the existing Pl@ntNet cache populated by the
single-user run. Controlled counts were 5 per provider for one user and
15 per provider for three users in both versions.

Controlled results matched for the predicted class, routing mode, overall
health assessment, and provider availability. The same live result was
returned whenever Gemini succeeded. One baseline live request received an
upstream 504 and correctly returned an inconclusive result. This is a
consistency check on one image, and does not measure diagnostic accuracy.

The 3–5 second live target and preferred under-10-second concurrent target
were not met. Provider wait and the admission queue dominated. These timings
show overlap savings under controlled latency. The live percentage changes
also include normal provider and network variation.

Run locally with the trained checkpoint available:

    .venv\Scripts\python.exe scripts\benchmark_analysis.py PATH_TO_LEAF.jpg --rounds 5

Add `--live` and use a small round count to measure configured providers.
The live mode consumes provider quota.
