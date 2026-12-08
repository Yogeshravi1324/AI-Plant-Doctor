# V1.1 stabilization verification

Release candidate checked on the original Windows CPU laptop, 2026-12-08.
The v1.1 code and its two Windows Actions runs passed at commit 3248958.
The v1.1.1 patch updates the optional browser verification and documentation.
Physical phone and laptop network-handoff acceptance remains open.

## Deployment and recovery

The managed FastAPI origin, detached supervisor and persistent Funnel on 443
passed readiness checks. The public site and health endpoint responded without
a credential challenge. An HTTPS health request pinned to a public DNS relay
address also succeeded. After terminating the verified managed origin, the
same supervisor started a new origin and restored HTTPS. Stop removed the
route and made public health unreachable. Start restored it on the original
hostname. Simulated connectivity loss and reconnection passed in the
deployment regression suite. A physical network switch was not performed.

## Functional and security checks

- 63 regression tests passed. One scikit-learn warning arose in a small smoke fixture.
- Edge tested the production hostname at 360, 390, 768 and 1440 pixels.
  Camera preview/capture/retake used a simulated camera. Geolocation used
  supplied test coordinates with real Open-Meteo responses. Upload, streaming
  analysis, report, wet-soil guidance, charts, themes, contextual Gemini chat
  and a simulated chat failure/retry passed.
- The original browser test assumed every live report contained species ranges.
  An uncertain identification correctly produced unavailable ranges. The
  updated check compares the display and meter count with the actual report.
- A supported tomato leaf produced an early-blight prediction; an unsupported
  Swiss cheese plant took the general vision path without a crop label.
  A synthetic non-plant image was rejected. Separate-client chat context,
  request admission, burst limits and daily visitor/global quotas were
  checked using isolated tests. These checks do not establish field accuracy.
- Requests for the environment file, Git config, production weights, admin,
  interactive docs, OpenAPI schema and launcher file returned 404 on HTTPS.
  None of the configured provider keys or shared password appeared in the
  74 tracked files of v1.1 or the tested public assets and health response.
  Current-tree checks do not constitute an audit of every historical commit.

## Live performance

Same tomato early-blight photo with GPS, streamed POST over the deployment
hostname from the host laptop, timed through receipt of the result. Three
serial requests had median **6.22 s**, nearest-rank p95 **9.03 s**.
Two batches of three simultaneous requests had median **10.05 s**, p95
**18.38 s** across six requests. Eight of nine returned the expected supported
prediction. One concurrent request reported Gemini unavailable and abstained;
its elapsed time is included. Public phone uplink latency remains unmeasured.
The longest visible wait was Gemini identification, with extra admission wait
for a third concurrent user. Repeat requests benefited from the Pl@ntNet
cache. Small-sample p95 is the maximum in each sample. Existing resource and
verification limits were retained.

## Reproduction and integrity

Use the Windows installation and deployment guides, a trusted checkpoint, and
a local provider configuration. The existing environment passed pip check.
CI exercises clean dependency installation and mocked tests without weights.
A new third-party install with production weights was not performed.
Both original files matched their recorded December 2 SHA-256 values:

- best.pt: `73687b306ae401c2dff727c860eef499beb0e2f1015889ba24deb06eb04cbddd`
- last.pt: `8a2066c4d8a794c029a4f83d83fc1355d5e11fa3848948dd86bc8648e53c6889`

For optional interactive browser verification, use Python Playwright with
installed Edge, a local authorized PlantVillage test image in the documented
dataset location, and the running deployment. Set PLANT_DOCTOR_TEST_URL to
its HTTPS address and PLANT_DOCTOR_SCREENSHOT_DIR to a private output folder.
Run `python tests/browser_environment.py`. This test consumes provider quota.

## Remaining physical acceptance

Open the site on a phone using cellular data. Test the real camera and GPS
permission flows, then keep that phone independent while the laptop switches
from Wi-Fi to a hotspot and back. Complete any captive portal. Within 90 s of
connectivity returning, reload the same /health URL, check model_loaded, and
submit a new photo. Record the delay and whether a manual restart was needed.
Repeat on the college network. See the Windows deployment guide for Stop tests.
