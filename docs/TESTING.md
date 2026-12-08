# Testing

Run `python -m pytest -q tests` from the repository root. The suite uses synthetic images, mocks external providers, and exercises training and checkpoint behavior with temporary fixtures. CI does not require provider keys, a dataset, or the production checkpoint.

For live integration, follow [installation](INSTALLATION.md) with your own checkpoint and keys. Use an authorized leaf image. Verify upload and camera capture, supported and unsupported plant reporting, weather permission granted and denied, chat context, and retry states. On a physical phone, repeat from the HTTPS deployment. Provider requests may consume quota.

Use the [saved evaluation reports](MODEL.md) to inspect the previous model run. A separate training run is optional and should use isolated output directories.

[December stabilization checks and browser verification](../deploy/STABILIZATION-v1.1.1.md)
