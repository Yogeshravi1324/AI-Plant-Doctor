# Troubleshooting

- **Python or import errors** — Use Python 3.11 and the virtual environment interpreter. Run `python -m pip check`.
- **Missing checkpoint** — Place the trusted `best.pt` in `models/leaf_disease` and verify its digest.
- **Invalid key or quota exhausted** — Verify the provider configuration locally and check Gemini or Pl@ntNet usage in its dashboard. Restart after editing the environment.
- **Camera or GPS denied** — Check browser and Windows permissions. Use localhost or HTTPS. Upload remains available when the camera is unavailable.
- **Port in use** — Run `Get-NetTCPConnection -LocalPort 8000` and identify the owning process. Choose another port for a foreground run if needed.
- **Remote site unreachable** — Confirm Tailscale is connected, MagicDNS and Funnel are enabled, the launcher reports ready, and the laptop is awake.
- **Stale interface** — Reload the page and check the browser console.
- **Uncertain species** — Try a sharply focused image in diffuse light. Cross-check uncertain diagnoses with local expertise.
