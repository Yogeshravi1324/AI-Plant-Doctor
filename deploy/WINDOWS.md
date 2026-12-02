# Windows deployment

## Setup

1. Keep the trained checkpoint at `models/leaf_disease/best.pt` and Python
   dependencies in the project's `.venv`. If needed, create the environment
   with `py -3.11 -m venv .venv` and install dependencies with
   `.venv\Scripts\python.exe -m pip install -r requirements.txt`. Keep
   provider keys in the ignored local `.env`.
2. Sign in to Tailscale on the laptop. Enable MagicDNS and HTTPS certificates
   for the tailnet and permit the device to use Funnel. If Status reports
   that approval is required, enable Funnel for the device in the
   Tailscale admin console. The launcher retries while the app is on.
3. Double-click `start_plant_doctor.bat` and wait for the verified HTTPS link.
   Public access defaults to anonymous. Open the link from a phone using a
   normal browser. Keep the laptop awake and online.

## Daily operation

- **Start** checks internet reachability, starts FastAPI, verifies local
  health and access protections, and checks public HTTPS. You can close the
  Start window after it prints the result. The monitor checks FastAPI about
  every three seconds and Funnel configuration about every ten seconds when
  healthy. Recovery delays increase to at most 60 seconds between attempts.
- **Stop** ends monitoring and the managed FastAPI process, then removes the
  matching Funnel route. It can be run again safely. If the Tailscale service
  or original profile is unavailable, the backend and monitor still stop.
  Reconnect the original profile and run Stop again to finish removing the
  route. Start is required to resume serving after a stop or laptop restart.
- **Status** reports internet HTTPS reachability, managed FastAPI health,
  Tailscale, the Funnel route, public HTTPS and recovery. Current and previous
  backend logs are under the displayed Local AppData directory.

Tailscale stores the public route on HTTPS port 443, forwarding to loopback
port 18743. Reserve 18743 for this deployment. Start checks for conflicting
Serve and Funnel routes on 443 before creating one. Local and explicit
Cloudflare modes use loopback port 8000. Startup remains on demand.

The public origin disables API documentation and proxy-header trust. Public
clients share the short-window rate limit. Existing daily per-browser and
global limits apply. Two expensive requests can run at once and one can wait
up to 15 seconds for a slot. Excess requests return HTTP 503 with a retry
delay.

## Optional Cloudflare modes

For an existing named tunnel, keep the credential file and YAML configuration
outside the repository. Use [the sample ingress file](cloudflared.example.yml)
and [Cloudflare's setup guide](https://developers.cloudflare.com/tunnel/features/locally-managed-tunnels/create-local-tunnel/).
Set `PLANT_DOCTOR_HOSTNAME` and, if needed, `PLANT_DOCTOR_TUNNEL_CONFIG` in
the local `.env`. Select `PLANT_DOCTOR_ACCESS_MODE=password` and configure
an ASCII access password of at least 24 characters. Use
`start_plant_doctor.bat --mode named` for the named tunnel or
`start_plant_doctor.bat --mode quick` for a temporary URL.

## Verify after changing networks

1. With the app running, open the permanent URL on a phone using cellular
   data with Wi-Fi off. Open the same URL with `/health` appended and confirm
   that it reports `model_loaded: true`.
2. Move the laptop from home Wi-Fi to the mobile hotspot. Use a second phone
   on cellular data for the external check. Once the laptop has internet,
   allow up to 90 seconds, then reload the homepage and `/health`.
3. Repeat on college Wi-Fi and after briefly disconnecting the laptop from
   every network and reconnecting. Complete any captive portal sign-in
   first. Run Status after each change and confirm the same URL. Leave
   Start and Stop alone during these recovery checks.
4. Run Stop, wait for confirmation, and reload `/health` from the phone.
   Confirm the site stays unavailable until Start.

See [Tailscale Funnel](https://tailscale.com/docs/features/tailscale-funnel)
and the [Funnel CLI reference](https://tailscale.com/docs/reference/tailscale-cli/funnel).
