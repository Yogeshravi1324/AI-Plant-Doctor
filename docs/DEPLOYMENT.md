# Windows deployment

Double-click `start_plant_doctor.bat` for public HTTPS, or use
`start_plant_doctor.bat --mode local` for loopback-only operation.
Use `status_plant_doctor.bat` to check service health and
`stop_plant_doctor.bat` to stop the app and remove its public route.

Tailscale stores the Funnel route, and the detached Windows supervisor
checks FastAPI, re-creates a missing route and verifies public HTTPS.
The laptop must stay awake and online. Anonymous access is the default.
Camera and location generally need HTTPS on remote devices or a trusted
localhost origin.

See the [Windows deployment guide](../deploy/WINDOWS.md) for setup,
access settings, Cloudflare options and network-switch verification.
Status can display your device hostname and local log directory.
