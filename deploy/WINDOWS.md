# Windows deployment

## One-time permanent HTTPS setup

You need a domain already active in your Cloudflare account. Follow the
[locally managed tunnel guide](https://developers.cloudflare.com/tunnel/features/locally-managed-tunnels/create-local-tunnel/).
A named tunnel requires no router port forwarding and no software on phones.

1. In PowerShell set `$cf = 'C:\Program Files (x86)\cloudflared\cloudflared.exe'`.
   Run `& $cf tunnel login` and select the Cloudflare-managed domain in the browser.
2. Run `& $cf tunnel list`. If there is no suitable tunnel, run
   `& $cf tunnel create ai-plant-doctor`. Keep the generated UUID credential JSON
   and account certificate in your Windows profile, outside Git.
3. Copy `cloudflared.example.yml` to
   `$env:USERPROFILE\.cloudflared\plant-doctor.yml`. Set the real tunnel UUID,
   its credential path and your chosen subdomain. Keep the loopback origin and
   final 404 ingress rule. From the project directory, run
   `& $cf tunnel --config "$env:USERPROFILE\.cloudflared\plant-doctor.yml" ingress validate`.
   Then run `& $cf tunnel --config "$env:USERPROFILE\.cloudflared\plant-doctor.yml" ingress rule https://YOUR_REAL_SUBDOMAIN`
   and confirm it matches `http://127.0.0.1:8000`.
4. Run `& $cf tunnel route dns ai-plant-doctor YOUR_REAL_SUBDOMAIN` using
   your actual tunnel name. Add `PLANT_DOCTOR_HOSTNAME=YOUR_REAL_SUBDOMAIN`
   and `PLANT_DOCTOR_ACCESS_PASSWORD=YOUR_RANDOM_PASSWORD` with `PLANT_DOCTOR_ACCESS_MODE=password` to the existing
   ignored `.env` in the project. Generate a random password from the project
   with `.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"`.
   Set `PLANT_DOCTOR_TUNNEL_CONFIG` only for a nondefault config path.
5. Stop any local launch and run `start_plant_doctor.bat --mode named`. Wait for
   the verified HTTPS link. In each authorized browser sign in as
   `plantdoctor` with the shared password. Test from a phone on cellular data.

Password mode requires an ASCII password of at least 24 characters. Access
control is at the origin. Rotate the shared password and restart to revoke
access. The readiness probe expects the app's Basic challenge followed by a
successful authenticated request over HTTPS. A separate Cloudflare Access
login changes that flow, so the probe will not mark that configuration verified.
The supervised origin disables access logs and proxy header trust. Tunnel users
share the origin's request-rate limits and two concurrent expensive-request
slots. Excess requests receive retryable errors. Keep this deployment for a
small trusted group.

To explicitly use a temporary URL, start with
`start_plant_doctor.bat --mode quick`. Keep password mode enabled for the protected setup described above.
The address can change after each restart. Quick Tunnel availability depends on
Cloudflare and it may refuse to start when a default cloudflared config file is present.

## Optional sign-in startup

Nothing was registered. With approval, create a Task Scheduler task for your user
with **At log on**, **Run only when user is logged on**, and no elevated
privileges. Program is the full project path to `.venv\Scripts\python.exe`,
Arguments are `scripts\plant_doctor_launcher.py supervise --mode auto`, and
Start in is the project directory. Set the duplicate-instance policy to
**Do not start a new instance** and enable restart on task failure. Disable or delete the task to disable automatic
startup. Use the stop batch file to stop the current supervisor.

Startup before sign-in is a separate deployment needing an approved service
or system-level task and suitable credential access for that account. The
laptop must remain powered on, awake and online. Sleep settings are unchanged.
