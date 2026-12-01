# Windows deployment

Run `.\start_plant_doctor.bat --mode local` for loopback-only launcher operation. Check it with `.\status_plant_doctor.bat` and stop it with `.\stop_plant_doctor.bat`. Status may display your configured public hostname. Keep its output local.

The default launcher mode uses Tailscale Funnel. Connect Tailscale, enable MagicDNS and Funnel for the device, and select `--mode funnel`. The launcher checks availability of HTTPS port 443 and supervises the origin and tunnel. Funnel publishes the service to the internet. Select password access for restricted use and use an ASCII password of at least 24 characters. Camera and location generally need HTTPS on remote devices, or a trusted localhost origin.

Cloudflare named and quick modes are optional. Configure your own credentials outside Git. See [Cloudflare Tunnel](../deploy/WINDOWS.md) and [Tailscale Funnel](https://tailscale.com/kb/1223/funnel). A laptop must stay awake, online, and running the launcher.
