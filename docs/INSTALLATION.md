# Windows installation

Private clones require an authorized GitHub account. In PowerShell, use the HTTPS clone URL shown by GitHub where indicated. For a downloaded source archive, open its extracted directory instead.

```powershell
$repoUrl = 'https://github.com/OWNER/AI-Plant-Doctor.git'
git clone $repoUrl
Set-Location AI-Plant-Doctor
```

Use Python 3.11 for the following commands.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
Copy-Item .env.example .env
New-Item -ItemType Directory -Force models/leaf_disease
```

If activation is blocked, run `.\.venv\Scripts\python.exe` in place of `python`.

Copy your authorized, trusted checkpoint to `models/leaf_disease/best.pt`. For the checkpoint used by the original installation, verify this SHA-256 before loading it.

```powershell
Get-FileHash models/leaf_disease/best.pt -Algorithm SHA256
```

Expected original digest is `73687b306ae401c2dff727c860eef499beb0e2f1015889ba24deb06eb04cbddd`. The app loads PyTorch checkpoints with pickle enabled. Use only a trusted checkpoint. No release download is supplied.

The application can boot with its local checkpoint and no external providers configured. Without usable identity evidence it can abstain from crop-specific inference.

Set provider keys in `.env` for live identification, vision, and chat. [Google AI Studio](https://ai.google.dev/gemini-api/docs/api-key) · [Pl@ntNet API](https://my.plantnet.org/)

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --no-access-log --no-proxy-headers
```

Open [localhost](http://127.0.0.1:8000). In another terminal, run `Invoke-RestMethod http://127.0.0.1:8000/health`. Stop the foreground server with Ctrl+C. The Windows batch launcher also supports explicit local mode. [Deployment](DEPLOYMENT.md)

See [the environment template](../.env.example) for overrides and default behavior. Leave the model overrides unset to use the defaults in source.
