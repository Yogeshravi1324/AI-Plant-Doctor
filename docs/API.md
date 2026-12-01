# HTTP API

With a running local instance, FastAPI serves the request and response schema at [Swagger UI](http://127.0.0.1:8000/docs) and [OpenAPI JSON](http://127.0.0.1:8000/openapi.json). The public launcher disables those endpoints.

- **GET /** serves the frontend.
- **GET /health** returns availability flags and the loaded class count.
- **GET /classes** returns the checkpoint's ordered class labels.
- **GET /weather** accepts latitude, longitude, and an optional growing environment and returns a weather object. 30 requests per minute.
- **POST /predict** accepts multipart `file` (up to 10 MiB) and optional `latitude`, `longitude`, `growing_environment`, and `root_zone`. It returns identity, disease and vision evidence, weather, and report data. 20 requests per minute.
- **POST /chat** accepts a JSON message and optional report context. It returns an assistant reply. 30 requests per minute.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
curl.exe -F "file=@leaf.jpg" http://127.0.0.1:8000/predict
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -ContentType application/json -Body '{"message":"What should I inspect next?"}'
```

Password mode uses HTTP Basic with username `plantdoctor`. In anonymous mode, daily limits apply to costly requests. Typical failure responses include 401 for authorization, 413 for an oversized upload, 422 for validation, 429 for throttling, and 503 when service is unavailable. See the [schemas](../src/api/schemas.py) and [access guard](../src/api/security.py) for details.
