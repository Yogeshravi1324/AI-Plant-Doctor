# AI Plant Doctor

**Intelligent Plant Disease Detection & Health Assessment System**

AI Plant Doctor uses a leaf photo to identify plants, screen supported crops for disease, and build a care report with optional weather context. The FastAPI app serves a browser interface with camera capture, file upload, responsive weather views, and contextual chat.

**Python 3.11 · FastAPI · PyTorch · MobileNetV3-Small · Gemini · Pl@ntNet · Open-Meteo**

[Quick start](docs/INSTALLATION.md) · [Architecture](docs/ARCHITECTURE.md) · [Model results](docs/MODEL.md) · [API](docs/API.md) · [Deployment](docs/DEPLOYMENT.md) · [Testing](docs/TESTING.md)

## Why plant health assessment needs more than a classifier

Leaf symptoms can resemble damage from weather, water stress, or disease. A closed-set image classifier can assign a familiar label to an unfamiliar species. This project checks crop identity before local classification and can abstain when evidence is missing or conflicting. It combines the available evidence into a report that helps a grower decide what to inspect next.

## Product tour

![Desktop homepage with botanical artwork and plant analysis entry point](docs/assets/home.webp)

The Windows Edge captures below show the responsive app. The analysis uses a synthetic leaf with external providers disabled. The report demonstrates abstention, and the weather and chat captures show their initial interface states.

- [Mobile homepage](docs/assets/mobile.webp)
- [Scan and upload workspace](docs/assets/scan.webp)
- [Plant health report](docs/assets/report.webp)
- [Weather dashboard in dark mode](docs/assets/weather.webp)
- [Care assistant in dark mode](docs/assets/assistant.webp)

## How it works

```mermaid
flowchart LR
    Browser["Camera or file upload"] --> API["FastAPI"]
    API --> Validate["Image validation"]
    Validate --> Providers["Pl@ntNet and Gemini Vision"]
    Providers --> Router["Identity reconciliation and hybrid router"]
    Router -->|Supported crop and sufficient evidence| Model["Local MobileNetV3-Small"]
    Router -->|Unsupported or uncertain| Report["Health report"]
    Model --> Report
    Weather["Open-Meteo and growing context"] --> Report
    Report --> Chat["Contextual Gemini chat"]
```

The local classifier screens 38 trained classes. Pl@ntNet supplies species candidates, Gemini Vision describes visible symptoms, and the hybrid router reconciles identity and decides whether local inference is applicable. Open-Meteo supplies optional weather context. The care engine combines this information with the reported growing environment and root-zone condition. Gemini Chat answers follow-up questions with the report as context.

## Model performance

| Held-out PlantVillage test metric | Saved result |
| --- | ---: |
| Accuracy | 99.45% |
| Macro precision | 99.16% |
| Macro recall | 99.31% |
| Macro F1 | 99.22% |
| Balanced accuracy | 99.31% |
| Images / classes | 8,146 / 38 |

These figures come from the [saved evaluation](reports/leaf_disease/test_metrics.json). Field accuracy remains unmeasured. See the [training record](docs/MODEL.md), [dataset setup](docs/DATASET.md), and [confusion matrix](reports/leaf_disease/confusion_matrix.csv).

![Training and validation loss curves beside the validation macro F1 curve](docs/assets/training.png)

## Quick start

Use Python 3.11 on Windows and place a trusted checkpoint at `models/leaf_disease/best.pt`. Checkpoint redistribution is pending rights review. The installation guide covers CPU dependencies, provider keys, checkpoint verification, startup, and status checks. The checkout needs no dataset for serving. [Installation](docs/INSTALLATION.md)

## Limitations and roadmap

The trained classes cover a finite range of crops and disorders. Field lighting and mixed symptoms may reduce reliability. External providers can return uncertain matches or become unavailable. Weather estimates describe ambient conditions. Root-zone information comes from user input and requires sensors for direct measurement. Laptop-hosted access depends on the laptop and network.

Future work includes field validation, broader coverage of Indian plants, multiple photos per assessment, calibrated uncertainty, a reviewed care knowledge base and feedback pipeline, and experimental ESP32 soil moisture, light, temperature, and humidity sensing.

[Contribute](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changes](CHANGELOG.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Licensing and credits](docs/LICENSING.md)
