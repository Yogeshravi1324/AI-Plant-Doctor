# Architecture and decision flow

The HTML, CSS and JavaScript interface talks to FastAPI. Server modules validate image content, reconcile species evidence, gate local inference, and prepare structured reports. The browser submits a report context when requesting a Gemini chat response.

```mermaid
flowchart TD
    A["Capture or upload photo"] --> B{"Image validation passes?"}
    B -->|No| C["Return validation error"]
    B -->|Yes| D["Collect available plant identity and vision evidence"]
    D --> E{"Supported crop with sufficient identity evidence?"}
    E -->|Yes| F["Apply local disease classifier"]
    E -->|No| G["Abstain from local classification"]
    F --> H["Combine visual health and disease evidence"]
    G --> H
    H --> I["Use optional location and weather"]
    I --> J["Assess growing conditions and recommend actions"]
    J --> K["Return structured report"]
```

When identification evidence conflicts, the router can withhold local classification. The API applies upload validation, rate limits, and configured access controls. User-provided coordinates can affect the report only when supplied.
