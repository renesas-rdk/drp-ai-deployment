# Applications

This folder contains runnable applications that use the shared `drpai` library.

Current app portfolio:

```text
apps/
├── drpai_demo/
└── embedded_inference_server/
```

## Design direction

- `apps/` is the home for embedded-board applications.
- `evaluation/` at repository root remains Host PC tooling.
- `drpai/` remains the shared Python layer used by both sides.

For application details, open:

- [`apps/drpai_demo/README.md`](drpai_demo/README.md)
- [`apps/embedded_inference_server/README.md`](embedded_inference_server/README.md)
