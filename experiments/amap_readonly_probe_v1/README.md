# Amap weather and traffic read-only probe v1

This folder preserves the sanitized observation from one authorized local probe and a small opt-in reproducer. The observed response is time-specific and is not a campus ground-truth dataset.

The original one-off invocation was not saved as a standalone file. `run_probe.py` is a later, source-aligned reproduction recipe; it runs only with the explicit `--execute-live` flag. It temporarily enables traffic in the Python process, points traffic caching at a temporary directory, calls the existing weather and traffic adapters, and compares the production `plan_route` result with the same frozen inputs after removing only Amap traffic soft-cost conditions. It does not write persistent configuration or call the business database. Any emitted file uses exclusive creation so a prior run cannot be overwritten.

The observation in `observed_summary.json` records only sanitized fields. It contains no credential, request URL, raw provider response, or road geometry. The traffic response was used by the drive route snapshot; the recommended directed edge sequence did not change for the tested 桂园食堂 → 樱顶 route, and zero traffic segments overlapped that selected route. Weather was loaded into the same production route snapshot, but the probe did not isolate a weather-only route difference.

Run a later, separate probe only when explicitly authorized:

```powershell
python -m experiments.amap_readonly_probe_v1.run_probe --execute-live
```

The module form keeps the project root on Python's import path. The direct script form does not, so it can fail to import `config` before making a request. The later result is not the historical observation in `observed_summary.json` and must be retained as a separate output. A sanitized live run is recorded in `../amap_readonly_probe_v3/`.
