# Multi-Month Pipeline (New Project)

This workspace reuses the same virtual environment: `d:\pythonProject\.venv`.

## Status

- `module1` implemented:
  - month-folder discovery
  - S2 mosaic + cloud/shadow outputs
  - S1 preprocessing (python backend default; SNAP optional)
  - SAR to optical collocation (same-month first, nearest-month fallback)
- `module2` implemented:
  - train `optical / sar / full` models
  - cross-month training and validation/testing
  - month-wise mapping outputs (multi-class and binary snow/non-snow)
- `module3` implemented:
  - snowline extraction from selected mapping output
- `module4` implemented:
  - mapping accuracy + snowline accuracy assessment

## Run Module-1

```powershell
powershell -ExecutionPolicy Bypass -File .\run_module1.ps1
```

Or direct:

```powershell
.\.venv\Scripts\python.exe .\snow_monthly_pipeline\multimonth_workflow.py module1 `
  --s1-root "D:\seceret\report\img\sentinels1" `
  --s2-root "D:\seceret\report\img\sentinels2" `
  --dem-file "D:\seceret\30mdem\merged_astgtm_from_dem_folder.tif" `
  --out-root "D:\seceret\report\img\module1_meta"
```

## Run Module-2

```powershell
.\.venv\Scripts\python.exe .\snow_monthly_pipeline\multimonth_workflow.py --log-level INFO module2 `
  --module1-manifest "D:\seceret\report\img\module1_meta\module1_manifest.json" `
  --roi-root "D:\seceret\report\img\sentinels2temp" `
  --dem-file "D:\seceret\30mdem\merged_astgtm_from_dem_folder.tif" `
  --out-root "D:\seceret\report\img\module2_meta"
```

ROI root layout example:

```text
D:\seceret\report\img\sentinels2temp
  ├─ 202505
  │  ├─ cache
  │  ├─ train_roi.shp
  │  ├─ val.shp
  │  └─ test.shp
  ├─ 202506
  │  └─ ...
  └─ ...
```
