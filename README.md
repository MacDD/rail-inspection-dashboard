# Rail Inspection Dashboard (Python GUI)

## Project Files

- Main GUI code: `C:\Users\gimi_\rail_inspection_gui.py`
- This document: `C:\Users\gimi_\README.md`

## Conversation and Work Log

This section records the key requests and completed operations from this chat session.

1. Created a Python GUI matching the provided dashboard concept.
2. Implemented GUI sections:
   - 3D rail point-cloud display area
   - AW wear trend chart
   - warning/critical threshold controls
   - latest detection panel and alert log
   - report export button
3. Upgraded point-cloud rendering toward requested style:
   - Open3D preprocessing (downsampling, outlier removal)
   - OpenCV pseudo-3D rendering
   - green-to-red gradient by wear severity
4. Added CSV import flow via menu:
   - `檔案 -> 載入 CSV 掃描資料...`
   - parse raw scanner data (`x,y,z` required; `distance`, `wear` optional)
   - if wear is missing, estimate from geometry (`z`-based fallback)
   - update point cloud, trend chart, and detection panel after import
5. Added tool menu command for demo stream.
6. Ran syntax/lint checks after each major edit (no errors).

## How to Run

```bash
python C:\Users\gimi_\rail_inspection_gui.py
```

## CSV Input Format

### Required columns (any alias below)

- X coordinate: `x` / `coord_x` / `pos_x`
- Y coordinate: `y` / `coord_y` / `pos_y`
- Z coordinate: `z` / `coord_z` / `pos_z` / `height`

### Optional columns

- Distance: `distance` / `dist` / `mileage` / `chainage`
- Wear: `wear` / `aw` / `wear_mm` / `loss` / `abrasion`

If optional columns are missing:

- distance defaults to row index
- wear defaults to normalized `abs(z)` estimate

## Dependency Notes

Recommended install:

```bash
pip install opencv-python open3d pillow numpy
```

Without these packages, the GUI still opens, but advanced point-cloud rendering will show a dependency warning.

## Upload / Sync Options

If you want to continue on another laptop, use one of these:

1. **GitHub (recommended for source versioning)**
   - Create a new repository
   - Upload `rail_inspection_gui.py` and `README.md`
2. **Cloud folder sync (quick backup)**
   - Copy both files into OneDrive/Google Drive/Dropbox synced folder
3. **Cursor Settings Sync**
   - Syncs editor settings/preferences
   - Source files still need Git/cloud sync for project continuity

## Suggested Next Engineering Step

Replace the fallback wear estimation in CSV import with your production wear algorithm, then feed the result back through:

- `update_measurements(distances, wears)`
- `update_point_cloud(points, metadata=..., wear_values=wears)`
