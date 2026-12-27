# Slices of 4, 8 and 16 columns

Does an 8-column slice of the 64x64 array speak for 64 columns? Results: [array_width.md](../../docs/results/array_width.md). Predictions, written first: [array_width.md](../../docs/predictions/array_width.md). The flow, libraries and work folder `W` are [array_slice](../../physical/openroad/array_slice/README.md)'s, unchanged.

```bash
bash width_slice.sh W D 16 14                     # one slice, 14 threads: A or D as the chip files, W is A in D's shape. 16 columns: 10 GB, 40 minutes
MARGIN=30 bash width_slice.sh W D 16 16           # the last pair; the slice is then called D16m30
bash width_gates.sh W wD16m30 16                  # routed gates of D against exact products, 5 minutes, 8 GB
python3 width_record.py W A4 A8 A16 > a.json      # timing, area, wire, tracks, broken limits
python3 width_forms.py a.json                     # fit on 4 and 8, test on 16, extend to 64
```

`width_wider.py` picks the width of the core. `width_tracks.tcl` writes the global router's use of metal 4 and 6. `width_records.json` holds the records of the finished slices.
