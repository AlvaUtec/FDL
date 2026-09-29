# data/

Not tracked by git. Set `SWP_DATA` to the real location (e.g. `~/orcd/pool/fdl/data` on Engaging).

Expected layout:

```
$SWP_DATA/
├── ace_l2/
│   ├── ACE_AllYears.h5                  # 64 s ACE L2 MAG/SWEPAM (1998-02 → 2024-07)
│   └── ACE_AllYears_HourlyCadence.h5    # hourly derived product
└── ace_rtsw/                            # NOAA real-time monthly files (scripts/download_ace_rtsw.py)
    ├── YYYYMM_ace_swepam_1h.txt
    └── YYYYMM_ace_mag_1h.txt
```
