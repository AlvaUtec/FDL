# data/

No se versiona en git (solo este README). Cada subcarpeta indica el ORIGEN de los datos.
En Engaging apunta `SWP_DATA` a la copia real (p. ej. `~/orcd/pool/fdl/data`); en local el default es esta carpeta.

```
data/
├── ace_l2_caltech_asc/          # ACE Science Center (Caltech) — Level 2 MAG/SWEPAM
│   ├── raw_64s_zip/             #   98.zip … 24.zip: ASCII anual de 64 s (1998-02 → 2024-07)
│   └── processed/               #   ACE_AllYears.h5 (64 s), ACE_AllYears_HourlyCadence.h5, ACE_Diagnostics.txt
├── ace_rtsw_noaa/               # NOAA SWPC real-time: YYYYMM_ace_{swepam,mag}_1h.txt (scripts/download_ace_rtsw.py)
├── omni_spdf/                   # (pendiente) OMNI horario, NASA SPDF
├── sdoml_aws/                   # (pendiente) SDOML (AIA/HMI) desde AWS Open Data
└── gong_nso/                    # (pendiente) magnetogramas GONG para WSA
```

Fuentes:
- ACE L2: https://izw1.caltech.edu/ACE/ASC/level2/lvl2DATA_MAG-SWEPAM.html
- NOAA real-time: https://sohoftp.nascom.nasa.gov/sdb/ace/monthly/
- OMNI: https://omniweb.gsfc.nasa.gov/html/ow_data.html
- SDOML: https://registry.opendata.aws/sdoml-fdl/
- GONG: https://gong.nso.edu/
