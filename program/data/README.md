# Dataset

**Heart Failure Prediction Dataset** — fedesoriano (2021), Kaggle
https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

`heart.csv` (918 baris × 12 kolom) sudah disertakan agar program bisa langsung dijalankan. Untuk mengunduh ulang:

1. Buka tautan di atas dan klik **Download**.
2. Ekstrak zip-nya, lalu simpan `heart.csv` di folder ini.

Atau dengan Kaggle CLI (perlu API token di `~/.kaggle/kaggle.json`):

```bash
pip install kaggle
kaggle datasets download -d fedesoriano/heart-failure-prediction -p data --unzip   # dari folder program/
```

Lisensi: lihat bagian **License** di halaman Kaggle. Rinciannya didokumentasikan di `docs/dataset.md` (di folder utama repositori).
