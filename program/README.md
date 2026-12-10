# Program

Seluruh kode Python, data, pengujian, dan hasil eksperimen.

```bash
cd program
pip install -r requirements.txt
python main.py                  # seluruh eksperimen → results/
python make_article_figures.py  # grafik untuk artikel → results/figures/artikel/
pytest -q                       # 19 pengujian otomatis
```

| Folder / file | Isi |
|---|---|
| `src/` | Modul program (data, pra-pemrosesan, K-NN tanpa pustaka, tuning, threshold, evaluasi, analisis, grafik) |
| `main.py` | Menjalankan seluruh alur dari EDA sampai analisis lanjutan |
| `notebooks/` | Versi langkah demi langkah dengan penjelasan (bisa dibuka di Colab) |
| `data/` | Dataset `heart.csv` dan instruksi unduh |
| `tests/` | Pengujian otomatis |
| `results/` | Hasil program: `ringkasan_hasil.md`, `hasil.json`, `tables/*.csv`, `figures/*.png` |
