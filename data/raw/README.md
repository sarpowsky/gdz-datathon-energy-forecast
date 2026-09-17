# Competition data (not included)

This repository does not contain the competition files and must not
redistribute them. Download them from Kaggle:
**[Grid Up Datathon](https://www.kaggle.com/competitions/grid-up-datathon)**
(`grid-up-datathon`).

You need a Kaggle account, and you must accept the competition rules on the
competition page before the download works.

```bash
pip install kaggle                     # needs ~/.kaggle/kaggle.json (Kaggle > Settings > API)
kaggle competitions download -c grid-up-datathon -p data/raw
unzip data/raw/grid-up-datathon.zip -d data/raw && rm data/raw/grid-up-datathon.zip
```

You can also download the files by hand from the competition's *Data* tab and
put them in this directory.

## Expected files

| file | size | rows (excl. header) | columns |
|---|---|---|---|
| `train.csv` | 70,029,407 B | 1,226,237 | `tanim, guc, tarih, tuketim, lokasyon` |
| `test.csv` | 50,661,335 B | 714,688 | `id, tanim, guc, tarih, lokasyon` |
| `sample_submission.csv` | 15,244,115 B | 714,688 | `id, tuketim` |

Then build the parquet cache once:

```bash
.venv/bin/python src/data.py            # -> data/interim/{train,test}.parquet
```

The code treats this directory as read-only. Derived data goes to
`data/interim/` and `data/processed/`.
