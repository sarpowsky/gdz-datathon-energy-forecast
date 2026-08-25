# -*- coding: utf-8 -*-
"""Regenerate notebooks/kaggle/01-submission.ipynb (Turkish, self-contained)."""
import json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _common import VERIFY, code, install_source, md

NEEDS = ["train", "check_leakage", "check_submission", "season_check",
         "features", "samples", "data", "weather"]

cells = []

cells.append(md(r"""
# GDZ / ADM Elektrik — Grid Up Datathon: gönderim koşusu

Sıralama tablosu için `submission.csv` üretir. Bu defter **yürütme**
artefaktıdır: okunmak için değil, doğru çalışmak için optimize edilmiştir.
Anlatı, gerekçeler ve kaynakça jüri defterinde.

Görev: 2026-03-31'de biten geçmişten hareketle her trafo (`tanim`) için günlük
`tuketim` değerini **2026-04-01 → 2026-07-31** (122 gün) aralığında tahmin
etmek. Metrik: **RMSLE**.

### Çalıştırmak için gerekenler

| gereksinim | nasıl |
|---|---|
| yarışma verisi | Add Input → Competitions → **grid-up-datathon** |
| başka bir şey | **yok** |

Ek Dataset, Utility Script ya da açık internet gerekmiyor: `src/` modülleri ve
hava durumu önbelleği §0'da deftere gömülü.

**Dış veri kullanılmaktadır** (Open-Meteo ERA5 hava durumu + Türkiye resmî tatil
takvimi) ve jüri defterinin kaynakça bölümünde beyan edilmiştir.
"""))

cells.append(md("""
## 0. Kurulum

Aşağıdaki hücre, deftere gömülü olan `src/` modüllerini ve çevrimdışı hava
durumu önbelleğini `/kaggle/working` altına açar. Paket sha256 ile doğrulanır.

`src/` tek doğruluk kaynağıdır; bu hücre `notebooks/_gen/build_kaggle.py`
tarafından oradan üretilir, elle düzenlenmez.
"""))

_install, _mods, _nbytes = install_source(NEEDS)
cells.append(code(_install))

cells.append(code(r"""
import numpy as np
import pandas as pd

import config as C
import data as D
import features as F
import weather as W
import metrics as M
from samples import build_training_frame, rolling_cutoffs
""" + VERIFY + r"""
print(f"metrik={C.METRIC}  log_hedef={C.LOG_TARGET}")
print(f"eğitim {C.TRAIN_START} -> {C.TRAIN_END}   test {C.TEST_START} -> {C.TEST_END} "
      f"({C.HORIZON_DAYS} gün)")
print(f"kaggle={C.ON_KAGGLE}")
print(f"veri  -> {C.RAW}")
print(f"yazma -> {C.INTERIM.parent}")
assert C.TRAIN_CSV.is_file(), f"train.csv yok: {C.TRAIN_CSV}"
"""))

cells.append(md(r"""
### Hava durumu paneli

`W.load()` önbellekteki iki parquet dosyasını arar: yerel `data/interim/`, sonra
`/kaggle/input` altındaki Dataset'ler. Kaggle'da §0 bunları zaten
`/kaggle/working/data/interim/` altına açtığı için indirme yapılmaz.

Panel yine de eksikse `W.build()` Open-Meteo'dan çeker — bunun için internet
gerekir ve ~7 dakika sürer. Normal koşuda bu dala girilmez.
"""))

cells.append(code(r"""
try:
    wx = W.load()
    print("hava durumu paneli bulundu ->", W.DAILY_CACHE)
except FileNotFoundError as e:
    print(e, "\n")
    print("Gömülü panel bulunamadı; Open-Meteo'dan indiriliyor (~7 dk, internet gerekir)")
    wx = W.build()

print(f"hava durumu: {wx.shape}  {wx.tarih.min().date()} -> {wx.tarih.max().date()}  "
      f"{wx.ilce.nunique()} ilçe")
assert wx.tarih.max() >= pd.Timestamp(C.TEST_END), "hava durumu ufku kapsamıyor"
"""))

cells.append(md(r"""
## 1. Yükleme

`data.py`, `lokasyon` alanını `il` / `bolge` / `ilce` olarak ayrıştırır ve
dağıtım merkezi hiyerarşisini taşıyan `tanim` öneklerini türetir. Değişken
derinlik işlemesine dikkat: İzmir satırları 3 seviyeli
(`İZMİR>METROPOL>KONAK`), Manisa satırları 2 seviyeli (`MANİSA>KULA`) ve son
*konumsal* parçayı almak, bütün Manisa satırlarında `ilce` alanına sessizce
`<NA>` yazar — eğitim verisinin %27'si.
"""))

cells.append(code(r"""
tr = D.load_train()
te = D.load_test()
print(f"eğitim {tr.shape}  {tr.tanim.nunique():,} trafo")
print(f"test   {te.shape}  {te.tanim.nunique():,} trafo")
assert tr.ilce.isna().sum() == 0 and te.ilce.isna().sum() == 0, "ilce ayrıştırma regresyonu"
print(f"ilçe sayısı: {tr.ilce.nunique()}   testteki soğuk trafo: "
      f"{len(set(te.tanim) - set(tr.tanim)):,}")
"""))

cells.append(md(r"""
## 2. Sızıntı kapısı

Merkezî doğruluk kuralı: bir eğitim satırının öznitelikleri, o satırın
tarihinden **kesinlikle önceki** bir kesim tarihinde dondurulmuş olmalıdır. Bu
kural bir kez ihlal edildiğinde ortaya, naif temel model 1,04'teyken RMSLE 2,19
alan ama eğitimde mükemmel görünen bir model çıktı.

Eğitime işlemci gücü harcamadan önce kapıyı çalıştır. Tam takım birkaç dakika
sürer; `--fast` ile 400 trafoluk alt örneklemde saniyeler içinde biter ama
gönderim öncesi **tam** takım koşmalıdır.
"""))

cells.append(code(r"""
import subprocess
r = subprocess.run([sys.executable, str(SRC / "check_leakage.py")],
                   capture_output=True, text=True)
print(r.stdout[-2500:] or r.stderr[-2500:])
assert r.returncode == 0, "sızıntı kontrolleri başarısız -- gönderim yapma"
"""))

cells.append(md(r"""
## 3. Eğitim

Kayan başlangıçlı eğitim çerçevesi: her kesim için bir öznitelik bloğu, üst üste
yığılmış. Öznitelikler her bloğun kendi kesim tarihinde donduruluyor; böylece
bir eğitim satırının gördüğü tasarım matrisi, ufkun sunacağı biçimin tam olarak
aynısı oluyor.

Parametreler ayarlanmış küme. **`num_leaves=63` önemli**: önceki 255 değerinde
model 65 dış sütunu ezberliyor ve kış fold'u *kötüleşiyor*.
"""))

cells.append(code(r"""
import lightgbm as lgb
import train as T

PARAMS = {**T.PARAMS, "learning_rate": 0.02, "num_leaves": 63,
          "min_data_in_leaf": 300, "feature_fraction": 0.7}
ROUNDS = 1200   # tam eğitimde doğrulama kümesi yok, dolayısıyla erken durdurma da yok

cut = pd.Timestamp(C.TRAIN_END)
cuts = rolling_cutoffs(tr.tarih.min() + pd.Timedelta(days=120),
                       cut - pd.Timedelta(days=1), 30)
Xtr = build_training_frame(tr, cuts, horizon=C.HORIZON_DAYS,
                           max_target_date=cut, min_hist_days=120)
Xte = F.build(tr, te, cut)
cols = [c for c in F.feature_columns(Xtr) if c in Xte.columns]
Xte = T.align_categories(Xtr, Xte, cols)
print(f"eğitim {len(Xtr):,} satır | test {len(Xte):,} satır | {len(cols)} öznitelik "
      f"({sum(F.is_external(c) for c in cols)} tanesi dış kaynaklı)")
"""))

cells.append(code(r"""
ytr = np.log1p(Xtr[C.TARGET])          # log1p üzerinde L2 == ham ölçekte RMSLE
model = T.fit(Xtr, ytr, cols=cols, rounds=ROUNDS, params=PARAMS)
pred = np.clip(np.expm1(model.predict(Xte[cols])), 0, None)   # negatifler 0 puanlanır
print(f"tahmin: ortalama={pred.mean():.1f}  medyan={np.median(pred):.1f}  "
      f"sıfır={(pred == 0).sum():,}")
"""))

cells.append(md(r"""
## 4. Yazma ve doğrulama

Yüklemeden önce iki kapı:

- `check_submission.py` — `sample_submission.csv`'ye karşı id kapsamı ve veri tipi.
- `season_check.py` — yaz rampasını **havaya göre düzeltilmiş** bir beklentiyle
  karşılaştırır. Ham tahmin ortalamalarını 2025 gerçekleşmeleriyle
  karşılaştırmak yanlıdır: 2026 yazı Temmuz'da 2025'ten 2,5 °C daha serin geçti,
  yani 2025'in rampasını kopyalayan bir model yanlış olurdu ve naif kontrol onu
  geçirirdi.
"""))

cells.append(code(r"""
sub = pd.DataFrame({"id": Xte["id"].astype(str), C.TARGET: pred})
sub = D.load_sample_submission()[["id"]].merge(sub, on="id", how="left")
missing = sub[C.TARGET].isna().sum()
if missing:
    print(f"UYARI: {missing:,} id eşleşmedi -- 0 ile dolduruluyor")
    sub[C.TARGET] = sub[C.TARGET].fillna(0)

# Kaggle'da çıktı /kaggle/working/submission.csv olmak zorunda. Yolu config
# üzerinden kur: sabit "/kaggle" yazmak, bu hücreyi Kaggle dışında test
# edilemez yapıyordu.
OUT = ((C.KAGGLE_ROOT / "working" / "submission.csv") if C.ON_KAGGLE
       else C.SUBS / "sub_notebook.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)
sub.to_csv(OUT, index=False)
print(f"yazıldı: {OUT}  satır={len(sub):,}")
sub.head()
"""))

cells.append(code(r"""
for script in ("check_submission.py", "season_check.py"):
    print(f"\n===== {script} =====")
    r = subprocess.run([sys.executable, str(SRC / script), str(OUT)],
                       capture_output=True, text=True)
    print(r.stdout[-1800:] or r.stderr[-1800:])
"""))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3"}},
      "nbformat": 4, "nbformat_minor": 5}

out = pathlib.Path(__file__).resolve().parents[2] / "notebooks/kaggle/01-submission.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"wrote {out}")
print(f"  {len(cells)} cells "
      f"({sum(c['cell_type'] == 'code' for c in cells)} code), "
      f"bundle {_nbytes:,} B, modules: {', '.join(_mods)}")
