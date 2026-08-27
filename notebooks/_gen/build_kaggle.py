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
| hava durumu paneli | Add Input → Datasets → **gdz-weather-panel** (4 parquet dosyası) |
| internet | **kapalı** |

`src/` modüllerinin tamamı §0'da deftere gömülüdür. Hava durumu panelleri
Kaggle'ın 1 MB'lık defter kaynak sınırına sığmadığı için ayrı bir Dataset
olarak eklenir; `config.find_input()` onları `/kaggle/input` altında adlarıyla
bulur, sabit yol kullanmaz.

**Hava durumu Dataset'i nasıl oluşturulur** (bir kez): Kaggle → Datasets → New
Dataset → şu dört dosyayı yükle ve `gdz-weather-panel` adını ver:
`weather_daily.parquet`, `weather_clim.parquet`, `weather_agri.parquet`,
`weather_agri_clim.parquet` — hepsi yerelde `data/interim/` altında,
`.venv/bin/python src/weather.py` ile üretiliyor.

**Dış veri kullanılmaktadır** (Open-Meteo ERA5 hava durumu + Türkiye resmî tatil
takvimi) ve jüri defterinin kaynakça bölümünde beyan edilmiştir.
"""))

cells.append(md("""
## 0. Kurulum

Aşağıdaki hücre, deftere gömülü olan `src/` modüllerini `/kaggle/working`
altına açar. Paket sha256 ile doğrulanır. Hava durumu panelleri pakette değil;
ekli Dataset'ten okunur (§1).

`src/` tek doğruluk kaynağıdır; bu hücre `notebooks/_gen/build_kaggle.py`
tarafından oradan üretilir, elle düzenlenmez.
"""))

_install, _mods, _nbytes = install_source(NEEDS, weather=False)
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

`W.load()` dört parquet dosyasını sırayla arar: yerel `data/interim/`, sonra
`/kaggle/input` altındaki Dataset'ler (`config.find_input()`, sabit yol yok).
Kaggle'da bunlar **gdz-weather-panel** Dataset'inden gelir.

Panel bulunamazsa `W.build()` Open-Meteo'dan çeker — internet gerekir ve ~7
dakika sürer. Dataset ekliyse bu dala girilmez.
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

Parametreler taranmış küme (`src/capacity_sweep.py`): `num_leaves=31`,
`min_data_in_leaf=100`. **Kapasite kritik**: ilk denemedeki 255 değerinde model
65 dış sütunu ezberliyordu ve kış fold'u *kötüleşiyordu*.

**Tur sayısı kapasiteden bağımsız okunamaz** — bunu liderlik tablosunda
öğrendik. `num_leaves` 63'ten 31'e inince ağaç başına kapasite yarıya düşer;
aynı toplam karmaşıklık için tur sayısının yaklaşık iki katına çıkması gerekir.
Bir ara gönderimde ikisi ters yönde değiştirildi (31 yaprak **ve** 800 tur):
model, 1,06963 puan alan referansa göre `yaprak × tur` cinsinden **üçte bir**
kapasiteyle eğitildi ve puan 1,09317'ye geriledi. Aşağıdaki 2000 tur, 31
yaprakta referansın etkin karmaşıklığını geri veriyor.
"""))

cells.append(code(r"""
import lightgbm as lgb
import train as T

PARAMS = {**T.PARAMS, "learning_rate": 0.02, "num_leaves": 31,
          "min_data_in_leaf": 100, "feature_fraction": 0.7}
ROUNDS = 2000       # 31 yaprakta wx1 referansının etkin karmaşıklığı (bkz. yukarısı)
BLEND_ALPHA = 1.0   # karışım KAPALI -- gerekçe aşağıdaki hücrede
FEATURES = "agrilite"   # tam tarımsal blok yerine dar hali; ölçüm jüri defteri §7
COLD_PRIOR = 0.0    # geçmişi olmayan sayaçlarda modele verilen ağırlık (0 = tamamen önsel)
COLD_SEAS = 1.0     # o önselde mevsim şeklinin ağırlığı -- 0 YAPMAYIN, aşağıya bakın

cut = pd.Timestamp(C.TRAIN_END)
cuts = rolling_cutoffs(tr.tarih.min() + pd.Timedelta(days=120),
                       cut - pd.Timedelta(days=1), 30)
Xtr = build_training_frame(tr, cuts, horizon=C.HORIZON_DAYS,
                           max_target_date=cut, min_hist_days=120)
Xte = F.build(tr, te, cut)
cols = [c for c in F.feature_columns(Xtr, FEATURES) if c in Xte.columns]
Xte = T.align_categories(Xtr, Xte, cols)
print(f"eğitim {len(Xtr):,} satır | test {len(Xte):,} satır | {len(cols)} öznitelik "
      f"({sum(F.is_external(c) for c in cols)} tanesi dış kaynaklı)")
"""))

cells.append(code(r"""
ytr = np.log1p(Xtr[C.TARGET])          # log1p üzerinde L2 == ham ölçekte RMSLE
model = T.fit(Xtr, ytr, cols=cols, rounds=ROUNDS, params=PARAMS)

# Naif temel modelle log-uzayı karışımı denendi ve KAPATILDI (BLEND_ALPHA=1,0).
# Fold taraması 0,7'yi öneriyordu, ama o oyu veren iki fold yapısal olarak
# yanıltıcıydı: naif tahmin `m_month_dev`'i, yani trafonun HEDEF AYA ait kendi
# geçmişini kullanır ve o iki fold'da hedef aylar geçmişte hiç yok (%0 kapsama),
# dolayısıyla naif orada mevsim görüşü olmayan sade bir seviye tahmincisi --
# kolay bir karışım ortağı. Gerçek kesimde ise Nis-Tem 2025 geçmişte var (%36
# kapsama) ve naif, 2025'in SICAK yazını 2,5 °C daha serin geçen 2026'ya
# kopyalıyor. Aynı yapıya sahip tek fold (dec_mar) karışıma zaten hayır demişti.
# Liderlik tablosu bunu doğruladı; ağırlık 1,0'a alındı.
pred_log = (BLEND_ALPHA * model.predict(Xte[cols])
            + (1 - BLEND_ALPHA) * Xte["naive_log"].to_numpy())

# SOĞUK BAŞLANGIÇ YÖNLENDİRMESİ -- bir sonraki hücrede gerekçesi var.
# Geçmişi olmayan sayaçların satırları modelden değil hiyerarşik önselden
# tahmin edilir. Bu bir SON İŞLEM adımıdır: eğitimi hiç değiştirmez, dolayısıyla
# liderlik tablosunda kalibre edilen tur sayısı geçerliliğini korur.
pred_log = T.apply_cold_prior(pred_log, Xte, COLD_PRIOR, COLD_SEAS)

pred = np.clip(np.expm1(pred_log), 0, None)   # negatifler 0 puanlanır
print(f"tahmin: ortalama={pred.mean():.1f}  medyan={np.median(pred):.1f}  "
      f"sıfır={(pred == 0).sum():,}")
"""))

cells.append(md(r"""
### 3b. Soğuk başlangıç: geçmişi olmayan sayaçlar modelden alınmaz

Test satırlarının **%22,2'si** eğitimde hiç görülmemiş sayaçlara ait ve toplam
**kare hatanın %63-72'si** orada. Ölçüm şu: bu satırlarda güçlendirilmiş model,
kendisine verilen bir girdi sütunundan (`lvl_est`) **daha kötü**.

| fold | soğuk satır payı | model | `lvl_est` önseli |
|---|---|---|---|
| `aug_sep_2025` | %3,8 | 1,8992 | **1,7168** |
| `dec_mar_2026` | %13,9 | 1,9325 | **1,8487** |
| `sep_dec_2025` | %21,2 | 2,2128 | **1,9275** |

Sebep yapısal: eğitim çerçevesinin yalnızca %11'i soğuk satır, bölünmeler
sıcak satırlara göre seçiliyor ve soğuk bir satırın tüm `m_*` öznitelikleri
NaN olduğu için ağaçta NaN'ın varsayılan yönüne düşüyor. Model bu satırlarda
yayılım ekliyor ama bilgi eklemiyor: tahmin sd'si 1,08'e karşı önselin 0,91'i,
ama gerçekle korelasyon 0,352'ye karşı önselin **0,411**'i.

Bu yüzden `is_cold == 1` satırları `lvl_est + seas_dev` ile değiştiriliyor:

- **`lvl_est`** artık *iç içe* (ebeveyne çapalı) ampirik-Bayes önseli
  (`features.NEST_LAYERS`). Eski düz `g_*` tabloları her grubu **küresel**
  ortalamaya çekiyordu; bir `tanim_p6` grubunda ortanca **3** sayaç var, yani
  k=10 onu %77 oranında genel ortalamaya geri çekip `guc` sinyalini
  rafine etmek yerine yok ediyordu. Her katmanı bir üst katmana çekmek
  (`guc` → `ilce×guc` → `tanim_p6`) örneklem dışı soğuk R²'yi
  **0,040'tan 0,151'e** çıkarıyor.
- **`seas_dev`** (`COLD_SEAS = 1.0`) mevsim şeklini korur. Fold'lar
  λ=0'ı tercih eder ama bu bir yanılsamadır: test edilen sekiz kesimin dördünde
  `seas_dev` soğuk satırlarda **tam olarak sıfırdır** (geçmiş hedef aylara
  ulaşmıyor), kalanlarda hedef pencere kıştır ve gerçek bir rampa yoktur.
  Gerçek kesimde geçmiş 15 ay olduğu için indeks Nis-Tem'i kapsar ve soğuk
  sayaçlar için **+0,625 log birimlik (×1,87)** bir Tem-May rampası önerir;
  2025 gerçekleşmeleri aynı aylarda **+0,647 (×1,91)** veriyor. Kalibre.
  λ=0 yapmak 60.495 soğuk Temmuz satırını ~0,36 log birim düşük tahmin ederdi
  -- karışımı liderlik tablosunda 0,023 puana mal eden hatanın aynısı.

Fold ölçümü (aynı model, yalnız son işlem farkı):

| fold | yönlendirmesiz | yönlendirmeli |
|---|---|---|
| `dec_mar_2026` | 1,0025 | **0,9856** |
| `sep_dec_2025` | 1,3202 | **1,2219** |

Kazanç soğuk satır payıyla birlikte büyüyor; testin payı (%22,2) `sep_dec`'in
payına (%21,2) en yakın olanı.

**Reddedilenler (ölçümle):** soğuk satırları ağırlıklandırma (×3, ×8 -> 1,9833
ve 2,0092, yani daha kötü); yalnız soğuk satırlarla ayrı model (1,9274, önselden
iyi değil); `--base-margin lvl_est` (fold toplamını kazanıyor ama **yaz
fold'unu kaybediyor**, 0,8121'e karşı 0,7264, ve `best_iteration` 48/315/12
arasında savruluyor -- sabit tur sayısıyla tek atışlık bir yarışmada
kullanılamaz).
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
