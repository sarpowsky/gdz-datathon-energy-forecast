# -*- coding: utf-8 -*-
"""Regenerate notebooks/kaggle/01-submission.ipynb (Turkish, self-contained)."""
import json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _common import VERIFY, code, install_source, md

NEEDS = ["train", "recipe", "check_leakage", "check_submission", "season_check",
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
`weather_agri_clim.parquet` — hepsi depoda `data/external/` altında (CC BY
4.0); `.venv/bin/python src/weather.py` onları Open-Meteo'dan yeniden üretir.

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

`W.load()` dört parquet dosyasını sırayla arar: yerel `data/interim/`,
depodaki `data/external/`, sonra `/kaggle/input` altındaki Dataset'ler
(`config.find_input()`, sabit yol yok). Kaggle'da bunlar **gdz-weather-panel** Dataset'inden gelir.

**Burada indirmeye çalışılmaz, bilerek.** Open-Meteo'nun ücretsiz kotası
istek *sayısına* değil ağırlığına (konum × gün × değişken) bakar; 47 ilçe için
2015–2024 iklim normali tek başına saatlik kotayı bitiriyor ve kalan çekim
HTTP 429 alıyor. Dahası her Save & Run All boş bir `/kaggle/working` ile
başlar: indirme başarılsa bile **her koşuda baştan** indirmek gerekirdi.
Panel bu yüzden Dataset olarak eklenir, indirilmez.
"""))

cells.append(code(r"""
try:
    wx = W.load()
except FileNotFoundError as e:
    # Kasten hızlı ve net hata: eskiden burada W.build() çağrılıyordu, 18 dakika
    # indirme denedikten sonra 429 ile koşuyu komple düşürüyordu.
    raise SystemExit(
        f"{e}\n\n"
        "gdz-weather-panel Dataset'i ekli değil.\n"
        "  Add Input -> Datasets -> gdz-weather-panel  (4 parquet, ~1.4 MB)\n"
        "Dataset yoksa bir kez oluştur: Kaggle -> Datasets -> New Dataset ->\n"
        "  weather_daily.parquet, weather_clim.parquet,\n"
        "  weather_agri.parquet, weather_agri_clim.parquet\n"
        "  (depoda data/external/ altında; `.venv/bin/python src/weather.py` üretir)\n\n"
        "Buradan indirme YOK: Open-Meteo ücretsiz kotası 47 ilçe × 10 yıllık iklim\n"
        "normalini kaldırmıyor (HTTP 429), ve her Save & Run All boş bir\n"
        "/kaggle/working ile başladığı için indirme her koşuda tekrarlanırdı."
    ) from None

print("hava durumu paneli bulundu ->", W.DAILY_CACHE)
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
kapasiteyle eğitildi ve puan 1,09317'ye geriledi. 2000 tur, 31 yaprakta o
referansın etkin karmaşıklığını geri veriyordu.

**Ama tur sayısını belirleyen şey kapasite değil, MEVSİM.** 2000'i seçerken
gerekçe "tam eğitim ~2 kat satır görüyor, demek ki optimum daha yukarıda"
şeklindeydi; bu çıkarım kayıtlı ölçümlerle **çelişiyor**. Vaktinden önce
durdurma ile ölçülmüş `best_iter` değerleri (sıcak satırlarda, yani gemiye
alınan `COLD_PRIOR = 0` yapılandırmasının popülasyonunda), `agrilite` ailesinin
bütün koşuları:

| fold | kesim | doğrulama mevsimi | eğitim satırı | `best_iter` |
|---|---|---|---|---|
| `aug_sep_2025` | 2025-07-31 | **yaz** | 430.620 | **3939 – 4990** |
| `sep_dec_2025` | 2025-08-31 | sonbahar | *yazdan fazla* | **138 – 161** |
| `dec_mar_2026` | 2025-11-30 | kış | 1.731.182 | **230 – 315** |

`sep_dec_2025`'in kesimi `aug_sep_2025`'inkinden 31 gün **sonra**, yani daha
**çok** satırla eğitiliyor — ve optimumu 30 kat düşüyor. Kışın satırı yazın 4
katı, optimumu ise sonbaharınkinden yüksek. Satır sayısıyla ilişki iki yönde de
monoton değil. **Optimal tur sayısını doğrulama mevsimi belirliyor**, ölçek
değil — ve ufuk Nisan–Temmuz.

Mevsim eşleşen tek fold'da 2000, zirvenin **2,5 kat altında** kalıyor
(`best_iter = 4990`, üst sınır 5000, sabır 150 — yani eğri hiç dönmedi; yedi
`agrilite` koşusunun beşi tam orada, kalan ikisi 4694 ve 3939).

**Sonra bunu liderlik tablosunda ölçtük, ve tablo iki değeri ayırt edemedi.**
Aynı tarif 3000 turla gönderildi (#11): **1,03996**, 2000 turun **1,03992**'sine
karşı. Fark **+0,00004**, yani eşleştirilmiş gürültünün **0,016σ'sı** — kayıttaki
en küçük hareket. Oysa fold eğrisi bu adım için kışta **+0,0252**, yazda
**−0,0040** vaat ediyordu; gerçekleşen, kış kolunun **0,0016 katı**. Bu, jüri
defteri §8'in 7. kısıtının en keskin doğrulaması: üç şartı geçmek işareti verir,
**büyüklüğü vermez**.

**Aşağıdaki sabit (`src/recipe.py`) 3000, çünkü final sonuç bu koldan
geldi.** Özel tablodaki skor (**1,03576**, 493 takım arasında 91.) #11'e ait.
#11'in ardından sabit bir süre 2000'e alınmıştı: skor [2000, 3000] aralığında **düz** görünüyordu ve 2000,
genel tablodaki en iyi skorun (#10, 1,03992) tarifiydi, üstelik 1,77 kat daha
ucuz. Depo "final" derken sonucu gerçekten üreten tarifi kastediyor. Bu, 3000'in
**daha iyi** olduğu anlamına gelmiyor: #10'un özel skoru kayıtlı değil ve genel
tablo iki kolu ayıramadı. Mevsim tablosu yukarıda duruyor çünkü **doğru bir
ölçüm**: satır sayısı gerekçesini haklı olarak yıktı. Ondan çıkan sonuç "demek
ki optimum daha yukarıda" değil, **"fold optimumu mevsimsel, ve tablo farkı
zaten göremiyor."**
"""))

cells.append(code(r"""
import lightgbm as lgb
import recipe as R
import train as T

# Final tarif tek kaynakta: src/recipe.py. `src/reproduce.py` aynı sabitleri
# oradan okur. Değer değiştirmek için recipe.py'yi düzenleyip bu defteri
# `notebooks/_gen/build_kaggle.py` ile yeniden üretin. Aşağıdaki adlar yalnızca
# okunabilirlik için; gerekçeler bu defterin 3b–3f bölümlerinde.
ROUNDS = R.ROUNDS           # 3000: özel tablo skoru bu koldan (#11); [2000, 3000] genel tabloda düz
SEEDS = R.SEEDS             # beş tohumun log-uzayı ortalaması (ledger §k), aşağıdaki hücre
FEATURES = R.FEATURES       # "agrilite": tam tarımsal blok yerine dar hali; jüri defteri §7
BLEND_ALPHA = R.BLEND_ALPHA # 1,0 = karışım KAPALI -- gerekçe aşağıdaki hücrede
COLD_PRIOR = R.COLD_PRIOR   # geçmişi olmayan trafolarda modele verilen ağırlık (0 = tamamen önsel)
COLD_SEAS = R.COLD_SEAS     # o önselde mevsim şeklinin ağırlığı -- 0 YAPMAYIN (3b);
                            # 1,35'e çıkarmak denendi ve ELENDİ: (c) şartı düşüyor
BOUNDARY = R.BOUNDARY       # kısmi okuma düzeltmesi, KAPALI. Ölçüldü (ledger #9): -0,0017
                            # bekledik, +0,00002 aldık. True, #9'u (1,04214) birebir üretir (3d)
DROP_COLD_TRAIN = R.DROP_COLD_TRAIN   # KAPALI. True, #7'yi üretir: 1,04236 -> 1,05094,
                                      # yani İŞARET YANLIŞTI (3e)

# Hiyerarşik önsel yalnızca kesimde HÂLÂ ÖLÇÜM GÖNDEREN trafolar üzerinden
# kurulur (PRIOR_ACTIVE_DAYS = 91, ledger #6), `guc` sıralı bir eksen olarak
# girer ve `tanim_p6`'nın üstüne bir `tanim_len` katmanı eklenir (ledger #8).
# Üçü de yalnızca `g_nested_active` sütununu değiştirir; o sütun
# `features.DROP` içinde olduğu için model onu görmez (3c, 3f).
R.configure(F)
print(f"tarif: {ROUNDS} tur × {len(SEEDS)} tohum, öznitelik={FEATURES}, "
      f"parametre={R.PARAMS}")

cut = pd.Timestamp(C.TRAIN_END)
cuts = rolling_cutoffs(tr.tarih.min() + pd.Timedelta(days=R.MIN_HIST_DAYS),
                       cut - pd.Timedelta(days=1), R.CUTOFF_STEP)
Xtr = build_training_frame(tr, cuts, horizon=C.HORIZON_DAYS,
                           max_target_date=cut, min_hist_days=R.MIN_HIST_DAYS)

# Ledger #7'de denendi ve geri alındı; anahtar burada duruyor (3e).
Xtr = T.drop_cold_training_rows(Xtr, DROP_COLD_TRAIN)

Xte = F.build(tr, te, cut)
cols = [c for c in F.feature_columns(Xtr, FEATURES) if c in Xte.columns]
Xte = T.align_categories(Xtr, Xte, cols)
print(f"eğitim {len(Xtr):,} satır | test {len(Xte):,} satır | {len(cols)} öznitelik "
      f"({sum(F.is_external(c) for c in cols)} tanesi dış kaynaklı)")
"""))

cells.append(code(r"""
ytr = np.log1p(Xtr[C.TARGET])          # log1p üzerinde L2 == ham ölçekte RMSLE

# TOHUM ORTALAMASI (ledger §k). `feature_fraction=0,7` ve `bagging_fraction=0,8`
# uyumu gerçekten tohuma bağlı kılıyor: aynı tarifi farklı tohumlarla koşan iki
# gönderim SICAK satırlarda 0,0991 log birimi (RMS) farkla ayrılıyor. Beş tohumla
# ÖLÇTÜK -- satır başına tohumlar arası sd, sıcak satırlarda sigma = 0,0701;
# soğuk satırlarda tam olarak 0, çünkü onlar önsele yönlendiriliyor ve modele
# hiç uğramıyor. k tohumun ortalaması sıcak kare hatadan sigma^2*(1-1/k)
# siliyor. Tek elemanlı SEEDS = eski tek-tohumlu davranış.
#
# Binleme (Dataset kurulumu) tohumdan bağımsız ve bir fit'ten pahalı, o yüzden
# BİR KEZ kurulup k tohumda yeniden kullanılıyor -- k=5 için ~4 kat bin işi
# tasarrufu ve tepe bellek tek fit'inkiyle aynı kalıyor.
dtr = lgb.Dataset(Xtr[cols], ytr, free_raw_data=False)
seed_preds = []
for _s in SEEDS:
    # Yalnızca EĞİTİM zamanı tohumları değişiyor. `data_random_seed` (ve onu
    # türeten `seed`) Dataset kurulduktan sonra DEĞİŞTİRİLEMEZ -- LightGBM
    # doğrudan hata veriyor -- çünkü o tohum binleme aşamasını yönetir ve biz
    # binlemeyi bilerek paylaşıyoruz. Sonuç: bu topluluğun çeşitliliği, σ'yı
    # ölçtüğümüz düzenekten (her tohum için ayrı süreç, dolayısıyla ayrı
    # binleme) bir tık DAR. Yani beklenen kazanç −0,0015'in biraz ALTINDA
    # kalır; iddia bu yönde muhafazakâr.
    _p = R.lgb_params(T.PARAMS, _s)
    _m = T.fit(None, None, cols=cols, rounds=ROUNDS, params=_p, dtrain=dtr)
    seed_preds.append(_m.predict(Xte[cols]))
    print(f"  tohum {_s}: ortalama tahmin {np.expm1(seed_preds[-1]).clip(0).mean():.1f}")
    del _m

# ORTALAMA LOG UZAYINDA ALINIYOR, ham ölçekte değil. RMSLE'nin optimal nokta
# tahmini E[log1p(y)] olduğu için ortalanacak büyüklük de log uzayındaki tahmin;
# ham ölçekte ortalamak Jensen nedeniyle yukarı yanlı bir tahmin verirdi.
model_log = np.mean(seed_preds, axis=0)
print(f"{len(SEEDS)} tohum ortalandı | tohumlar arası sd (tüm satırlar): "
      f"{np.std(seed_preds, axis=0, ddof=1).mean():.4f}")

# Naif temel modelle log-uzayı karışımı denendi ve KAPATILDI (BLEND_ALPHA=1,0).
# Fold taraması 0,7'yi öneriyordu, ama o oyu veren iki fold yapısal olarak
# yanıltıcıydı: naif tahmin `m_month_dev`'i, yani trafonun HEDEF AYA ait kendi
# geçmişini kullanır ve o iki fold'da hedef aylar geçmişte hiç yok (%0 kapsama),
# dolayısıyla naif orada mevsim görüşü olmayan sade bir seviye tahmincisi --
# kolay bir karışım ortağı. Gerçek kesimde ise Nis-Tem 2025 geçmişte var (%36
# kapsama) ve naif, 2025'in SICAK yazını 2,5 °C daha serin geçen 2026'ya
# kopyalıyor. Aynı yapıya sahip tek fold (dec_mar) karışıma zaten hayır demişti.
# Liderlik tablosu bunu doğruladı; ağırlık 1,0'a alındı.
pred_log = (BLEND_ALPHA * model_log
            + (1 - BLEND_ALPHA) * Xte["naive_log"].to_numpy())

# SOĞUK BAŞLANGIÇ YÖNLENDİRMESİ -- bir sonraki hücrede gerekçesi var.
# Geçmişi olmayan trafoların satırları modelden değil hiyerarşik önselden
# tahmin edilir. Bu bir SON İŞLEM adımıdır: eğitimi hiç değiştirmez, dolayısıyla
# liderlik tablosunda kalibre edilen tur sayısı geçerliliğini korur.
pred_log = T.apply_cold_prior(pred_log, Xte, COLD_PRIOR, COLD_SEAS)

# KISMİ OKUMA DÜZELTMESİ (3c) -- şimdilik kapalı; her yüklemede tek değişiklik.
pred_log = T.apply_boundary(pred_log, Xte, tr, BOUNDARY)

pred = np.clip(np.expm1(pred_log), 0, None)   # negatifler 0 puanlanır
print(f"tahmin: ortalama={pred.mean():.1f}  medyan={np.median(pred):.1f}  "
      f"sıfır={(pred == 0).sum():,}")
"""))

cells.append(md(r"""
### 3b. Soğuk başlangıç: geçmişi olmayan trafolar modelden alınmaz

Test satırlarının **%22,2'si** eğitimde hiç görülmemiş trafolara ait ve toplam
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
  ortalamaya çekiyordu; bir `tanim_p6` grubunda ortanca **3** trafo var, yani
  k=10 onu %77 oranında genel ortalamaya geri çekip `guc` sinyalini
  rafine etmek yerine yok ediyordu. Her katmanı bir üst katmana çekmek
  (`guc` → `ilce×guc` → `tanim_p6`) örneklem dışı soğuk R²'yi
  **0,040'tan 0,151'e** çıkarıyor.
- **`seas_dev`** (`COLD_SEAS = 1.0`) mevsim şeklini korur. Fold'lar
  λ=0'ı tercih eder ama bu bir yanılsamadır: test edilen sekiz kesimin dördünde
  `seas_dev` soğuk satırlarda **tam olarak sıfırdır** (geçmiş hedef aylara
  ulaşmıyor), kalanlarda hedef pencere kıştır ve gerçek bir rampa yoktur.
  Gerçek kesimde geçmiş 15 ay olduğu için indeks Nis-Tem'i kapsar ve soğuk
  trafolar için **+0,625 log birimlik (×1,87)** bir Tem-May rampası önerir;
  2025 gerçekleşmeleri aynı aylarda **+0,647 (×1,91)** veriyor. Kalibre.
  λ=0 yapmak 60.495 soğuk Temmuz satırını ~0,36 log birim düşük tahmin ederdi
  -- karışımı liderlik tablosunda 0,023 puana mal eden hatanın aynısı.

Fold ölçümü (aynı model, yalnız son işlem farkı):

| fold | yönlendirmesiz | yönlendirmeli |
|---|---|---|
| `dec_mar_2026` | 1,0025 | **0,9856** |
| `sep_dec_2025` | 1,3202 | **1,2219** |

Kazanç soğuk satır payıyla birlikte büyüyor. Fold'lardan liderlik tablosuna
taşıdığımız beklenti −0,02 ile −0,09 arasıydı; **gerçekleşen −0,0147 oldu**,
yani "muhafazakâr" uçtan da düşük. Nedeni sonradan ölçüldü ve önceden
görülebilirdi: yukarıdaki üç fold'un ikisinde `seas_dev` soğuk satırlarda
**tam olarak sıfır**, yani orada ölçtüğümüz şey sade bir *seviye* tahmincisi.
Gerçek kesimde aynı kod ayrıca ×1,87'lik bir mevsim rampası bindiriyor.
Ayrıca `sep_dec`, soğuk *payı* teste en yakın olan fold olsa da modeli en zayıf
olan fold (245 turda erken duruyor, sade naifi bile geçemiyor) -- yani en çok
kurtarılacak yeri olan fold. **Fold'ları nüfus payına göre değil, modelin
olgunluğuna ve satırların yaşadığı mevsime göre eşleştirmek gerekiyor.**

**Reddedilenler (ölçümle):** soğuk satırları ağırlıklandırma (×3, ×8 -> 1,9833
ve 2,0092, yani daha kötü); yalnız soğuk satırlarla ayrı model (1,9274, önselden
iyi değil); `--base-margin lvl_est` (fold toplamını kazanıyor ama **yaz
fold'unu kaybediyor**, 0,8121'e karşı 0,7264, ve `best_iteration` 48/315/12
arasında savruluyor -- sabit tur sayısıyla tek atışlık bir yarışmada
kullanılamaz).
"""))

cells.append(md(r"""
### 3c. Önsel ÖLÜ bir filo üzerinden kuruluyordu

Soğuk satırları yönlendirdiğimiz önsel, geçmişte *hiç görünmüş* her trafonun
seviyesinden kuruluyordu. Oysa gerçek kesimde **5.344 geçmiş trafonun 740'ı
(%13,8) 91 günden uzun süredir ölçüm göndermiyor** ve bu trafoların ortalama
log seviyesi **5,641**, çalışan filonunki ise **6,406**. Ölmüş trafolar her grup
ortalamasını aşağı çekiyor -- oysa yeni devreye alınacak bir trafo, tanımı
gereği çalışan bir trafotır.

Gerçekten soğuk trafolar üzerinde, beş kesimde, modelden bağımsız ölçüm:

| önsel şu filodan kuruluyor | soğuk RMSLE | sapma (gerçek − önsel) |
|---|---|---|
| geçmişteki tüm trafolar | 1,9334 | +0,319 |
| **hâlâ ölçüm gönderenler** | **1,9127** | **+0,092** |

Beş kesimin **beşinde de** kazanıyor. Eşik ayarlanmış bir parametre değil, bir
basamak: 3 günden 91 güne kadar her kesim 1,913-1,914 veriyor, yalnızca "hiç
filtreleme" 1,933 veriyor. Mekanizma da doğrulanıyor -- kazanç, filonun ölü
oranıyla beş kesimde **r = 0,977** korelasyonda, ve gerçek kesimin %13,8'i
ölçülen aralığın *içinde* kalıyor (ekstrapolasyon değil).

Fold'larda, gemiye alınan tarifin üstüne:

| fold | model | Δ | soğuk | Δ | sıcak |
|---|---|---|---|---|---|
| `aug_sep_2025` | 0,7083 | −0,0005 | 1,7109 | −0,0059 | 0,6368 (aynı) |
| `dec_mar_2026` | 0,9786 | −0,0070 | 1,8426 | −0,0264 | 0,7502 (aynı) |
| `sep_dec_2025` | 1,2205 | −0,0014 | 1,9235 | −0,0040 | 0,9466 (aynı) |

**Sıcak satırlar üç fold'da da bit düzeyinde aynı.** `g_nested_active`
`features.DROP` içinde, yani model onu hiç görmüyor: bu da tıpkı `COLD_PRIOR`
gibi saf bir son işlem adımı, tur sayısı kalibrasyonu bozulmuyor.

### 3d. Her trafonun ilk ve son günü kısmi okuma (bu yüklemede KAPALI)

Bir trafonun kendi *iç* satırlarına göre:

| | n | ortalama sapma | ham oran |
|---|---|---|---|
| çalışma başlangıcı | 4.868 | **−0,622** | 0,545 |
| çalışma sonu | 3.008 | **−0,993** | 0,339 |
| tek günlük çalışma | 462 | **−1,813** | — |
| iç satırlar | 1.211.022 | −0,000 | 1,000 |
| *dosya kenarındaki başlangıç (sansürlü)* | 2.059 | −0,072 | — |
| *dosya kenarındaki son (sansürlü)* | 3.910 | −0,055 | — |

Son iki satır kontrol grubudur: trafo değil de *dosya* bittiği için son olan
satırlarda basamak yok. Yani bu bir trafo okuma artefaktıdır, plato tanımının
artefaktı değil. Bir başlangıç okuması kabaca yarım gün (0,545), bir bitiş
okuması kabaca üçte bir.

Testte 4.764 satır (%0,667) sansürsüz sınır: 3.778 başlangıç, 904 bitiş, 82 tek
günlük. Değeri ≈ **−0,0017**, yani tek başına liderlik tablosu gürültüsünün
**içinde** — ve bu yüklemede açıyoruz (`BOUNDARY = True`).

Bu ikisi çelişmiyor ve ayrımı açıkça yazmakta fayda var, çünkü bu projede
**iki ayrı kapı** işletiyoruz (§3g):

- *Sınıflandırma:* üç şartın üçü de geçiyor. Ölçüm modelden bağımsız (sınır
  satırlarıyla iç satırlar arasındaki fark, sansür kontrolüyle birlikte),
  mekanizma gerçek kesimde sayılabiliyor (4.764 satır), ve şart (c) burada
  tanım gereği sağlanıyor: kaydırma sabitleri **tam geçmiş üzerinde** kestirildi,
  yani gerçek kesim ekstrapolasyon değil, kestirim nüfusunun ta kendisi.
  Dolayısıyla **işarete güveniyoruz.**
- *Okunabilirlik:* −0,0017, eşleştirilmiş gürültünün (%100 tabloda 0,0025)
  **0,7σ'sı.** Yani bu yükleme `--boundary`'yi **ölçmeyecek.**

Kural: birinci kapıyı geçip ikincisinde kalan bir aday, **bedavaysa gönderilir**
— beklenen işaret güvenilir ve negatiftir — ama **sınama diye anlatılmaz** ve
dönen sayıya bakıp çerçeve güncellenmez.

**Sonuç (ledger #9): −0,0017 bekledik, +0,00002 aldık — 0,008σ, yani skor
değişmedi.** Tam olarak öngörülen şey. Tahminle sonuç en fazla 0,69σ uzaklıkta
olduğu için bu bir çürütme **değil**, ve bu yüzden çerçeve güncellenmiyor.

Yine de bir ayrımı doğru koymak gerekiyor. Yukarıdaki σ sütunu "bu sonuç *özel*
satırlar hakkında ne söylüyor" sorusunu yanıtlıyor. **Genel tablonun kendi
satırlarında** ölçüm bundan daha keskin: iki gönderim aynı satırlarda
puanlandığı için aradaki tek gürültü kaynağı LightGBM'in koşumdan koşuma float
değişkenliği, o da RMSLE farkında ~1,3e-6 (satır başına 0,0011 log birim; soğuk
satırlar zaten deterministik yönlendiriliyor). Yani **+0,00002, float tabanının
7–15 katı: gerçek bir ölçüm.** `--boundary` gördüğümüz satırlarda ≈0 üretti.

Bu yüzden **bu hücre `BOUNDARY = False` ile, yani #8 yapılandırmasıyla duruyor**:
birincil aday, her adımı tabloda ters işaret göstermemiş tek tarif. `True`
yapmak #9'u birebir üretir ve o da ikinci aday. İkisi arasındaki fark 0,00002,
yani pratikte yok — seçimi *ilkeye* göre yapıp orada bırakıyoruz.

**Sızıntı açısından:** hangi `(tanim, tarih)` çiftlerinin *var olduğu* bir
girdidir, etiket değil -- `test.csv` satır kümesini bize veriyor. Bu yüzden
kesim kuralının kapsamında değil, ve `check_leakage.py` §6 bunu mekanik olarak
doğruluyor: kesim sonrası tüm hedefleri bozduğunuzda kaydırma vektörü bit
düzeyinde aynı çıkıyor.
"""))

cells.append(md(r"""
### 3e. Soğuk satırlar EĞİTİM çerçevesinden çıkarıldı — bu yüklemenin değişikliği

Eğitim çerçevesinin **%14,0'ı** soğuk satır, ve `COLD_PRIOR = 0.0` yüzünden bu
satırların model tahmini test anında **atılıyor**. Yani yönlendirildikleri
satırlara yardım edemezler, buna karşılık bölünmeleri modeli hiç kullanmadığımız
bir nüfusa doğru çekerler: soğuk bir satırın tüm `m_*` öznitelikleri NaN'dır ve
ağaçta NaN'ın varsayılan yönüne düşer.

**Ölçüm anlam kazanmadan önce iki karıştırıcının elenmesi gerekti; ikisi de
etkiden büyüktü.**

**1 — Erken durdurma (2026-08-30'da DÜZELTİLDİ).** Fold düzeneği, soğuk
satırları *içeren* bir doğrulama kümesinde erken duruyordu; oysa o satırların
tahminleri atılıyor. Yani durdurma kuralı, modeli hiç kullanmadığımız bir nüfus
tarafından yönetiliyordu ve sıcak satırlar için **çok erken** duruyordu.
Artık yalnızca sıcak satırları dinliyor (`train.py --early-stop`). Soğuk satırlar tutulduğunda, sıcak RMSLE:

| fold | erken durdurmalı | sabit 2000 tur | best_iter |
|---|---|---|---|
| `dec_mar_2026` | 0,7400 | **0,7233** | 295 |
| `sep_dec_2025` | 0,9396 | **0,8678** | 164 |
| `aug_sep_2025` | 0,6476 | 0,6468 | 1992 |

Bu, dokümanlardaki **her** fold sıcak sayısının kötümser olduğu anlamına gelir;
`sep_dec_2025`'te 0,072 kadar. O fold ~160 turda duruyor ve basitçe *yetersiz
eğitilmiş* — "model `sep_dec_2025`'te naifi kaybediyor" gözlemi için soğuk
payından çok daha iyi bir açıklama. Tam uyumda erken durdurma **yok**
(`ROUNDS` sabit), dolayısıyla gemiye alınanı tarif eden sütun sağdaki.

**2 — Çerçeve boyutu.** `dec_mar_2026` üzerinde **aynı sayıda rastgele SICAK**
satır atıldığında sıcak RMSLE 0,7418 çıkıyor; hepsini tutmak 0,7400. Yani kazanç
satır sayısından değil, satırların *soğukluğundan* geliyor.

Ölçüm, o tarihteki gemi yapılandırmasında yapıldı (sabit 2000 tur, 2 tohum):

| fold | eğitimdeki soğuk pay | tut | çıkar | Δ |
|---|---|---|---|---|
| `aug_sep_2025` | %6,8 | **0,6468** | 0,6692 | **+0,0225** |
| `sep_dec_2025` | %8,6 | 0,8678 | **0,8655** | −0,0023 |
| `dec_mar_2026` | %11,3 | 0,7233 | **0,7097** | **−0,0136** |
| **gerçek tam uyum** | **%14,0** | | | |

Soğuk payında **monoton**, ~%8,7'de işaret değiştiriyor. Soğuk satırlar iki kolda
da birebir aynı (zaten yönlendiriliyorlar), yani bu temiz bir **sıcak satır**
etkisi.

**Transfer uyarısı — dürüstlük gereği.** Bu bir *fold farkı*; mekanizma
değişkeni gerçek kesimde ölçülebiliyor (%14,0) ama **üç fold'un da ötesine
ekstrapolasyon** yapıyor ve işaret ölçülen aralığın içinde dönüyor. Bu yüzden
**işareti** güvenle söylüyoruz (gerçek kesim, üç noktayla bulunmuş eşiğin çok
uzağında, doğru tarafta) ama **büyüklüğü bir taban olarak vermiyoruz**:

- muhafazakâr (`dec_mar_2026`'yı olduğu gibi al): **−0,007**
- monoton ekstrapolasyon (%14,0'te −0,035 sıcak): **−0,018**

`--min-hist`'ten farkı: bu ölçüm **`ROUNDS = 2000`'de** yapıldı. `COLD_PRIOR`'dan
farkı: eğitim çerçevesini **değiştiriyor**, yani sıcak satırlar bit düzeyinde
aynı değil ve saf bir son işlem adımı değil.

### Sonuç: denendi, İŞARET YANLIŞ ÇIKTI, geri alındı

Ledger #7 olarak yüklendi ve **1,04236 → 1,05094** yaptı: tahmin −0,007 ile
−0,018 arasıydı, gerçekleşen **+0,00858**. Sıcak satırlara çevrildiğinde
(soğuk satırlar bit düzeyinde aynıydı, doğrulandı) sıcak RMSLE **≈ +0,016**
hareket etti; fold tahmini −0,014 ile −0,035 arasıydı.

Yanlışlığı önceden ilan edilebilir cinstendi ve **ilan edilmişti**: bu bir fold
farkıydı, mekanizma değişkeni gerçek kesimde ölçülebiliyordu (%14,0) ama üç
fold'un da **ötesine** düşüyordu ve işaret ölçülen aralığın içinde zaten bir kez
dönüyordu. Kendi transfer kuralımız "işareti söyle, büyüklüğü taban verme"
diyordu; kural işaretin de garanti olmadığını gösterdi.

Sonrasında iki mekanizma test edildi ve **ikisi de reddedildi**: blok yeniden
ağırlıklandırma (gerçek, ama Nis-Tem payını %12,17'den %13,19'a *çıkarıyor*,
yani ters yönde) ve soğuk satırların ince geçmişli sıcak trafolar için NaN
dalını beslediği hipotezi (≤60 gözlemli sıcak pay: kazandığı fold'da %25,5,
kaybettiği gerçek kesimde %15,7 — monoton değil). **Ölçülen hiçbir değişken
işareti öngörmüyor**; üç fold ve dört aday açıklayıcıyla bulunan bir eşik,
uydurulmuş bir eşiktir.

Asıl hata bir **sıralama** hatasıydı: aynı oturumda üç şartı da geçen bir aday
(3f) hazırdı ve yalnızca beklenen değeri daha küçük olduğu için ikinci sıraya
konmuştu. Güvenilmez bir tahminin güvenilir bir tahmini geçmesine izin verildi.
Yeni kural: **şart geçen bir aday hazırsa, şart kalan adayın büyüklüğü ne
olursa olsun önce o gider.** `DROP_COLD_TRAIN = False`.
"""))

cells.append(md(r"""
### 3f. Bu yüklemenin değişikliği: daha iyi bir soğuk önsel

Üç şartı da geçen aday. #7'nin geri alınmasıyla taban yeniden #6 (1,04236) ve
tek değişiklik bu. İkisi de
yalnızca `g_nested_active`'i değiştirir, o sütun `features.DROP` içindedir,
yani model onu görmez: sıcak satırlar bit düzeyinde aynı kalır ve tur sayısı
kalibrasyonu bozulmaz. `PRIOR_ACTIVE_DAYS` ile tam olarak aynı sınıf değişiklik.

- **`guc` sıralı bir büyüklüktür**, 41 ilgisiz kova değil (50 … 35800).
  Kategorik katman her dereceyi **küresel** ortalamaya çekiyor, sıralamayı
  kaybediyor; testte hiç görülmemiş tek derece (30930) sıfır katkı verip
  trafoyu genel önsele düşürüyor. `log1p(guc)`'te doğrusal bir uyum ekseni korur.
- **`tanim_len`**, `tanim_p6`'dan *sonra* eklenir. p6 gruplarında ortanca 3
  trafo var ve sert biçimde büzülüyorlar; daha kaba bir gruplama onların
  bıraktığı artıkta hâlâ sinyal buluyor.

Beş kesimde, modelden bağımsız (ortalama soğuk RMSLE, mevsim terimi dahil):

| | soğuk RMSLE | Δ | kazandığı kesim | soğuk R² |
|---|---|---|---|---|
| gemidekі (#6) | 1,9136 | — | — | 0,166 |
| + sıralı `guc` | 1,9086 | −0,0050 | 4/5 | 0,171 |
| + `tanim_len` | 1,9075 | −0,0061 | 4/5 | 0,169 |
| **+ İKİSİ** | **1,9036** | **−0,0100** | **5/5** | **0,174** |

Liderlik tablosu tahmini **−0,0039**. `PRIOR_ACTIVE_DAYS` ile aynı kanıt biçimi:
modelden bağımsız, örneklem dışı, her kesimde kazanıyor.

**Aynı taramada reddedilenler** — ve kayda geçmeyi hak ediyor, çünkü ayakta
duran hipotez buydu: **devreye alma PARTİSİ üyeliği**. Büyük-parti bayrağı
+0,0103, parti-boyu kovası +0,0207 alıyor ve **beş kesimin sıfırında**
kazanıyorlar. Yani yalnızca transfer etmiyor değil, *aktif olarak zarar veriyor*:
2026-05-11'de birlikte devreye alınan 1.326 trafo bir *tarih* paylaşıyor, bir
*seviye* değil. (`ilce`, önek, `tanim_len`, `lok_depth`, devreye alma tarihi,
parti) altısında da soğuk R²'yi ~0,17'nin ötesine taşıyan hiçbir şey yok:
**kalan soğuk hata kullanılmamış bir sütunda değil.**

Bu "indirgenemez" demek değil ve ayrım işi bitiriyor: bir kâhine her soğuk
trafonun kendi gerçek ortalama seviyesini verdiğimizde soğuk RMSLE 1,9136 →
**0,3480** oluyor, yani soğuk **kare** hatanın **%96,7'si seviye hatası** ve
yalnızca 0,282'si trafo-ay içi günlük gürültü. Ödül gerçek; onu alacak bilgi
dosyada yok — `lokasyon` `İL>BÖLGE>İLÇE` olduğundan `ilce` zaten en ince
coğrafi kırılım. Seviye dışındaki tek kanal olan **devreye alma rampası** da
ölçüldü ve boş çıktı: aynı ilçenin yerleşik trafolarına karşı 1.747 yeni
trafoda gün 0'da −0,656 (bilinen kısmi okuma), gün 1'den sonra sıfır; ve
2026-05-11 partisi (soğuk satırların %68'i) tam olarak +0,000. **Soğuk başlangıç
arayışı burada kapanıyor.**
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
