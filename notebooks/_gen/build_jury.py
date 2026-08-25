# -*- coding: utf-8 -*-
"""Regenerate notebooks/submission/01-gdz-forecast.ipynb in Turkish."""
import json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _common import VERIFY, code, install_source, md

# Deftere gömülecek modüller; bağımlılıkları closure() ile otomatik eklenir.
NEEDS = ["features", "samples", "data", "weather", "calendar_tr", "viz",
         "check_leakage"]

cells = []

cells.append(md(r"""
# GDZ Elektrik — trafo bazlı günlük tüketim tahmini

**Grid Up Datathon — GDZ Elektrik & ADM Elektrik × Coderspace**

Her trafo (`tanim`) için günlük elektrik tüketimini (`tuketim`)
**2026-04-01 → 2026-07-31** aralığında — 122 gün — 2026-03-31'e kadar olan
geçmişe bakarak tahmin ediyoruz. Metrik: **RMSLE**.

---

### Çözümü şekillendiren dört karar

1. **`log1p` uzayında, L2 amaç fonksiyonuyla modelle.** RMSLE zaten `log1p`
   üzerinde alınmış L2'dir; dolayısıyla bu seçim yarışma metriğini yaklaşık
   olarak değil, doğrudan optimize eder.
2. **Hiçbir gecikmeli (lag) öznitelik yok.** Ufuk 122 gün boyunca kördür; içine
   hiç gerçekleşme girmez. Trafo düzeyindeki her sinyal, bir kesim tarihinde
   dondurulmuş bir toplulaştırmadır. Bir modelin puan alıp almayacağını belirleyen
   tek kural budur.
3. **`tanim` önekleri dağıtım merkezi hiyerarşisini taşıyor** — eğitimde hiç
   görülmemiş %29'luk test trafosu için elimizdeki en güçlü sinyal.
4. **Yaz rampasını modele ekstrapole ettirmek yerine dış hava durumu verisiyle
   veriyoruz.** Yarışma kurallarının gerektirdiği gibi kaynakça bölümünde
   beyan edildi.

Aşağıdaki her sayı `src/` altındaki betiklerle yeniden üretilebilir; komutlar
ilgili sonucun yanında verilmiştir.
"""))

cells.append(md("""
## 0. Kurulum

Bu defter Kaggle'da **yalnızca yarışma verisi ekli olarak** çalışır: ne ek bir
Dataset, ne Utility Script, ne de açık internet gerekir. Aşağıdaki hücre,
deftere gömülü olan `src/` modüllerini ve çevrimdışı hava durumu önbelleğini
`/kaggle/working` altına açar.

Depo içinden çalıştırıldığında gömülü kopya değil gerçek `src/` kullanılır —
yerelde denerken bayat kod test etmemek için. Hangisinin yüklendiği basılıyor.
"""))

_install, _mods, _nbytes = install_source(NEEDS)
cells.append(code(_install))

cells.append(code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as C
import data as D
import features as F
import weather as W
import viz
""" + VERIFY + r"""
viz.use()
pd.set_option("display.width", 110)

tr = D.load_train()
te = D.load_test()
wx = W.load()
print(f"eğitim {tr.shape[0]:,} satır · {tr.tanim.nunique():,} trafo · "
      f"{tr.tarih.min().date()} → {tr.tarih.max().date()}")
print(f"test   {te.shape[0]:,} satır · {te.tanim.nunique():,} trafo · "
      f"{te.tarih.min().date()} → {te.tarih.max().date()}")
print(f"veri  -> {C.RAW}")
"""))

cells.append(md(r"""
## 1. Modeli metrik belirliyor

> RMSLE = √( ortalama( (log(1+tahmin) − log(1+gerçek))² ) ) · düşük olan iyidir ·
> negatif tahminler 0 sayılır.

Düzenleyiciler bu metriği bilinçli seçti: *"100 kWh'lik bir trafodaki 2 kat hata
ile 1M kWh'lik bir trafodaki 2 kat hata aynı cezayı alsın"* diye.

Bunun doğrudan bir sonucu var: **RMSLE, `log1p(y)` üzerinde hesaplanmış RMSE'nin
ta kendisidir.** Dolayısıyla LightGBM'i `log1p(tuketim)` üzerinde L2 amacıyla
eğitmek yarışma metriğini bizzat optimize eder — metriğe özel bir son işlem ya da
vekil kayıp fonksiyonu gerekmez. Tahmin anında gereken tek adım `expm1` ve 0'da
kırpma.

Aşağıdaki grafik, bu seçimin neden yalnızca pratik değil zorunlu olduğunu
gösteriyor.
"""))

cells.append(code(r"""
f, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
y = tr[C.TARGET].to_numpy()
axes[0].hist(np.clip(y, 0, 20000), bins=60, color=viz.BLUE, edgecolor="none")
axes[0].set_title("Ham kWh", loc="left")
axes[0].set_xlabel("tuketim (gösterim için 20 binde kırpıldı)")
axes[1].hist(np.log1p(y), bins=60, color=viz.BLUE, edgecolor="none")
axes[1].set_title("log1p(kWh)", loc="left")
axes[1].set_xlabel("log1p(tuketim)")
for a in axes:
    a.set_yticks([]); a.tick_params(length=0); a.grid(axis="y", visible=False)
f.suptitle("Hedef beş büyüklük mertebesine yayılıyor — RMSLE sağdaki paneli puanlar",
           x=0.005, ha="left", fontsize=12, color=viz.INK)
f.tight_layout(rect=[0, 0, 1, 0.93])
plt.show()

q = tr[C.TARGET].describe(percentiles=[.5, .95, .99, .999])
print(f"min {q['min']:,.0f}   medyan {q['50%']:,.0f}   p99 {q['99%']:,.0f}   "
      f"maks {q['max']:,.0f}   sıfırlar {(tr[C.TARGET] == 0).mean():.2%}")
"""))

cells.append(md(r"""
Ham uzayda amaç fonksiyonuna bir avuç dev trafo hükmediyor; kalan %99'luk satır
neredeyse hiç katkı vermiyor. Aynı durum bir trafonun seviyesinin aydan aya ne
kadar istikrarlı olduğunda da görünüyor:

| aylık seviyeler arası korelasyon | ham | log1p |
|---|---|---|
| Şub → Mar | 0,745 | **0,980** |
| Mar → Tem | 0,297 | **0,859** |

Bir trafonun log seviyesi neredeyse sabit. Ham seviyesi değil. Bu yüzden
aşağı akıştaki her şey — trafo bazlı toplulaştırmalar, grup öncülleri, mevsimsel
sapmalar — log uzayında hesaplanıyor.
"""))

cells.append(md(r"""
## 2. Geri kalan her şeyi belirleyen kısıt

Ufuk **122 kör gün**. İçine hiç gerçekleşme girmiyor. Tahmin anında trafo
düzeyindeki her sinyalin 2026-03-31'de donmuş olması gerekiyor.

Bu, bütün gecikme ailesini eliyor — `lag1`, `lag7`, ufkun içinde biten hareketli
ortalamalar. İnsanın ilk uzandığı şeyler bunlardır, geriye dönük testte muhteşem
görünürler ve hiç puan getirmezler; çünkü test anında gecikmesi alınacak bir
değer yoktur.

Aynı hatanın daha sinsi versiyonu daha kötüdür ve biz bu hatayı yaptık.
Öznitelikleri tek bir kesim tarihinde bir kez üretip sonra o kesimden **önceki**
satırlarla eğitmek, bir trafonun kendi geleceğinin kendi ortalamasını ve ay
profilini beslemesine izin verir. Sonuç:

| | RMSLE |
|---|---|
| sızıntılı model, eğitimde mükemmel görünüyordu | **2,19** |
| naif mevsimsel temel model | **1,04** |

Yani *hiçbir şey yapmamaktan daha kötü* puan alan bir model — üstelik eğitimdeki
her tanı göstergesi çalıştığını söylerken.

Çözüm bir yama değil, yapısal. `src/samples.py` her kayan başlangıç için bir
öznitelik bloğu üretiyor — öznitelikler *t* kesiminde donmuş, hedefler
*(t, t+122]* aralığından çekiliyor — ve bunları üst üste yığıyor. Böylece her
eğitim satırı, gerçek ufkun sunacağı tasarım matrisiyle tam olarak aynı biçimi
görüyor.
"""))

cells.append(code(r"""
from samples import rolling_cutoffs

cut = pd.Timestamp(C.TRAIN_END)
cuts = rolling_cutoffs(tr.tarih.min() + pd.Timedelta(days=120),
                       cut - pd.Timedelta(days=1), 30)
print(f"{len(cuts)} kayan başlangıç, {cuts[0].date()} → {cuts[-1].date()}")
print("her biri, öznitelikleri kendi kesim tarihinde donmuş satırlar üretir\n")

# features.build() kesim tarihinden ileri giden bir geçmişi kabul etmeyi reddeder
try:
    F.build(tr, te, pd.Timestamp("2025-06-30"))
except ValueError as e:
    print("çalışma anı koruması:", e)
"""))

cells.append(md(r"""
## 3. Soğuk başlangıç: test trafolarının %29'u hiç görülmemiş

| | trafo | test satırı |
|---|---|---|
| hem eğitimde **hem** testte (sıcak) | 5.012 | 556.319 (%77,8) |
| **yalnızca testte (soğuk)** | **2.024 (%28,8)** | **158.369 (%22,2)** |

Bunlar yeni devreye alınan trafolar — filo veri boyunca istikrarlı biçimde
büyüyor ve 1.278 soğuk trafo tam olarak 2026-05-11'de tek partide devreye
giriyor. Hiç geçmişleri yok, dolayısıyla onlar için bütün `m_*` öznitelikleri
boş ve sıcak satırların kabaca iki katı hata taşıyorlar.

Kaldıraç `tanim`'ın kendisi. Bu tanımlayıcı bir dağıtım merkezi/fider
hiyerarşisi kodluyor ve önekleri bir trafonun seviyesini, akla ilk gelen meta
verilerden çok daha iyi öngörüyor:

| öznitelikler | trafo bazlı log seviye üzerinde R² |
|---|---|
| tek başına `guc` (trafo gücü) | 0,228 |
| tek başına `lokasyon` | 0,120 |
| `guc` + `lokasyon` | 0,321 |
| **`tanim[:6]` + `guc`** | **0,594** |

Üstelik *elimizde var*: soğuk trafoların %93,3'ü bir eğitim trafosuyla 6
karakterlik önek paylaşıyor. Böylece soğuk bir trafo, önek grubundan düzleştirilmiş
bir seviye devralıyor; eşleşme bulunana kadar hiyerarşide aşağı iniyor
(`tanim[:6]+guc` → `tanim[:6]` → `tanim[:5]` → `ilce+guc` → `guc` → genel).
"""))

cells.append(code(r"""
cold = set(te.tanim) - set(tr.tanim)
# Her önek kümesini BİR KEZ kur. set(tr.tanim.str[:3]) ifadesini üreteç içine
# koymak, her soğuk trafo için 1,2M dizgiyi yeniden dilimler ve asla bitmez.
warm_p6 = set(tr.tanim.str[:6])
warm_p3 = set(tr.tanim.str[:3])

print(f"soğuk trafo sayısı: {len(cold):,}")
for k, warm in ((6, warm_p6), (3, warm_p3)):
    hit = sum(1 for m in cold if m[:k] in warm)
    print(f"  bir eğitim trafosuyla tanim[:{k}] öneki paylaşan: {hit / len(cold):.1%}")
"""))

cells.append(md(r"""
## 4. Dış veri: yaz rampasının sebebini modele vermek

**Sorun.** Temmuz tüketimi Mayıs'ın 2,7 katı. Ufuk, yılın en dik mevsimsel
eğiminin tam üzerinden geçiyor ve modelin bu aralıkta hiçbir gözlemi yok —
rampayı `doy_sin/doy_cos` ile trafo bazlı ay profilinden ekstrapole etmek zorunda.

**Gözlem.** Bu rampanın fiziksel sebebi sıcaklık ve sıcaklık *ufkun her günü için
ölçülebilir durumda*. O halde ekstrapolasyonu bırakıp sürücüyü doğrudan verelim.
"""))

cells.append(code(r"""
a = tr[tr.tarih.between("2025-04-01", "2025-07-31")]
cons = a.groupby(a.tarih.dt.month)[C.TARGET].apply(lambda s: np.log1p(s).mean())
w2 = wx.assign(y=wx.tarih.dt.year, m=wx.tarih.dt.month)
w2 = w2[w2.m.between(4, 7)]
cdd = w2.groupby(["y", "m"])["w_cdd22"].mean().unstack(0)

f, axes = viz.stacked(2, w=7.2, h=6.0)
mo, names = [4, 5, 6, 7], ["Nis", "May", "Haz", "Tem"]
axes[0].plot(mo, cons.loc[mo], color=viz.BLUE, marker="o")
viz.title(axes[0], "Tüketim ufuk boyunca tırmanıyor…",
          "günlük ortalama log1p(kWh), Nis–Tem 2025 gerçekleşmeleri")
axes[0].set_ylabel("ortalama log1p(kWh)")

axes[1].plot(mo, cdd.loc[mo, 2025], color=viz.BLUE, marker="o", label="2025")
axes[1].plot(mo, cdd.loc[mo, 2026], color=viz.ORANGE, marker="o", label="2026")
viz.label_end(axes[1], 7, cdd.loc[7, 2025], "2025", viz.BLUE)
viz.label_end(axes[1], 7, cdd.loc[7, 2026], "2026", viz.ORANGE)
viz.title(axes[1], "…ve soğutma derece-günlerini takip ediyor; 2026'da daha düşük seyretti",
          "47 ilçenin ortalama CDD22 değeri (22 °C üzeri °C-gün)")
axes[1].set_ylabel("ortalama CDD22")
axes[1].legend(loc="upper left")
axes[1].set_xticks(mo); axes[1].set_xticklabels(names)
for ax in axes:
    viz.clean_y(ax)
plt.show()
"""))

cells.append(md(r"""
### Ne inşa edildi

**`w_*` — 32 hava durumu sütunu.** 47 ilçenin her biri için günlük sıcaklık,
hissedilen sıcaklık, nem, yağış, güneş ışınımı, rüzgâr ve gün ışığı süresi; iki
farklı bazda soğutma ve ısıtma derece-günleri; 3/7/14/30 günlük hareketli
ortalamalar (binalar ısıyı saatler değil günler boyunca biriktirir); ardışık
sıcak/soğuk gün serileri; ve 2015–2024 iklim normaline göre anomaliler.

**`c_*` — 11 takvim sütunu.** Bir tatil bayrağı değil — blok yapısı. Kurban
Bayramı 2026 27–30 Mayıs'a düşüyor, ancak 25 Mayıs Pazartesi (tam) ve 26 Mayıs
Salı (arefe, yarım) kamuda idari izin olarak ilan edildi. Kenardaki hafta
sonlarıyla birlikte bu, **ufkun içinde 23–31 Mayıs 2026 arası dokuz ardışık
çalışılmayan gün** demek. Manisa'daki sanayi ilçeleri böyle bir blokta kapanır ve
dört tarihe konmuş bir boolean bunu anlatamaz.

**Hava tepkisi terimleri.** Log tüketimin derece-günlere trafo bazlı duyarlılığı;
yalnızca geçmiş veriyle EKK ile kestiriliyor. Gerçek kesim tarihinde geçmiş 15 ay
uzunluğunda ve 2025 yazının tamamını içeriyor — yani sıcak bir trafo, her
soğutma derece-günü başına kaç kWh eklediğini zaten açık etmiş oluyor.
"""))

cells.append(code(r"""
import calendar_tr as CAL

GUN = {"Monday": "Pzt", "Tuesday": "Sal", "Wednesday": "Çar", "Thursday": "Per",
       "Friday": "Cum", "Saturday": "Cmt", "Sunday": "Paz"}

t = CAL.load()
win = t[t.tarih.between("2026-05-21", "2026-06-02")].copy()
win["gun"] = win.tarih.dt.day_name().map(GUN)
print("Kurban Bayramı 2026 — modelin görmesi gereken blok:\n")
print(win[["tarih", "gun", "c_is_holiday", "c_is_arife", "c_is_admin_leave",
           "c_run_len_ext"]].to_string(index=False))
"""))

cells.append(md(r"""
### Dürüstlük şerhi

2026-03-31'de üretilen gerçek bir operasyonel tahmin, elinde *tahmin edilmiş*
hava durumu bulundururdu. Bu model *gözlenmiş* hava durumunu kullanıyor, çünkü
ufuk artık geçmişte kaldı. Yarışma kuralları açısından meşru — açık veri, beyan
edildi — ama sahadaki bir GDZ sisteminin elinde olacak şey bu değil; bu farkın
okuyucunun bulmasına bırakılmak yerine açıkça söylenmesi gerekir. Takvim
öznitelikleri böyle bir şerh taşımıyor: tatil tarihleri yıllar öncesinden
bellidir.
"""))

cells.append(md(r"""
## 5. Sızıntı disiplini ve nasıl test edildiği

Dış veri, §2'deki hatanın yüzey alanını genişletiyor; bu yüzden öznitelikler
farklı garantilere sahip iki sınıfa ayrıldı.

**Dışsal — `w_*`, `c_*`.** Yalnızca (ilçe, tarih) fonksiyonu. `tuketim`'e hiç
dokunmuyorlar, dolayısıyla tıpkı `month` veya `is_weekend` gibi, herhangi bir
kesim tarihinde ufuk satırlarına eklenebilirler.

Açıkça belirtmeye değer bir ayrım: "gecikme yok" kuralı *hedefin* gecikmelerini
yasaklar. `w_tmean_7d` başka bir nesnedir — hava arşivi ufkun her gününü
kapsadığı için 2026-07-15 tarihindeki 7 günlük geriye dönük ortalama sıcaklık
puanlama anında gerçekten mevcuttur. **Hava gecikmeleri serbesttir; hedef
gecikmeleri değildir.**

**Hedeften türetilen — `m_*`, `g_*`, `s_*` ve hava tepkisi betaları.** Bunlar
`tuketim` okur, dolayısıyla yalnızca kesim tarihinde veya öncesindeki geçmişten
hesaplanır ve eğitim satırlarına sadece kayan başlangıç üreticisi üzerinden
ulaşır.

Bu, tartışılarak değil mekanik olarak doğrulanıyor. Yükü taşıyan test:
**kesim sonrası bütün `tuketim` değerlerini düzgün dağılımlı rastgele gürültüyle
değiştir, tasarım matrisini yeniden kur ve bit düzeyinde birebir aynı çıkmasını
şart koş.**

Aşağıda **tam takım** canlı çalışıyor — alt örneklem değil: 137 sayısal
öznitelik ve kayan başlangıç üreticisi, 1,7M eğitim satırının tamamı üzerinde.
Yaklaşık yarım dakika sürüyor. Aynı betik gönderim defterinde de, eğitime
başlamadan önceki sert bir kapı olarak koşuyor.
"""))

cells.append(code(r"""
import subprocess
r = subprocess.run([sys.executable, str(SRC / "check_leakage.py")],
                   capture_output=True, text=True)
log = "\n".join(part for part in (r.stdout, r.stderr) if part)
print(log[-2600:])
assert r.returncode == 0, f"sızıntı kontrolleri başarısız (kod={r.returncode})"
"""))

cells.append(md(r"""
## 6. Doğrulama ve bize söyleyemedikleri

Gerçek görev bir fold'dan aynı anda üç şey istiyor: 122 günlük kör ufuk, Nis–Tem
mevsimi ve ≥1 yıllık öncül geçmiş. **Bu veride üçünü birden sağlayan hiçbir fold
yok** ve bu bir ihmal değil, verinin bir özelliği — Nis–Tem 2025 üzerinde
doğrulama yapmak 2025-03-31 kesimi gerektirir, o da geriye 90 günden az geçmiş
bırakır.

Üç fold kullanılıyor ve aralarındaki uyuşmazlık gerçek hata payı olarak kabul
ediliyor:

| fold | kesim | pencere | neyi test ediyor |
|---|---|---|---|
| `dec_mar_2026` | 2025-11-30 | Ara–Mar | birincil — en çok geçmiş, en yakın trafo popülasyonu; yanlış mevsim |
| `sep_dec_2025` | 2025-08-31 | Eyl–Ara | istikrar kontrolü |
| `aug_sep_2025` | 2025-07-31 | Ağu–Eyl | soğutma tepkisi — bunu yapabilen tek fold |

Son satırın gerekçelendirilmesi gerekiyor. Bir soğutma betasının kestirilebilmesi
için geçmişin **içinde** bir yaz, sınanabilmesi için de sıcak bir **doğrulama
penceresi** lazım. Bu veri kümesinde ikisini birden veren tek bir kesim var.
"""))

cells.append(code(r"""
BETA = pd.DataFrame({
    "kesim":    ["2025-05-31", "2025-07-31", "2025-11-30", "2026-03-31"],
    "kapsam":   [0.328, 0.807, 0.686, 0.526],
    "medyan":   [-0.0143, 0.0448, 0.0496, 0.0399],
})   # yeniden üretim: bkz. docs/EXTERNAL-DATA.md §8

f, axes = viz.stacked(2, w=7.2, h=5.8)
cols = [viz.RED if m < 0 else viz.BLUE for m in BETA["medyan"]]
b = axes[0].bar(BETA.kesim, BETA["medyan"], 0.5, color=cols)
axes[0].axhline(0, color=viz.INK_2, linewidth=1)
viz.bar_values(axes[0], b, fmt="{:+.3f}")
viz.title(axes[0], "Soğutma betası için geçmiş penceresinin içinde bir yaz gerekiyor",
          "kestirilen m_cdd_beta medyanı · kırmızı = yanlış işaret, gürültüye uydurulmuş")
axes[0].set_ylabel("CDD başına log-kWh")

b2 = axes[1].bar(BETA.kesim, BETA.kapsam, 0.5, color=viz.SEQ[2])
viz.bar_values(axes[1], b2, fmt="{:.0%}")
viz.title(axes[1], "…kapsam ise hiçbir zaman bütün trafolara ulaşmıyor",
          "o kesimde betası kestirilebilen trafoların payı")
axes[1].set_ylabel("kapsanan trafo"); axes[1].set_ylim(0, 1.0)
viz.clean_y(axes[1], pct=True); viz.clean_y(axes[0])
axes[1].annotate("gerçek kesim", (3, 0.526), textcoords="offset points",
                 xytext=(0, 26), ha="center", fontsize=9, color=viz.INK_2)
plt.show()
"""))

cells.append(md(r"""
2025-05-31 kesiminde geçmişteki ortalama CDD 0,14 — uydurulacak neredeyse hiç
soğutma sinyali yok ve "betalar" medyan **−0,014** çıkıyor: yanlış işaretli
gürültü. Orada kurulacak bir fold, hava özniteliklerinin hiçbir işe yaramadığını
raporlar ve aslında kendi kör noktasını ölçüyor olurdu.

**Hiçbir fold, gerçek kesimin bileşimini yeniden üretemiyor**: 2025 yazını içeren
15 aylık geçmiş ile Nis–Tem hedef penceresi bir arada. Bu boşluk yapısal ve
üzerini örtmek yerine burada açıkça belirtiliyor.
"""))

cells.append(md(r"""
## 7. Sonuçlar

Aynı fold'lar ve aynı parametrelerle A/B — `--features base` bütün dış sütunları
düşürür, `--features all` onları korur.

```bash
python src/train.py --fold <ad> --features {base,all} --rounds 5000 \
  --params '{"learning_rate":0.02,"num_leaves":63,"min_data_in_leaf":300,"feature_fraction":0.7}'
```
"""))

cells.append(code(r"""
AB = pd.DataFrame({
    "fold":  ["aug_sep_2025", "dec_mar_2026", "sep_dec_2025"],
    "base":  [0.8654, 0.9925, 1.3629],
    "dis":   [0.7587, 0.9848, 1.3309],
    "naif":  [0.9640, 1.1960, 1.2779],
})

f, ax = viz.fig(7.2, 4.2)
x = np.arange(len(AB)); w = 0.34
b1 = ax.bar(x - w/2, AB.base, w, color=viz.GRAY, label="yalnızca iç öznitelikler")
b2 = ax.bar(x + w/2, AB.dis,  w, color=viz.BLUE, label="+ dış veri")
for xi, nv in zip(x, AB.naif):
    ax.hlines(nv, xi - 0.46, xi + 0.46, color=viz.INK, linewidth=2, zorder=5)
ax.annotate("naif temel model", (x[0] - 0.46, AB.naif[0]), textcoords="offset points",
            xytext=(0, 7), fontsize=9, color=viz.INK_2)
viz.bar_values(ax, list(b1) + list(b2))
viz.title(ax, "Dış veri her fold'da yardımcı oluyor — en çok da önemli olan yerde",
          "RMSLE, düşük olan iyidir · özdeş parametreler (num_leaves=63, lr=0,02)")
ax.set_xticks(x)
ax.set_xticklabels(["aug_sep_2025\n(yaz)", "dec_mar_2026\n(kış)",
                    "sep_dec_2025\n(sonbahar)"])
ax.set_ylabel("RMSLE"); ax.set_ylim(0, 1.85); ax.legend(loc="upper left")
viz.clean_y(ax)
plt.show()
"""))

cells.append(md(r"""
İki bulgu; biri uyarı niteliğinde.

**Kazanç yazda yoğunlaşıyor** — sıcak fold'da 0,107 RMSLE'ye karşılık kış
fold'unda 0,008. Beklenen şekil bu: soğutma derece-günleri Aralık–Mart arasında
sıfıra yakın, dolayısıyla hava özniteliklerinin orada söyleyecek fazla bir şeyi
yok. Ufuk ise Nis–Tem.

**Kapasite, öznitelik sayısıyla etkileşiyor.** Önceki `num_leaves=255` ayarında 65
dış sütun kış fold'unu *kötüleştiriyordu* — 1,0094 → 1,0385 — çünkü model onları
ezberleyecek kadar kapasiteliydi. 63'te bu gerileme tamamen kayboluyor. Öznitelik
değişiklikleri yanlış kapasitede değerlendirilemez.

**Modelin hâlâ kaybettiği yer.** `sep_dec_2025` üzerinde naif temel modele
yeniliyor (1,331'e karşı 1,278). Dış veri bu farkı yaratmıyor, tersine daraltıyor
— base kolu daha da kötü, 1,363 — ama bu gerçek bir zayıflık ve muhtemel sebebi,
geçmişte hedef aylara ait hiçbir gözlemin bulunmaması; aynı durum gerçek ufuktaki
Nisan ayı için de geçerli.
"""))

cells.append(md(r"""
## 8. Kısıtlar

Açıkça yazıyoruz, çünkü her biri özel sıralama skoru için gerçek bir risk.

1. **Yaz rampası hâlâ eksik tahmin ediliyor** — havaya göre düzeltilmiş
   beklentiye kıyasla ~0,115 log birim. Bu kontrolün naif hali — 2026 tahminini
   ham 2025 gerçekleşmeleriyle karşılaştırmak — 0,195 raporluyor ve *yanlı*:
   2026 yazı Temmuz'da 2025'ten 2,5 °C daha serin geçti, yani bu farkın 0,080'i
   doğru davranış. `src/season_check.py` artık bunu düzeltiyor. Eski kontrol,
   2025'in rampasını kopyalayan bir modeli geçirir, doğru cevabı ise sınıfta
   bırakırdı.
2. **Soğutma tepkisi, önemli olan yapılandırmada doğrulanabilir değil** (§6).
3. **Soğuk başlangıç en büyük hata havuzu olmayı sürdürüyor** — test satırlarının
   %22'si, sıcak satırların kabaca iki katı hatayla.
4. **Tahmin edilmiş değil gözlenmiş hava durumu** (§4).
5. **Tam eğitimde erken durdurma yok.** Doğrulama kümesi olmadığı için tur sayısı
   elle sabitleniyor ve fold'ların en iyi iterasyonları 155 ile 2.974 arasında
   değişti. Bu, nihai gönderimdeki en büyük kontrolsüz değişken.
"""))

cells.append(md(r"""
## 9. Kaynakça — kullanılan dış veri kaynakları

Bu çözümde dış veri kullanılmıştır ve yarışma kurallarının gerektirdiği üzere
burada beyan edilmektedir.

**Open-Meteo Historical Weather API** — <https://open-meteo.com/>
Veri kümesindeki 47 İzmir ve Manisa ilçesi için günlük hava durumu
(2024-11-01 → 2026-07-31, ayrıca 2015–2024 iklim normali temeli). Altyapı verisi:
**ERA5 / ERA5-Land yeniden analizi**, üretici **Copernicus İklim Değişikliği
Servisi (C3S), ECMWF**. Lisans **CC BY 4.0**. Ücretsiz, API anahtarı gerektirmez.
`src/weather.py` ile çekildi.

**Türkiye resmî tatil takvimi** — 2025–2026 için resmî tatiller, arefe yarım
günleri ve kamuda ilan edilen idari izin köprüleri; Resmî Gazete /
Cumhurbaşkanlığı Kabine duyurularından, Hürriyet, NTV, İş Bankası ve CottGroup
tatil takvimlerinde raporlandığı biçimde derlendi. `src/calendar_tr.py` içinde
kodlandı.

`src/geo.py` içindeki ilçe koordinatları, makineyle geokodlanmış değil elle
derlenmiş ilçe merkezleridir (WGS84).

Başka hiçbir dış kaynak kullanılmadı. Kazımayı yasaklayan hiçbir siteden veri
çekilmedi ve ücretli ya da lisans kısıtlı hiçbir veri kümesi kullanılmadı.

Sızıntı gerekçesi ve yeniden üretim komutları dâhil tüm ayrıntı:
`docs/EXTERNAL-DATA.md`.
"""))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3"}},
      "nbformat": 4, "nbformat_minor": 5}

out = pathlib.Path(__file__).resolve().parents[2] / "notebooks/submission/01-gdz-forecast.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"wrote {out}")
print(f"  {len(cells)} cells "
      f"({sum(c['cell_type'] == 'code' for c in cells)} code), "
      f"bundle {_nbytes:,} B, modules: {', '.join(_mods)}")
