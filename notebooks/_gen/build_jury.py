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

### Çözümü şekillendiren beş karar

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
5. **Ege'de yaz rampasını klima değil sulama sürüyor.** İlçe bazında ölçtük:
   rampanın büyüklüğü kuraklık tepkisiyle −0,45, soğutma tepkisiyle yalnızca
   +0,15 korelasyonlu. En dik rampalı ilçeler Küçük Menderes ve Gediz sulama
   ovaları; en düz olanlar sahil-kentsel İzmir — klima hikâyesi tam tersini
   söylerdi. Sürücü olarak kök bölgesi toprak nemi eklendi (§4b).

Bir de **ölçtüğümüz ama göndermediğimiz** bir karar var: log uzayında
`0,7·model + 0,3·naif` karışımı. Üç fold'un ikisi onu onaylıyordu; liderlik
tablosu reddetti. Neden yanıldığımızı ve bunun doğrulama tasarımı hakkında ne
öğrettiğini §7b'de anlatıyoruz, çünkü bu çözümdeki en öğretici tek ölçüm.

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

_install, _mods, _nbytes = install_source(NEEDS, weather=False)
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

İlk kaldıraç olarak `tanim`'ın kendisini aldık. Bu tanımlayıcı bir dağıtım
merkezi/fider hiyerarşisi kodluyor ve önekleri bir trafonun seviyesini, akla
ilk gelen meta verilerden çok daha iyi öngörüyor gibi görünüyordu:

| öznitelikler | trafo bazlı log seviye üzerinde R² |
|---|---|
| tek başına `guc` (trafo gücü) | 0,228 |
| tek başına `lokasyon` | 0,120 |
| `guc` + `lokasyon` | 0,321 |
| **`tanim[:6]` + `guc`** | **0,594** |

### Bu tabloyu sonradan ölçtük ve yanlış soruyu yanıtladığı ortaya çıktı

Yukarıdaki R² **örneklem içi** ve **≥30 gözlemi olan SICAK trafolar** üzerinde.
Yani "seviyesini zaten bildiğim trafoları önek ne kadar iyi ayırıyor" sorusunu
yanıtlıyor. Soğuk başlangıcın sorduğu soru bu değil: *hiç görmediğim* bir
trafoyu ne kadar iyi kestiriyor?

Doğru ölçüm — grup ortalamalarını yalnızca geçmişten kur, sonraki 122 günün
**gerçekten soğuk** trafolarında puanla, beş ayrı kesimde:

| tahminci (geçmişten kurulmuş, örneklem dışı puanlanmış) | R² |
|---|---|
| **tek başına `guc`, düzleştirilmiş** | **0,138** |
| `ilce` + `guc` | 0,090 |
| `tanim_p6` + `guc` — `lvl_est`'in fiilen kullandığı | 0,031 |
| tek başına `tanim_p6` | 0,028 |
| `tanim_p7` | −0,001 |
| `tanim_p6`, düzleştirmesiz | −0,154 |

Önek hiyerarşisi örneklem dışında en **zayıf** sinyal, en güçlüsü değil;
düzleştirmesiz hâliyle genel ortalamayı tahmin etmekten bile kötü. İki sebep:
bir `tanim_p6` grubunda ortanca **3** trafo var, ve p6'ya koşullanmak `guc`
sinyalini rafine etmek yerine **yok ediyor** — çünkü k=10 düzleştirme minik
grubu kendi `guc` hücresine değil, **küresel** ortalamaya geri çekiyor.

Daha derin önek de kurtarmıyor: p7'nin 2.083 grubunda ortanca büyüklük 1, yani
örneklem içi R²=0,591 saf ezber, örneklem dışı soğuk R²'si −0,001 ve soğuk
kapsaması %70'e düşüyor.

### Düzeltme: ebeveyne çapalı (iç içe) ampirik-Bayes daraltma

Her düzeyi küresel ortalamaya değil **bir üst düzeyin tahminine** çekiyoruz, ki
seyrek bir p6 grubu genel ortalamaya değil kendi (`ilce`, `guc`) hücresine
düşsün:

`guc` (k=10) → `ilce×guc` (k=40) → `tanim_p6` (k=40)

| | örneklem dışı soğuk R² | birincil fold'da soğuk satır RMSLE |
|---|---|---|
| eski düz zincir | 0,040 | 1,9332 |
| **iç içe daraltma** | **0,151** | **1,8487** |

Beş kesimin beşinde de kazanıyor ve k değerleri geniş bir platoda oturuyor,
yani sabitler aşırı ayarlanmış değil. Bu, jüriye anlatmaya değer bir ders:
projenin en çok alıntılanan EDA bulgusu, kendi kullanım amacında ölçülünce
ayakta kalmadı.

Ayrıca p6/p5 düzeyinde *düzleştirilmemiş* kardeş istatistikleri de ekli:
kardeş seviyelerinin medyanı, yayılımı ve trafonun kendi gücünün kardeş
ortalamasından sapması.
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
### Ve sonra daha rahatsız edici bir şey ölçtük

Önseli düzelttikten sonra fold'da soğuk satır hatası neredeyse hiç kıpırdamadı.
Sebebini aradığımızda çıkan sonuç şu: **bu satırlarda güçlendirilmiş model,
kendisine verilen bir girdi sütunundan daha kötü.**

| fold | soğuk satır payı | model | girdi sütunu `lvl_est` |
|---|---|---|---|
| `aug_sep_2025` | %3,8 | 1,8992 | **1,7168** |
| `dec_mar_2026` | %13,9 | 1,9325 | **1,8487** |
| `sep_dec_2025` | %21,2 | 2,2128 | **1,9275** |

Üçünde de, istisnasız. Sebep yapısal: eğitim çerçevesinin yalnızca **%11'i**
soğuk satır ama testin **%22,2'si** öyle. Bölünmeler sıcak satırlara göre
seçiliyor ve soğuk bir satırın bütün `m_*` öznitelikleri NaN olduğu için ağaçta
NaN'ın varsayılan yönüne düşüyor. Model bu satırlarda **yayılım ekliyor ama
bilgi eklemiyor**: tahmin sd'si 1,08'e karşı önselin 0,91'i, ama gerçekle
korelasyon 0,352'ye karşı önselin **0,411**'i.

Bu yüzden `is_cold == 1` satırlarını modelden değil önselden alıyoruz
(`lvl_est + seas_dev`). Bu bir **son işlem** adımı: eğitimi, öznitelik kümesini
ve tur sayısını hiç değiştirmiyor, dolayısıyla liderlik tablosunda kalibre
edilmiş tarif olduğu gibi kalıyor.

| fold | yönlendirmesiz | **yönlendirmeli** |
|---|---|---|
| `aug_sep_2025` (yaz) | 0,7264 | **0,7088** |
| `dec_mar_2026` (birincil) | 1,0025 | **0,9856** |
| `sep_dec_2025` (sonbahar) | 1,3202 | **1,2219** |
| toplam | 3,0491 | **2,9163** |

Üç fold'un üçünde de kazanıyor ve kazanç soğuk satır payıyla birlikte büyüyor —
mekanizmanın öngördüğü şeklin tam olarak bu olması, sonucun bir ayar
artefaktı değil gerçek olduğuna dair en iyi kanıtımız.

**Mevsim terimini neden bıraktık.** Fold'lar soğuk sayaç için düz bir seviye
(λ=0) tercih eder. Bu bir yanılsama: test edilen sekiz kesimin dördünde
`seas_dev` soğuk satırlarda tam olarak sıfırdır (geçmiş hedef aylara ulaşmıyor),
kalan dördünde hedef pencere kıştır. Gerçek kesimde geçmiş 15 aylık olduğu için
indeks Nis-Tem'i kapsıyor ve soğuk sayaçlar için **+0,625 log birimlik (×1,87)**
bir Tem−May rampası öneriyor; aynı aylarda 2025 gerçekleşmeleri **+0,647
(×1,91)** veriyor. Yani kalibre. λ=0 yapmak 60.495 soğuk Temmuz satırını ~0,36
log birim düşük tahmin ederdi. Bu, α=0,7 karışımını iki fold'da iyi gösterip
liderlik tablosunda 0,023 puana mal eden **aynı kapsama tuzağı** (§7b).

**Denenip reddedilenler:** soğuk satırları ağırlıklandırma (×3, ×8 → 1,9833 ve
2,0092 — daha kötü); yalnız soğuk satırlarla eğitilen ayrı model (1,9274 —
önselden iyi değil); önseli boosting'in başlangıç skoru yapmak (fold toplamını
kazanıyor ama **yaz fold'unu kaybediyor**, 0,8121'e karşı 0,7264); devreye alma
partisi öznitelikleri (geçmişte güçlü, uygulanacağı soğuk sayaçlarda korelasyon
≈ 0); p7/p8 önekleri.
"""))

cells.append(md(r"""
## 4. Dış veri: yaz rampasının sebebini modele vermek

**Sorun.** Temmuz tüketimi Mayıs'ın 2,7 katı. Ufuk, yılın en dik mevsimsel
eğiminin tam üzerinden geçiyor ve modelin bu aralıkta hiçbir gözlemi yok —
rampayı `doy_sin/doy_cos` ile trafo bazlı ay profilinden ekstrapole etmek zorunda.

**Gözlem.** Rampanın fiziksel bir sebebi var ve o sebep *ufkun her günü için
ölçülebilir durumda*. O halde ekstrapolasyonu bırakıp sürücüyü doğrudan
verelim. İlk aldığımız sürücü sıcaklıktı; aşağıdaki grafik neden makul
göründüğünü gösteriyor. §4b, ölçtüğümüzde bunun hikâyenin yalnızca küçük
kısmı olduğunu anlatıyor.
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
## 4b. Ölçtük: rampa klimadan değil, sulamadan geliyor

Yukarıdaki grafik ikna edici görünüyor — tüketim tırmanıyor, CDD22 tırmanıyor.
Ama iki eğrinin birlikte yükselmesi, birinin diğerini *sürüklediğini* göstermez;
ikisi de yaz olduğu için yükseliyor olabilir. Ayrıştırmak için ilçeleri
birbirine karşı kullandık.

Her ilçe için Mayıs–Eylül 2025 üzerinde günlük ortalama `log1p(tüketim)`,
soğutma derece-günü **ve son 14 günün yağışı** üzerine regres edildi. Sonra bu
iki tepki katsayısı ilçenin kendi Tem/Nis rampasıyla karşılaştırıldı. Rampayı
klima sürüyorsa, soğutma katsayısı yüksek ilçeler dik rampalı olmalı.
"""))

cells.append(code(r"""
d = tr.assign(l=np.log1p(tr[C.TARGET].clip(lower=0)))
dd = (d.groupby(["ilce", "tarih"], observed=True)["l"].mean().reset_index()
        .merge(wx[["ilce", "tarih", "w_cdd22", "w_precip"]], on=["ilce", "tarih"])
        .sort_values(["ilce", "tarih"]))
dd["rain14"] = dd.groupby("ilce", observed=True)["w_precip"].transform(
    lambda s: s.rolling(14, min_periods=7).sum())
warm = dd[dd.tarih.dt.month.isin([5, 6, 7, 8, 9])].dropna()

rows = []
for ilce, g in warm.groupby("ilce", observed=True):
    M = np.column_stack([np.ones(len(g)), g.w_cdd22, np.log1p(g.rain14)])
    beta = np.linalg.lstsq(M, g.l.to_numpy(), rcond=None)[0]
    rows.append({"ilce": ilce, "b_cdd": beta[1], "b_rain": beta[2]})
R = pd.DataFrame(rows)
mp = tr.assign(ym=tr.tarih.dt.to_period("M")).pivot_table(
    index="ilce", columns="ym", values=C.TARGET, aggfunc="mean", observed=True)
R["ramp"] = (mp[pd.Period("2025-07")] / mp[pd.Period("2025-04")]).reindex(R.ilce).to_numpy()
R = R.dropna()

f, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
for ax, col, name, colr in ((axes[0], "b_cdd", "soğutma derece-günü tepkisi", viz.ORANGE),
                            (axes[1], "b_rain", "14 günlük yağış tepkisi", viz.BLUE)):
    ax.scatter(R[col], R.ramp, s=26, color=colr, alpha=0.85, edgecolor="none")
    ax.set_xlabel(name)
    ax.set_title(f"korelasyon = {R.ramp.corr(R[col]):+.2f}", fontsize=10,
                 color=viz.INK_2, loc="left", pad=6)
    ax.axvline(0, color=viz.GRID, linewidth=1, zorder=0)
    viz.clean_y(ax)
axes[0].set_ylabel("Tem/Nis tüketim oranı")
for _, row in R.nlargest(4, "ramp").iterrows():
    axes[1].annotate(row.ilce, (row.b_rain, row.ramp), fontsize=8,
                     color=viz.INK_MUTED, xytext=(4, 2), textcoords="offset points")
f.suptitle("Rampayı kuraklık açıklıyor, sıcaklık değil", x=0.02, ha="left",
           fontsize=12, weight="bold", color=viz.INK)
plt.tight_layout()
plt.show()
"""))

cells.append(md(r"""
Yağış tepkisi rampayı **−0,45** ile açıklıyor; soğutma tepkisi yalnızca
**+0,15**. İlçelerin %87'si son 14 günde yağmur yağmadığında *daha fazla*
tüketiyor. Sıralama da tesadüfi değil:

| en dik rampa | Tem/Nis | yağış tepkisi | en düz rampa | Tem/Nis | yağış tepkisi |
|---|---|---|---|---|---|
| BEYDAĞ | 4,87× | −0,23 | GÜZELBAHÇE | 0,78× | −0,04 |
| KINIK | 4,49× | −0,29 | DEMİRCİ | 0,90× | −0,07 |
| ALAŞEHİR | 3,45× | −0,24 | BALÇOVA | 1,07× | −0,01 |
| SARUHANLI | 2,77× | −0,37 | NARLIDERE | 1,29× | +0,18 |

Dik rampalılar Küçük Menderes ve Gediz sulama ovaları; düz olanlar sahil
İzmir — yani klima hikâyesinin **en yüksek** rampayı beklediği yer. Dosyadaki
en büyük ilçe olan ÖDEMİŞ (73.962 satır, 399 trafo) de sulanan Küçük Menderes
ovasında.

Bunun üzerine aynı Open-Meteo arşivinden **kök bölgesi toprak nemi (0–100 cm)**,
ET0, buhar basıncı açığı ve güneşlenme süresi çekildi. `w_smd` (kök bölgesi su
açığı) trafo bazlı bir tepki katsayısının sürücüsü yapıldı — soğutma
katsayısıyla tam olarak aynı mekanizma, aynı sızıntı sözleşmesi.

İki ölçülebilir kazanç:

- **Kapsama.** Gerçek kesimde kuraklık katsayısı trafoların **%79,7'si** için
  tahmin edilebiliyor; soğutma katsayısı yalnızca **%52,6'sı** için. Toprak
  nemi yıl boyu değişiyor (ıslak kış → kuru yaz), oysa `w_cdd22` yaz dışında
  tam olarak sıfır — geçmişinde sıcak dönem olmayan bir trafonun ölçülebilir
  soğutma katsayısı hiç yok. §8'de sabit sayılan tavan bu.
- **İşaret ayrımı.** Ortalama `m_dry_beta` sulama ovalarında **+0,020**,
  sahil-kentsel ilçelerde **−0,014**. İki ilçe tipi zıt işaret veriyor; mevsimle
  karıştırılabilecek bir sinyal bunu yapamaz.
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

Aynı fold'lar, aynı parametreler, tek koşum ortamı. `--features base` bütün dış
sütunları düşürür; `noagri` termik hava durumunu tutar, tarımsal bloğu düşürür;
`agrilite` gönderilen yapılandırmadır. Kontrol kolu (`noagri`) tarımsal blok
eklenmeden önce ölçülen rakamları **birebir** yeniden üretiyor (152 öznitelik,
65'i dış kaynaklı) — karşılaştırmayı güvenilir kılan şey bu.

```bash
python src/train.py --fold <ad> --features {base,noagri,agrilite} --rounds 4000 \
  --params '{"learning_rate":0.02,"num_leaves":31,"min_data_in_leaf":100,"feature_fraction":0.7}'
```
"""))

cells.append(code(r"""
AB = pd.DataFrame({
    "fold":   ["aug_sep_2025", "dec_mar_2026", "sep_dec_2025"],
    "base":   [0.8540, 0.9958, 1.3640],
    "termik": [0.7410, 0.9862, 1.3194],
    "tarim":  [0.7266, 0.9904, 1.3216],
    "naif":   [0.9640, 1.1960, 1.2779],
})

f, ax = viz.fig(7.6, 4.2)
x = np.arange(len(AB)); w = 0.26
b1 = ax.bar(x - w, AB.base,   w, color=viz.GRAY,   label="yalnızca iç öznitelikler")
b2 = ax.bar(x,     AB.termik, w, color=viz.BLUE,   label="+ termik hava durumu")
b3 = ax.bar(x + w, AB.tarim,  w, color=viz.AQUA,   label="+ toprak nemi (gönderilen)")
for xi, nv in zip(x, AB.naif):
    ax.hlines(nv, xi - 0.42, xi + 0.42, color=viz.INK, linewidth=2, zorder=5)
ax.annotate("naif temel model", (x[0] - 0.42, AB.naif[0]), textcoords="offset points",
            xytext=(0, 7), fontsize=9, color=viz.INK_2)
viz.bar_values(ax, list(b1) + list(b2) + list(b3))
viz.title(ax, "Dış veri her fold'da kazandırıyor; toprak nemi yalnızca yaz fold'unda",
          "RMSLE, düşük olan iyidir · özdeş parametreler (num_leaves=31, lr=0,02)")
ax.set_xticks(x)
ax.set_xticklabels(["aug_sep_2025\n(yaz)", "dec_mar_2026\n(kış)",
                    "sep_dec_2025\n(sonbahar)"])
ax.set_ylabel("RMSLE"); ax.set_ylim(0, 1.85); ax.legend(loc="upper left")
viz.clean_y(ax)
plt.show()
"""))

cells.append(md(r"""
Üç bulgu.

**Termik hava durumunun kazancı yazda yoğunlaşıyor** — sıcak fold'da 0,113
RMSLE, kış fold'unda 0,010. Beklenen şekil bu: soğutma derece-günleri
Aralık–Mart arasında sıfıra yakın, dolayısıyla orada söyleyecek fazla bir şeyi
yok. Ufuk ise Nis–Tem.

**Toprak nemi bloğu bölünmüş bir sonuç veriyor, temiz bir zafer değil.** Yaz
fold'unda 0,0144 kazandırıyor, kış fold'unda 0,0042 kaybettiriyor. Bu da tam
olarak mekanizmanın öngördüğü şekil: Aralık'ta sulama pompası çalışmaz, o yüzden
kış fold'unda bir kuraklık özniteliği ancak seyreltme yapabilir; hedef penceresi
gerçekten yaz olan tek fold'da ise açıklayacak bir şeyi vardır. Ufuk Nis–Tem
olduğu için gönderilen yapılandırma `agrilite`. **Bunun bir yargı olduğunu,
bütün fold'ların hemfikir olduğu bir sonuç olmadığını açıkça söylüyoruz.**
Tarımsal bloğun *tamamını* göndermek (ET0, buhar basıncı açığı, su bilançosu
pencereleri dahil) hiç göndermemekten kötü: `feature_fraction=0,7` altında 27
ek sütun, bilgilendirdiğinden fazlasını seyreltiyor.

**Ve sonra daha da dürüst olmak zorunda kaldık.** A/B'yi soğuk yönlendirme
açıkken tekrarladık — yönlendirme soğuk satırları öznitelik kümesinden bağımsız
kıldığı için bu, tarımsal bloğun *yalnızca sıcak sayaçlarda* ne yaptığını
temiz biçimde ölçüyor:

| fold | `agrilite` | `noagri` |
|---|---|---|
| `aug_sep_2025` (yaz) | **0,7087** | 0,7165 |
| `dec_mar_2026` (kış) | 0,9856 | **0,9803** |
| `sep_dec_2025` (sonbahar) | 1,2219 | **1,2203** |
| toplam | **2,9162** | 2,9171 |
| yalnız sıcak satır toplamı | 2,3334 | **2,3317** |

İki özet **ters işaretli**, ve tek tek farkların hepsi bizim gürültü tabanımızın
çok altında: *aynı* yapılandırmayı yalnızca öznitelik sütun sırası değiştirerek
tekrar koştuğumuzda soğuk RMSLE 1,9058'e karşı 1,9508 çıkıyor
(`feature_fraction=0,7` her ağaçta farklı sütunları örneklediği için). Liderlik
tablosu da aynı şeyi söylemişti: +0,00025.

Dolayısıyla dürüst sonuç şu: **tarımsal blok puan olarak nötr.** Onu tutmamızın
gerekçesi mekanizma (işaret deseni iki bağımsız koşumda da yazı kazanıp kışı
kaybediyor — Aralık'ta pompa çalışmaz) ve analitik değeri; ölçülmüş bir puan
kazancı değil. Ölçüm desteklemediği hâlde kazanç iddia etmemeyi tercih ediyoruz.

**Saf model, mevsim geçişinde naif temel modele yeniliyor** — `sep_dec_2025`
üzerinde 1,322'ye karşı 1,278. Dış veri farkı daraltıyor (base kolu 1,364) ama
kapatamıyor; sebebi yapısal: modelin eğitim bloklarında hedef aylara ait gözlem
yok. Gerçek ufuk yılın en dik mevsim geçişi olduğu için bu, tablodaki en can
sıkıcı satır — ve §7b'de anlatılan denemenin sebebi.
"""))

cells.append(md(r"""
## 7b. Ölçtüğümüz, gönderdiğimiz ve geri aldığımız

Bu bölüm çözümün en öğretici parçası: iyi kurulmuş bir çapraz doğrulamanın
bizi yanlış yöne göndermesi ve bunu nasıl yakaladığımız.

**Tur sayısı.** Tam eğitimde doğrulama kümesi yok, dolayısıyla erken durdurma
da yok — tur sayısı elle sabitlenmek zorunda. İlk gönderimde bu sayı (1200) bir
tahmindi; `src/rounds_curve.py` ile ölçtük. Birincil fold'un doğrulama eğrisi
~256. iterasyonda dibe vurup bozuluyor; yaz fold'u ise binlerce iterasyon
boyunca yavaşça iyileşiyor.

**Karışım.** Fold tablosunun söylediği açıktı: model seviye-kararlı pencerelerde,
naif temel model mevsim geçişlerinde kazanıyor. Log uzayında dışbükey karışım
`α·model + (1−α)·naif` iki gücü birleştirmeliydi. α'yı `src/blend_sweep.py` ile
taradık: α=0,7 hem üç fold'un toplamını en aza indiriyor hem de yaz fold'unun
kendi optimumuydu. Gönderdik.

**Ve puan kötüleşti.** Aşağıdaki sağ panelde mavi eğri — birincil fold —
α=0,7'de zaten *yükseliyor*. Üç fold'a eşit oy verdiğimiz için o uyarıyı
gömdük.
"""))

cells.append(code(r"""
rc = {  # rounds_curve.py çıktısı, 0,7 karışım RMSLE'si (num_leaves=31)
  "dec_mar_2026": {100: 1.0301, 200: 0.9987, 300: 0.9926, 400: 0.9916,
                   600: 0.9952, 800: 1.0022, 1200: 1.0158, 2000: 1.0301, 3000: 1.0449},
  "aug_sep_2025": {100: 0.7537, 200: 0.7388, 300: 0.7338, 400: 0.7281,
                   600: 0.7215, 800: 0.7183, 1200: 0.7142, 2000: 0.7115, 3000: 0.7096},
}
bs = {  # blend_sweep.py çıktısı: alpha -> RMSLE (naif ortak)
  "dec_mar_2026": {0.0: 1.1960, 0.3: 1.0810, 0.5: 1.0262, 0.6: 1.0066,
                   0.7: 0.9926, 0.8: 0.9844, 0.9: 0.9823, 1.0: 0.9862},
  "sep_dec_2025": {0.0: 1.2779, 0.3: 1.2357, 0.5: 1.2337, 0.6: 1.2408,
                   0.7: 1.2530, 0.8: 1.2704, 0.9: 1.2926, 1.0: 1.3194},
  "aug_sep_2025": {0.0: 0.9640, 0.3: 0.8103, 0.5: 0.7419, 0.6: 0.7212,
                   0.7: 0.7106, 0.8: 0.7106, 0.9: 0.7211, 1.0: 0.7417},
}

f, axes = viz.fig(9.6, 3.9, ncols=2)
ax = axes[0]
for name, d, c in [("dec_mar_2026 (kış, birincil)", rc["dec_mar_2026"], viz.BLUE),
                   ("aug_sep_2025 (yaz)", rc["aug_sep_2025"], viz.ORANGE)]:
    xs = sorted(d); ax.plot(xs, [d[k] for k in xs], "-o", ms=3.5, color=c, label=name)
ax.axvline(600, color=viz.INK_MUTED, linewidth=1, linestyle="--")
ax.annotate("fold ölçeğinde seçim: ~600", (600, 1.09), rotation=90, fontsize=8,
            color=viz.INK_MUTED, ha="right", va="top")
ax.set_xscale("log"); ax.set_xlabel("tur sayısı (log)"); ax.set_ylabel("RMSLE (0,7 karışım)")
ax.set_title("Tur eğrileri iki yöne çekiyor", fontsize=10); ax.legend(fontsize=8)

ax = axes[1]
for name, d, c in [("dec_mar_2026", bs["dec_mar_2026"], viz.BLUE),
                   ("sep_dec_2025", bs["sep_dec_2025"], viz.GRAY),
                   ("aug_sep_2025", bs["aug_sep_2025"], viz.ORANGE)]:
    xs = sorted(d); ax.plot(xs, [d[k] for k in xs], "-o", ms=3.5, color=c, label=name)
ax.axvline(0.7, color=viz.INK_MUTED, linewidth=1, linestyle="--")
ax.annotate("α=0,7", (0.7, 1.25), fontsize=9, color=viz.INK_MUTED, ha="right")
ax.set_xlabel("α  (1,0 = saf model, 0,0 = saf naif)")
ax.set_title("Karışım taraması: mavi eğri α=0,7'de zaten yükseliyor", fontsize=9)
ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
"""))

cells.append(md(r"""
### Neden yanıldık: naif temel modelin kendisi fold'a göre değişiyor

`naive_log = lvl_est + seas_dev` ve `seas_dev` öncelikle `m_month_dev`'i, yani
**trafonun HEDEF AYA ait kendi geçmişini** kullanır. O sütun ancak hedef ay
geçmişte zaten yaşanmışsa vardır:

| fold | hedef aylar geçmişte var mı | kendi-ayı kapsaması | α=0,7'nin etkisi |
|---|---|---|---|
| `aug_sep_2025` | yok | %0,0 | −0,031 *iyileştirdi* |
| `sep_dec_2025` | yok | %0,0 | −0,066 *iyileştirdi* |
| `dec_mar_2026` | Oca/Şub/Mar | %35,7 | **+0,006 kötüleştirdi** |
| **gerçek test** | Nis/May/Haz/Tem | **%36,4** | **+0,0235 kötüleştirdi** |

Karışıma oy veren iki fold'da naif temel modelin **hiçbir mevsim görüşü yok** —
sade bir seviye tahmincisine dönüşüyor, dolayısıyla onu karıştırmak saf
ortalamaya-çekme oluyor ve tabii ki iyi görünüyor. Gerçek teste yapısal olarak
benzeyen tek fold hayır dedi. Üstelik gerçek kesimde naif, her trafonun **sıcak**
2025 Temmuz'unu 2,5 °C daha serin geçen bir 2026'ya kopyalıyor.

**Alınan ders:** bir fold'a, naifinin kendi-ayı kapsaması teste ne kadar
benziyorsa o kadar ağırlık ver — eşit oy değil.

### Liderlik tablosu defteri

Elimizdeki tek kalibrasyon bu üç ölçüm:

| # | yapılandırma | öznitelik | RMSLE |
|---|---|---|---|
| 1 | `num_leaves=63`, 1200 tur, karışım yok | 145 | 1,06963 |
| 2 | `num_leaves=31`, 800 tur, **karışım α=0,7** | 152 | 1,09317 |
| 3 | `num_leaves=31`, **2000 tur**, karışım yok | 152 | **1,06807** |

İkinci ders buradan: **yaprak sayısı ile tur sayısı tek bir düğme.** Etkin
kapasite ≈ `num_leaves × tur`: #1 = 75.600, #2 = 24.800 (0,33 katı), #3 =
62.000. #2'de ikisini aynı anda kısmak çöküşü yarattı; çarpımı geri getirmek
puanı geri getirdi.

Üçüncü ders, dürüstlük payı: **#3, #1'i yalnızca 0,00156 geçiyor ve bu gürültünün
içinde.** Satır hataları bağımsız sayılırsa 4σ, ama hatalar trafo bazında güçlü
biçimde kümeleniyor (her trafo ~122 satır); trafo içi korelasyon 0,3–0,6
alındığında 0,5–1,7σ'ya iniyor. Yani #1 ile #3 ayırt edilemez. Kesin olarak
bildiğimiz tek şey #2'nin kötü olduğu — o fark kümelenme altında bile ~18σ.
"""))

cells.append(md(r"""
## 8. Kısıtlar

Açıkça yazıyoruz, çünkü her biri özel sıralama skoru için gerçek bir risk.

1. **Yaz rampasında eksik tahmin kalmaya devam ediyor** — havaya göre
   düzeltilmiş beklentiye kıyasla **−0,117 log birim** (Tem−May). Kontrolün
   naif hali — 2026 tahminini ham 2025 gerçekleşmeleriyle karşılaştırmak —
   *yanlı*: 2026 Nis–Tem'i 2025'ten hem daha serin hem daha yağışlı geçti ve
   ham farkın +0,088'i doğru davranış. `src/season_check.py` artık ikisini de
   düzeltiyor. Dikkat çekici olan şu: nem terimini eklemek açığı **kapatmıyor,
   0,115'ten 0,117'ye biraz açıyor** — çünkü Mayıs 2026 normaline göre
   Temmuz'dan daha nemliydi. Yani sulama mekanizması gerçek ve modeli
   iyileştiriyor, ama bu açık ondan sağ çıkıyor. Bilinen en büyük yanlılık bu.
2. **Soğutma tepkisi, önemli olan yapılandırmada doğrulanabilir değil** (§6) ve
   gerçek kesimde trafoların yalnızca **%52,6'sı** için ölçülebiliyor. Toprak
   nemi sürücüsü bu tavanı **%79,7'ye** çıkarıyor (§4b) — kısıtı kaldırmıyor
   ama daraltıyor.
3. **Soğuk başlangıç en büyük hata havuzu olmayı sürdürüyor** — test satırlarının
   %22'si, sıcak satırların kabaca iki katı hatayla (`dec_mar_2026` üzerinde
   RMSLE 1,92'ye karşı 0,99). Toplam kare hatanın yarısından fazlası hiç
   görülmemiş trafolarda. Kalan asıl problem burası; daha fazla ince ayar değil.
4. **Tahmin edilmiş değil gözlenmiş hava durumu** (§4). Kurallara uygun ve beyan
   edildi, ama 2026-03-31'de kurulmuş gerçek bir sistemde tahmin verisi olurdu.
5. **Tur sayısı ölçüm değil, ölçüme dayalı bir dış değerleme.** Eğriler fold
   ölçeğinde ölçüldü (§7b); tam eğitim ~2 kat satır görüyor. 2000 turu, 31
   yaprakta liderlik tablosundaki en iyi referansın etkin kapasitesini
   (`yaprak × tur`) korumak için seçtik — ve bu ufukta doğrulanmış değil.
6. **`agrilite` seçimi fold'lar arası oybirliği değil** (§7). Yaz fold'u lehine,
   kış fold'u aleyhine. Ufkun yaz olması gerekçemiz; mekanizmayı sınayabilen tek
   fold'un oyunu aldık.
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

Aynı kaynaktan çekilen **tarımsal değişkenler**: kök bölgesi toprak nemi (0–100
cm ortalama), **FAO-56 referans buharlaşma-terlemesi (ET0)**, buhar basıncı
açığı ve güneşlenme süresi — yine 47 ilçe için günlük, 2024-11-01 → 2026-07-31,
2015–2024 normaliyle birlikte. Gerekçesi ve ölçümü §4b'de.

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
