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

**Sonuç:** özel tabloda **1,03576**, 493 takım arasında **91.** (genel tabloda
1,03996, 98.). Bu skor #11'den geldi: beş tohumun ortalaması, 3000 tur (§7b).

---

### Çözümü şekillendiren altı karar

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

6. **Hangi kanıtın liderlik tablosuna aktarılacağını da ölçtük** — ve bu,
   çözümün en aktarılabilir parçası. On bir yükleme, #6'dan itibaren skor
   gelmeden **önce** yazılmış beklentiler, ve tutanı tutmayandan ayıran üç
   şartlık bir sınıflandırma kuralı (§7b). Kural, kayıttaki sekiz çağrının
   sekizini de doğru ayırdı — yedisi geriye dönük, biri (#7) yüklemeden önce —
   ve bir kez de bir yüklemeyi göndermeden durdurdu (§7c).

Bunun neden bir *sonuç* olduğunu gömmüyoruz: **iki kez,
iyi kurulmuş bir çapraz doğrulama bizi yanlış yöne gönderdi** — α=0,7'lik naif
karışımı (üç fold'un ikisi onayladı, liderlik tablosu 0,023 ceza verdi) ve soğuk
satırları eğitimden çıkarma kararı (fold farkı −0,007…−0,018 vaat etti, tablo
+0,0086 verdi). İkincisinde beklentiyi **yüklemeden önce yazdık** ve şartın
düştüğünü de önceden not ettik. §7b, bu iki yanılgıdan çıkardığımız üç şartlı
transfer kuralını, kuralın sekiz çağrı üzerindeki sicilini ve asıl hatanın bir
*sıralama* hatası olduğunu anlatıyor.

Aşağıdaki her sayı `src/` altındaki betiklerle yeniden üretilebilir; komutlar
ilgili sonucun yanında verilmiştir.
"""))

cells.append(md("""
## 0. Kurulum

Bu, depodaki **okunabilir** defter kopyasıdır. `src/` modüllerini deftere
gömmek yerine doğrudan depodaki gerçek `src/` dizinini kullanır; aşağıdaki
kurulum hücresi depo kökünü bulur ve yolu yazdırır.

Yerel çalıştırma için gerekenler:

| gereksinim | nasıl |
|---|---|
| yarışma verisi | `data/raw/` altına indir (bkz. `data/raw/README.md`) |
| hava durumu paneli | depoda `data/external/` altında hazır gelir (CC BY 4.0) |
| paketler | `pip install -r requirements.txt -r requirements-notebooks.txt` |

Kaggle'da çalışan, kendi kendine yeterli sürüm ayrıdır:
`notebooks/kaggle/01-submission.ipynb`. O defter `src/` paketini içine gömer ve
hava durumu panelini ekli Dataset'ten okur.
"""))

_install, _mods, _nbytes = install_source(NEEDS, weather=False, embed=False)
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
print(f"veri  -> {C.RAW.relative_to(C.KAGGLE_ROOT if C.ON_KAGGLE else C.ROOT)}")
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

**Mevsim terimini neden bıraktık.** Fold'lar soğuk trafo için düz bir seviye
(λ=0) tercih eder. Bu bir yanılsama: test edilen sekiz kesimin dördünde
`seas_dev` soğuk satırlarda tam olarak sıfırdır (geçmiş hedef aylara ulaşmıyor),
kalan dördünde hedef pencere kıştır. Gerçek kesimde geçmiş 15 aylık olduğu için
indeks Nis-Tem'i kapsıyor ve soğuk trafolar için **+0,625 log birimlik (×1,87)**
bir Tem−May rampası öneriyor; aynı aylarda 2025 gerçekleşmeleri **+0,647
(×1,91)** veriyor. Yani kalibre. λ=0 yapmak 60.495 soğuk Temmuz satırını ~0,36
log birim düşük tahmin ederdi. Bu, α=0,7 karışımını iki fold'da iyi gösterip
liderlik tablosunda 0,023 puana mal eden **aynı kapsama tuzağı** (§7b).

**Denenip reddedilenler:** soğuk satırları ağırlıklandırma (×3, ×8 → 1,9833 ve
2,0092 — daha kötü); yalnız soğuk satırlarla eğitilen ayrı model (1,9274 —
önselden iyi değil); önseli boosting'in başlangıç skoru yapmak (fold toplamını
kazanıyor ama **yaz fold'unu kaybediyor**, 0,8121'e karşı 0,7264); devreye alma
partisi öznitelikleri (geçmişte güçlü, uygulanacağı soğuk trafolarda korelasyon
≈ 0); p7/p8 önekleri.
"""))

cells.append(md(r"""
### 3e. Soğuk satırların EĞİTİMDEKİ rolü — ölçtük, gönderdik ve yanıldık

Yönlendirilen soğuk satırların **eğitimde** ne işi var? Test anında tahminleri
atıldığına göre yardım edemezler; buna karşılık modeli hiç kullanmadığımız bir
nüfusa doğru çekerler. Çıkardık, gönderdik, **liderlik tablosunda kaybettirdi**
(1,04236 → 1,05094 — işaret yanlıştı) ve geri aldık. İki karıştırıcı önce elendi:
erken durdurma kuralı soğuk satırlar tarafından yönetiliyordu ve bu defterdeki
bütün fold sıcak sayılarını kötümser yapmıştı (düzeltmesi ve sonucu §7b'de); ve
aynı sayıda rastgele *sıcak* satır çıkarmak hiçbir şeyi değiştirmiyor (0,7418'e
karşı 0,7400) — etki satır sayısından değil, satırların soğukluğundan geliyor.
Geriye kalan ölçüm, gemiye alınan yapılandırmada:

| fold | eğitimdeki soğuk pay | tut | çıkar | Δ |
|---|---|---|---|---|
| `aug_sep_2025` | %6,8 | **0,6468** | 0,6692 | **+0,0225** |
| `sep_dec_2025` | %8,6 | 0,8678 | **0,8655** | −0,0023 |
| `dec_mar_2026` | %11,3 | 0,7233 | **0,7097** | **−0,0136** |
| **gerçek tam uyum** | **%14,0** | | | |

Soğuk payında monoton ve ~%8,7'de işaret değiştiriyor — ama gerçek kesim %14,0
ile üç fold'un da *ötesinde*. Bunu yüklemeden **önce** yazdık, yine de gönderdik.
Neden gönderdiğimiz ve asıl dersin ne olduğu §7b'de.
"""))

cells.append(md(r"""
### 3f. Soğuk önselde geriye ne kaldı? Neredeyse hiçbir şey

Yönlendirilen satırlar hâlâ toplam kare hatanın %60-70'i, ve yönlendirdiğimiz
tahminci tek başına ~1,84 alıyor. O halde şu soruyu sonuna kadar götürdük:
geçmişi olmayan bir trafo hakkında elimizde olan **her** özniteliği tek tek
iç içe önsele bir katman olarak ekleyip beş kesimde örneklem dışı ölçtük.

| eklenen katman | Δ soğuk RMSLE | kazandığı kesim |
|---|---|---|
| **sıralı `guc` + `tanim_len`** | **−0,0100** | **5/5** |
| + `tanim_len` | −0,0061 | 4/5 |
| + sıralı `guc` (`log1p`'te doğrusal) | −0,0050 | 4/5 |
| + devreye alma ayı | −0,0034 | 4/5 |
| + `tanim_p5` / `ilce`×`tanim_p4` | −0,0000 | 2/5 |
| + `lok_depth` | +0,0005 | 3/5 |
| + `ilce` (düz) | +0,0049 | 1/5 |
| **+ büyük-parti bayrağı (≥50)** | **+0,0103** | **0/5** |
| **+ parti-boyu kovası** | **+0,0207** | **0/5** |

İki sonuç öne çıkıyor.

**`guc` sıralı bir fiziksel büyüklük, 41 ilgisiz kova değil.** 50'den 35800'e
uzanan bir trafo gücü. Kategorik katman her dereceyi *küresel* ortalamaya
çekerek sıralamayı yok ediyor; testte hiç görülmemiş tek derece (30930) sıfır
katkı verip trafoyu komşusu 32250 yerine genel önsele düşürüyor. `log1p(guc)`
üzerinde doğrusal bir uyum ekseni koruyor. `tanim_len` ise `tanim_p6`'dan sonra
geliyor: p6 gruplarında ortanca 3 trafo var ve sert büzülüyorlar, daha kaba bir
gruplama artıkta hâlâ sinyal buluyor. İkisi birlikte soğuk R²'yi 0,166'dan
**0,174**'e taşıyor ve beş kesimin beşinde kazanıyor.

**Devreye alma PARTİSİ üyeliği ise aktif olarak zarar veriyor.** Bu bizim ayakta
duran hipotezimizdi: 2026-05-11'de **1.326 trafo birlikte** devreye alınıyor,
dolayısıyla bir "parti" olmalı ve o partinin ortak bir seviyesi olmalı. Ölçüm
tersini söylüyor — beş kesimin **sıfırında** kazanıyor. Bu trafolar bir *tarih*
paylaşıyor, bir *seviye* değil. (Daha önce parti *büyüklüğü*nü reddetmiştik;
bu, üyeliğin kendisinin de taşımadığını gösteriyor.)

Sonuç, negatif ama netleştirici: (`ilce`, önek, `tanim_len`, `lok_depth`,
devreye alma tarihi, parti) altısında da soğuk R²'yi ~0,17'nin ötesine taşıyan
hiçbir şey yok. **Kalan soğuk hata kullanılmamış bir sütunda değil.**

Ama bu "indirgenemez" demek *değil* — ve ayrım önemli. Bir kâhine her soğuk
trafonun kendi gerçek ortalama seviyesini verip aynı beş kesimde puanladık:

| soğuk satır tahmincisi | RMSLE |
|---|---|
| gönderilen önsel | 1,9136 |
| **kâhin: trafonun kendi gerçek ortalama log seviyesi** | **0,3480** |
| kâhin seviye + kendi gerçek aylık sapması | 0,2819 |

Kare cinsinden — ki RMSLE zaten odur — **soğuk kare hatanın %96,7'si seviye
hatası.** Yalnızca 0,282'si trafo-ay içindeki günlük gürültü. Ödül gerçek ve
devasa (1,91 → 0,35); onu alacak bilgi **dosyada yok**. `lokasyon`
`İL>BÖLGE>İLÇE` olduğundan `ilce` zaten en ince coğrafi kırılım ve iki üst
düzey tek başına `guc`'e yeniliyor. Aramayı burada durduruyoruz — tükenmiş olan
sütunlar, problem değil.

Seviye *dışındaki* kanalı da ölçtük: yeni devreye alınan bir trafo ilk
haftalarında kendi yerleşik seviyesinin altında mı çalışıyor? Aynı ilçenin
yerleşik trafolarına karşı — mevsim karıştırıcısını öldüren kontrol — 1.747 yeni
trafoda **gün 0'da −0,656** (bu zaten bildiğimiz kısmi okuma), gün 1'den sonra
**sıfır**: 8–14. günlerde −0,008, 22–30'da −0,001. Üstelik tek rampalı kohort
*tek başına* devreye alınanlar; 2026-05-11'deki 1.326'lık parti — soğuk test
satırlarının **%68'i** — tam olarak +0,000 gösteriyor.

### Ve SICAK tarafta ne var? Aynı merdiveni oraya da kurduk

Soğuk başlangıcı "en büyük blok" olduğu için önceliklendirdik ve
tamamlayıcısını hiç denetlemedik — oysa "hatanın yalnızca dörtte biri" tek
başına bakmamak için bir gerekçe değil. Aynı kâhin merdiveni, sıcak trafolarda:

| sıcak satır tahmincisi | RMSLE |
|---|---|
| trafonun kendi geçmiş ortalaması | 0,9533 |
| **kâhin: kendi gerçek ufuk ortalaması** | **0,4885** |
| + kendi gerçek aylık sapması | 0,3469 |

Sıcak kare hatanın **%73,7'si seviye KAYMASI**: trafonun geçmiş ortalaması ile
ufuk ortalaması arasındaki hareket — sd 0,67–0,81 log birimi, ortalama ≈ 0, yani
yanlılık değil dağılım. Trafo-ay içindeki günlük gürültü yalnızca %13,2.

**Şerh: merdiven ölçümdür, liderlik tablosuna çevrimi DEĞİLDİR.** Soğuğun testte
~1,84–1,90 aldığı ve tablonun 1,0421 olduğu varsayımından **geri çözülünce**
sıcak RMSLE ≈ 0,60–0,66, soğuk ise kare hatanın %69–74'ü çıkar — bölümün
başındaki %60-70 aralığının üst ucunda, çünkü o aralık fold'lardan, bu ise
liderlik tablosundan geliyor. Aynı geri çözüm kusursuz bir sıcak *seviye*
tahmincisini tabloda kabaca −0,05 … −0,13 eder. Aralıkların genişliği dürüst
olanı: yukarıdaki üç satır ölçüldü, bu paragraftaki üç sayı ölçülmedi.

**Yine de bu bir boşluk değil — çünkü kanal zaten döşenmiş.** Kesimde donmuş
öngörücülerle, her seferinde bir kesim dışarıda bırakarak (6 kesim, 11.979
trafo-kesim), kaymanın örneklem dışı **R²'si 0,352** ve altı kesimde de kararlı
(0,19–0,48). İşi yapan üç öngörücü — `t28` (+0,616), `t91` (+0,422), `zf`
(+0,291) — **zaten modelin sütunları**: `m_trend_28_365`, `m_trend_91_365`,
`m_zero_frac`; `features.py` ayrıca `lvl_recent`'ı tam geçmiş ortalamasına değil
`m_lt_mean_91`'e çapalıyor. Yani sıcak taraf küçük olduğu için değil, **ölçülüp
zaten bağlandığı için** kapanıyor: buradan gelecek her kazanç iddiası, bu
sütunları hâlihazırda tutan bir model üzerinde bir *fold skoru farkı* olurdu —
§7b'nin (a) şartı, bu çerçevenin yakalamak için var olduğu kanıt türü.

İki merdiven birlikte hata bütçesini kapatıyor, ve bütçe bu çözümün her tasarım
kararını açıklıyor: **en büyük blok, dosyadaki hiçbir sütunun ulaşamadığı soğuk
trafo seviye hatası; ikincisi sıcak seviye kayması, ve o modele zaten verildi.**
"""))

cells.append(code(r"""
# Kaynaklar: soğuk pay ve kare hata ayrıştırması jüri defteri §3 ve §7'de;
# seviye/gürültü kırılımı beş kesimde kâhin ölçümünden (1,9136 -> 0,3480).
COLD_SQ = 0.65          # soğuk satırların kare hatadaki payı (aralık %60-70)
LEVEL_FRAC = 0.967      # ...bunun ne kadarı SEVİYE hatası (kâhin ölçümü)
seg = [("sıcak trafolar", 1 - COLD_SQ, viz.GRAY),
       ("SOĞUK — seviye hatası", COLD_SQ * LEVEL_FRAC, viz.RED),
       ("soğuk — günlük gürültü", COLD_SQ * (1 - LEVEL_FRAC), viz.SEQ[0])]
rows = [("test SATIRLARI", [("sıcak", 0.778, viz.GRAY), ("soğuk", 0.222, viz.RED)]),
        ("KARE HATA", seg)]

f, ax = viz.fig(8.0, 2.9)
for yi, (lab, parts) in enumerate(rows):
    left = 0.0
    for nm, w, c in parts:
        ax.barh(yi, w, left=left, height=0.52, color=c,
                edgecolor=viz.SURFACE, linewidth=1.5)
        if w > 0.05:
            ax.annotate(f"{nm}\n{w:.0%}", (left + w / 2, yi), ha="center",
                        va="center", fontsize=8.5,
                        color="white" if c != viz.GRAY else viz.INK)
        left += w
ax.annotate("%2 — trafo-ay içi günlük gürültü,\nindirgenemez",
            (0.995, 1.34), fontsize=8, color=viz.INK_MUTED,
            ha="right", va="top")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
ax.set_xlim(0, 1); ax.set_ylim(1.62, -0.45); ax.set_xticks([])
for sp in ("top", "right", "bottom", "left"):
    ax.spines[sp].set_visible(False)
viz.title(ax, "Hata bütçesi: satırların %22'si, hatanın üçte ikisi",
          "ve o üçte ikinin %97'si, hiçbir sütunun açıklamadığı bir SEVİYE hatası")
plt.tight_layout(); plt.show()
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

Ama "boşluk yapısal" bir itiraf, tasarım değil. Aşağıdaki bölüm, bu düzeneği
yeniden kursak neyi başka türlü yapacağımızı yazıyor — ve §7b'de anlatacağımız
iki yanılgının ikisi de tam olarak buradaki eksiklerden çıktı.

### 6b. Bu düzeneği yeniden kursak ne yapardık

Bunu ayrı yazıyoruz çünkü fold tasarımındaki eksiklerimizi **sonradan**, iki
başarısız yüklemenin ardından öğrendik (§7b) ve dersler tasarım bölümüne hiç
geri dönmedi. Dördü de somut; ilk üçü yeni veri gerektirmiyor.

**1. Eşit oy yerine ağırlıklı fold toplamı.** Şu anda üç fold'un RMSLE toplamını
alıyoruz. α=0,7'lik karışım hatası (§7b) tam olarak bunun bedeliydi: iki fold
lehte oy verdi, ikisi de naif temel modelin **mevsim görüşünün olmadığı**
fold'lardı, ve gerçek teste yapısal olarak benzeyen tek fold hayır dedi. Ağırlık
ölçülebilir bir büyüklük — naifin kendi-ayı kapsamasının teste (%36,4) uzaklığı
— ve bugün hesaplanabilir: `dec_mar_2026` %35,7 ile ağırlığın neredeyse tamamını
alırdı. Bu bir hiperparametre değil, fold'un teste benzerliğinin ölçüsü.

**2. Kesimleri takvime göre değil, mekanizma değişkenine göre seçmek.** Bu, bu
çözümün en aktarılabilir fikri ve biz onu yalnızca *aday seçiminde* kullandık.
Üç şart (§7b) bir tahminin aktarılıp aktarılmayacağını söylüyor; (c) şartı,
gerçek kesimin mekanizma değişkenindeki değerinin ölçülen noktaların **arasına**
düşmesini istiyor. Fold'ları seçerken bu şartı hiç uygulamadık — kesimleri takvim
uygunluğuna göre aldık, sonra her tahminde (c)'nin tutup tutmadığını tek tek
kontrol etmek zorunda kaldık. Doğrusu tersi: kesim kümesini, ilgilenilen
mekanizma değişkeninin gerçek kesimdeki değerini **kuşatacak** biçimde seç.
O zaman (c) kurulum gereği sağlanır ve ihlâlleri yakalamak için ayrı bir
denetime gerek kalmaz. #7'nin soğuk payı (%14,0) üç fold'un da (%6,8 / %8,6 /
%11,3) ötesindeydi; bunu kuşatan bir dördüncü kesim **eklenebilirdi** ve o
yükleme hiç gönderilmezdi.

**3. Durdurma kuralını bir kapı hâline getirmek.** Doğrulama kümemiz, tahminlerini
zaten attığımız soğuk satırları içeriyordu; iki fold'u %8–13 tur sayısında
kesiyordu ve bu defterdeki *bütün* sıcak sayıları kötümser yapmıştı (§7).
Bunun bir anekdot değil, koşulan bir denetim olması gerekirdi: **erken durdurmayı
süren satır kümesi, puanladığın satır kümesine eşit mi?** Tek satırlık bir
onaylama, üç fold'un ikisinde 0,035–0,076 RMSLE değerinde.

**4. Ve gerçekten yeni veri isteyen iki şey.** Bunlar dürüstlük gereği ayrı:

- *Nis–Tem hedefi + ≥1 yıl geçmiş* aynı anda ancak **ikinci bir yıllık geçmişle**
  mümkün. Bu dosyada yok ve hiçbir düzenekle üretilemez.
- *Soğuk seviye.* §3f ödülü ölçüyor: kâhin seviyeyle soğuk RMSLE 1,91 → 0,35,
  liderlik tablosunda 1,042 → 0,602. Denediğimiz her sütun soğuk R²'yi 0,174'te
  bırakıyor, çünkü dosyadaki sütunlar trafonun **dağıtım hiyerarşisindeki yerini**
  anlatıyor, **ne beslediğini** değil. §4b'nin bulgusu tam da burada işe yarıyor:
  Ege'de yaz rampasını sulama sürüyor, yani filo en az iki tüketim rejimine
  ayrılıyor — sulama ve değil — ve hiç geçmişi olmayan bir trafonun hangisinde
  olduğunu işaretleyen tek bir sütun yok. **Bir sonraki veri turu için
  istediğimiz sütun bu: abone sınıfı / tarife tipi ya da bağlı yük.** Bunun
  ölçülmüş değil, mekanizmadan türetilmiş bir hipotez olduğunu belirtelim —
  ama test edilebilir bir hipotez ve ödülün büyüklüğü onu bu listedeki her
  şeyden değerli kılıyor.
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
kıldığı için bu, tarımsal bloğun *yalnızca sıcak trafolarda* ne yaptığını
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

**Ve bu tablodaki en can sıkıcı satırı düzeltmek zorunda kaldık.** Daha önce
"saf model, mevsim geçişinde naif temel modele yeniliyor — `sep_dec_2025`
üzerinde 1,322'ye karşı 1,278" diye rapor etmiştik. O ifade iki bakımdan
yanlıştı ve ikisi de bizim düzeneğimizin kusuruydu:

| `sep_dec_2025`, genel RMSLE | model | naif |
|---|---|---|
| yönlendirmesiz, eski durdurma kuralı (rapor edilen) | 1,3216 | **1,2779** |
| yönlendirmeli, eski durdurma kuralı | **1,2205** | 1,2357 |
| **yönlendirmeli, düzeltilmiş durdurma kuralı (gemiye alınan)** | **1,1753** | 1,2357 |

Birincisi *gönderdiğimiz yapılandırma değil* — soğuk yönlendirme açık gidiyor.
İkincisi, §3e'deki erken durdurma kusuru: kural soğuk satırlarda duruyordu ve bu
fold'u **155 turda** kesiyordu; yalnızca sıcak satırlarda durdurduğumuzda 1.942
tura gidiyor ve sıcak RMSLE 0,9466'dan **0,8710**'a düşüyor. Yani model o fold'da
naifi kaybetmiyor, **0,060 farkla kazanıyor** — eski sonuç yetersiz eğitilmiş bir
modeli ölçüyormuş.

Bunu silmek yerine yazıyoruz, çünkü ders düzeneğe dair: **doğrulama kuralınızın
hangi satırlar tarafından yönetildiğini kontrol edin.** Bizimki, tahminlerini
zaten attığımız bir nüfus tarafından yönetiliyordu ve bu defterdeki *bütün* fold
sıcak sayılarını kötümser yapmıştı.
"""))

cells.append(md(r"""
## 7b. Hangi kanıt liderlik tablosuna aktarılır? Ölçtük.

**Bu bölümün sonucu, hikâyesinden önce geliyor.** On bir yükleme yaptık;
#6'dan itibaren her birinin beklentisini **skor gelmeden önce** yazdık, ve
tutanı tutmayandan ayıran şeyin ne olduğunu aradık. Bulduğumuz şey bir model iyileştirmesi değil, bir **sınıflandırma
kuralı**: bir ölçümün liderlik tablosuna aktarılıp aktarılmayacağı, ölçümün
büyüklüğünden değil **şeklinden** okunuyor. Kural üç şarttan ibaret (aşağıda),
ve sicili şu:

| | sayı |
|---|---|
| doğru sınıflandırdığı çağrı | **8/8** (6 yanlış, 2 doğru) — 7'si geriye dönük |
| **önceden** yapılan ve tutan sınama | 1 (#7: "geçmez" dedi, geçmedi) |
| **önceden** bir yüklemeyi durdurması | 1 (`--cold-seas`, §7c) |

Ve kuralın kendi sınırı da ölçüldü: **üç şart İŞARETİ satın alıyor, BÜYÜKLÜĞÜ
değil** (#6 ile #8 aynı şekle sahip, aktarımları 0,96× ve ~16×).

Aşağısı bu kuralı üreten kanıt — iki başarısız yükleme, keşfedildikleri sırayla.
Bunları silmek yerine yazıyoruz çünkü kuralın *değeri* tam olarak burada:
ikisini de, gönderilmeden önce, kural elimizde olsaydı durdurabilirdik.

**Tur sayısı.** Tam eğitimde doğrulama kümesi yok, dolayısıyla erken durdurma
da yok — tur sayısı elle sabitlenmek zorunda. İlk gönderimde bu sayı (1200) bir
tahmindi; `src/rounds_curve.py` ile ölçtük. Birincil fold'un doğrulama eğrisi
~256. iterasyonda dibe vurup bozuluyor; yaz fold'u ise binlerce iterasyon
boyunca yavaşça iyileşiyor.

Bu eğrinin **kendisini** en sonunda liderlik tablosunda sınadık (#11).
Aşağıdaki sol panelde 2000 → 3000 adımı kışta **+0,0148**, yazda **−0,0019**;
panel 0,7 karışımlı RMSLE çizdiği için, gönderilen **karışımsız** yapılandırmada
aynı adım kışta **+0,0252**, yazda **−0,0040**. Tabloda gerçekleşen ise
**+0,00004** oldu — kış kolunun **0,0016 katı**. Yani sorun eğrinin iki yöne
çekmesi bile değil; **fold eğrisinin büyüklüğü gerçek kesime hiç
aktarılmıyor.**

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

### Liderlik tablosu defteri — on bir yükleme

Elimizdeki tek fold→test kalibrasyonu bu. Her satır bir Kaggle koşumu; #6'dan
itibaren her biri için **skor gelmeden önce** bir tahmin kaydedildi.

| # | önceki en iyiye göre değişiklik | RMSLE |
|---|---|---|
| 1 | `num_leaves=63`, 1200 tur, karışım yok | 1,06963 |
| 2 | `num_leaves=31`, 800 tur, **karışım α=0,7** | 1,09317 |
| 3 | `num_leaves=31`, **2000 tur**, karışım yok | 1,06782 |
| 4 | #3 + **tam** tarımsal blok | 1,06807 |
| 5 | #3 + `agrilite` + iç içe önsel + soğuk yönlendirme | 1,05316 |
| 6 | #5 + önseli **hâlâ ölçüm gönderen** filoya kur | **1,04236** |
| 7 | #6 + soğuk satırları eğitimden çıkar | 1,05094 |
| 8 | #6 + önselde sıralı `guc` + `tanim_len` | **1,04212** |
| 9 | #8 + `--boundary` (kısmi okuma düzeltmesi) | 1,04214 |
| 10 | #8 + **beş tohumun log-uzayı ortalaması** | **1,03992** |
| 11 | #10 + tur sayısı 2000 → 3000 | 1,03996 |

Tablodaki skorlar **genel** tablonun. Yarışma kapandığında özel tabloda
**1,03576** (493 takım arasında 91.) aldık ve bu skor #11'den geldi.

**Yaprak sayısı ile tur sayısı tek bir düğme** (#1→#2→#3). Etkin kapasite ≈
`num_leaves × tur`: #1 = 75.600, #2 = 24.800 (0,33 katı), #3 = 62.000. #2'de
ikisini birden kısmak çöküşü yarattı.

**Ama kapasite her yerde bu kadar keskin değil — bunu da ölçtük.** #11, #10'un
tarifini yalnızca tur sayısında 2000 → 3000 yaparak tekrarladı; etkin kapasite
62.000 → 93.000, yani **1,5 kat**. Tablo **+0,00004** verdi: eşleştirilmiş
gürültünün **0,016σ'sı**, kayıttaki en küçük hareket. Karşılaştırın: #1→#2'nin
0,33 katlık kapasite düşüşü tabloyu 0,0235 oynatmıştı. Yani kapasite yüzeyi
genelde düz değil, **[2000, 3000] aralığında düz** — bir optimumun yakınında
beklenen şey, ama fold eğrisinin aynı adım için vaat ettiğinin (kışta +0,0252,
yazda −0,0040) de tamamen dışında. Final tarif yine de 3000'de, çünkü özel
tablodaki sonuç bu koldan (#11) geldi. Bu bir "daha iyi" iddiası değil: genel
tablo iki kolu ayıramadı ve #10'un özel skoru kayıtlı değil.

**Ve küçük hareketler okunamaz.** Liderlik tablosu iki gönderimi *aynı*
satırlarda karşılaştırdığı için önemli olan büyüklük, tek bir skorun sd'si
değil **farkın** sd'sidir. Fold tahminlerini trafo bazında yeniden örnekleyip
(hatalar trafo içinde kümeleniyor, her trafo ~122 satır) test çerçevesine
ölçekleyerek:

| liderlik tablosunun test payı | tek skorun sd'si | **farkın sd'si** |
|---|---|---|
| %100 | 0,0288 | **0,0025** |
| %30 | 0,0526 | 0,0044 |
| %20 | 0,0644 | 0,0055 |

Eşleştirilmiş sd her payda ~11 kat küçük. Buna göre #5 (5,8σ) ve #6 (4,2σ)
gerçek; **#4 vs #3 tarımsal A/B'si 0,05σ**, yani liderlik tablosu tarımsal
bloğu hiçbir zaman kullanılabilir bir hassasiyetle ölçmedi (§7'deki "puan
olarak nötr" sonucu buradan geliyor); #3 vs #1 de 0,7σ ile gürültünün içinde.

### İkinci yanılgı: #7'yi önceden kaydettik, yine de gönderdik

Soğuk satırları eğitimden çıkarmayı (§3e) **−0,007 ile −0,018 arası** bir kazanç
bekleyerek gönderdik. Gerçekleşen **+0,00858** — işaret yanlış. Sıcak satırlara
çevrildiğinde (soğuk satırların #6 ile birebir aynı olduğu doğrulandı) sıcak
RMSLE **≈ +0,016** hareket etti; eşleştirilmiş gürültüye karşı 3,4σ. Gerçek bir
gerileme, gürültü çekilişi değil. Geri alındı.

Ardından iki mekanizma sınandı ve **ikisi de reddedildi**: (i) soğuk satırlar
orta kesimlerde yoğunlaştığı için çerçeveyi yeniden ağırlıklandırıyor olabilir
— gerçek, ama etki *lehte* yönde çalışıyor (Nis–Tem hedef payı %12,17 → %13,19);
(ii) soğuk satırlar, ince geçmişli sıcak trafoların da geçtiği NaN dalını
çapalıyor olabilir — ≤60 gözlemli sıcak pay monoton değil (%25,5 / %16,8 /
%15,7 / %5,5).

**Dürüst sonuç: ölçtüğümüz hiçbir değişken işareti öngörmüyor.** Üç fold ve dört
aday açıklayıcıya her zaman bir hikâye uydurulabilir; gerçek kesimdeki tersine
dönüş, uydurulduğunun kanıtı. **Beşinci bir değişken aramıyoruz** — ders eksende
değil, aşağıdaki sıralama kuralında.

### Kural: hangi kanıt aktarılır, hangisi aktarılmaz

İki yanılgıyı yan yana koyunca ortak yapı çıkıyor. Bir ölçüm liderlik tablosuna
ancak şu üç şart birlikte sağlanırsa aktarılıyor:

**(a)** ölçüm bir *fold skoru farkı* değil, **modelden bağımsız**;
**(b)** mekanizması **gerçek kesimde ölçülebilir**;
**(c)** gerçek kesimin o mekanizma değişkenindeki değeri, ölçülen noktaların
**arasına düşüyor** — ötesine değil.

Kuralı kayıttaki her çağrıya geriye dönük uyguladık:

| çağrı | (a) | (b) | (c) | kural | sonuç |
|---|---|---|---|---|---|
| `tanim_p6`+`guc` örneklem içi R²=0,594 | yok | yok | yok | geçmez | **yanlış** (0,031) |
| α=0,7 karışımı | yok | var | **yok** (%0 → %36,4) | geçmez | **yanlış** (+0,023) |
| devreye alma kohort büyüklüğü | yok | yok | — | geçmez | **yanlış** (kor ≈ 0) |
| `tanim_p3..p6`'yı düşürmek | yok | — | — | geçmez | **yanlış** (sıra değişince tersine döndü) |
| #5 yönlendirme büyüklüğü | yok | yok | **yok** (243g → 455g) | geçmez | **yanlış** (−0,0147) |
| iç içe önsel katmanları | var | var | var | geçer | **tuttu** (5/5) |
| #6 aktif-filo önseli | var | var | var (%13,8 ∈ [%3,1; %15,9]) | geçer | **tuttu** (−0,0108) |
| **#7 soğuk satırları çıkar** | **yok** | var | **yok** (%14,0 > %11,3) | **geçmez** | **yanlış** (+0,0086) |

**Altı yanlış çağrı, iki doğru — sekizi de doğru sınıflandırıldı.**
Yanlışlardan ikisi (karışım ve #5) kuralın *türetildiği* vakalar, yani gerçekten
bağımsız skor **4 yanlış / 2 doğru**. Sonuncu satır, #7, kuralın ilk **önceden**
yapılmış sınaması: şartın düştüğünü yüklemeden önce yazdık.

Son dört yükleme (#8, #9, #10, #11) bu tabloda **yok**, ve yokluğu kasıtlı.
İlk üçü üç şartı da geçiyor, ama gerçekleşen hareketleri (−0,00024, +0,00002 ve
−0,00220) gürültü tabanının altında kaldığı için "tuttu/tutmadı" diye
puanlanacak çözünürlükte değiller — **#10 dahil, ve #10 genel tablodaki en iyi skorumuz.**
#11 ise üç şartın **üçünden de** düşüyor ve işareti zaten öngörülmemişti; işareti
olmayan bir çağrı sınıflandırılmış bir çağrı değildir. Dördü de yükleme öncesinde
"bu bir sınama değildir" diye kaydedildi ve sonuçları iyi geldi diye başarı
hanesine yazılmadı. Bunun neden ayrı bir kapı olduğu aşağıda.

### Asıl hata bir sıralama hatasıydı

Aynı oturumda iki aday hazırdı:

| | şartlar | beklenen |
|---|---|---|
| soğuk önsel iyileştirmesi | **(a)(b)(c) hepsi geçiyor** | −0,0039 |
| **soğuk satırları çıkar (#7)** | (a) ve (c) düşüyor | −0,007 … −0,018 |

**#7 beklenen değere göre öne alındı** — yani kendi kuralımızın "güvenilmez"
dediği bir tahmin, güvenilir olanı yalnızca *daha büyük* olduğu için geçti.

> **Kural:** şartı düşen bir kanıttan gelen büyüklükler, şartı geçen bir
> kanıttan gelen büyüklüklerle **kıyaslanabilir değildir.** Şartı geçen bir
> aday hazırsa, alternatifin büyüklüğü ne olursa olsun önce o gönderilir.

Bu, #7'nin satın aldığı asıl şey; ve bir sonraki yüklemenin (#8) sırasını
belirleyen de bu oldu. **#8 gönderildi ve 1,04236 → 1,04212 yaptı: yeni en iyi
skor, ama beklediğimizin 16'da biri.**

### Ve #8, kuralın kendisini bir kez daha daralttı

#6 ile #8 *aynı* kanıt şekline sahip: modelden bağımsız, örneklem dışı, gerçekten
soğuk trafolarda, beş kesimin beşinde. Yine de aktarımları uyuşmuyor:

| | ölçülen soğuk kazanç | tabloya yansıyan | oran |
|---|---|---|---|
| **#6** önseli aktif filoya kur | −0,0264 | **−0,0275** | **0,96×** |
| **#8** sıralı `guc` + `tanim_len` | −0,0100 | **−0,0006** | **~16×** |

Yani **üç şart İŞARETİ satın alıyor, BÜYÜKLÜĞÜ değil.** Bunu #8 göndermeden
önce söyleyebilirdik ve söylemedik — asıl ders bu:

> **Tek kapı değil, iki kapı.** (1) *Sınıflandırma:* kanıt üç şartı geçiyor mu?
> Bu, tahmine **inanıp inanmayacağını** söyler. (2) *Okunabilirlik:*
> beklenen etki, eşleştirilmiş gürültünün 2σ'sından büyük mü? Bu, yüklemenin
> sana bir şey **öğretip öğretmeyeceğini** söyler.
>
> #8 birinci kapıyı geçti, ikincisinde kaldı: −0,0039 beklentisi %100 genel
> tabloda bile yalnızca 1,6σ. Bedava olduğu için göndermek doğruydu; ama onu
> bir *sınama* diye anlatmak yanlıştı.

Bir hipotez — ve **n=2'ye uydurulmuş olduğunu açıkça yazıyoruz, hiçbir sıralama
buna dayandırılmadı:** #6 bir **yanlılık** düzeltmesiydi (önsel, %13,8'i ölmüş
bir filoya kurulduğu için her soğuk trafoyu +0,319 log birim düşük tahmin
ediyordu — tüm nüfusa ortak bir kayma). #8 ise bir **çözünürlük** iyileştirmesi:
soğuk R² 0,166 → 0,174, kimi trafo yukarı kimi aşağı. R²≈0,17'de tahminciye
açıklanamayan %83 hükmettiği için, açıklanan %17'nin içinde yeniden sıralama
yapmak yeni bir nüfusta kare hatayı neredeyse hiç oynatmıyor olabilir.
"""))

cells.append(md(r"""
### 7c. Ve kural bir yüklemeyi göndermeden önce durdurdu

Buraya kadarki her satır bir **ölüm sonrası inceleme**: kural, olan bitene
geriye dönük bakıp doğru çıkıyor. Asıl sınav ise ileriye doğru. Bu, kuralın
bir yüklemeyi *gönderilmeden* durdurduğu ilk vaka ve bu defterin en son
eklenen bulgusu.

Sıradaki yükleme için iki değişiklik kuyrukta duruyordu ve **ikisi de üç şartı
geçiyor diye kayıtlıydı**: `--boundary` (−0,0017) ve soğuk önselin mevsim
ağırlığını 1,0'dan **1,35'e** çıkarmak (−0,0009). λ\*=1,35 şuradan geliyordu:
2025'te devreye alınan trafolar, yerleşik olanlardan **daha sert** rampa
yapıyor (0,838'e karşı 0,619).

Göndermeden önce (c) şartını yeniden koştuk: *gerçek kesimin değeri ölçülen
noktaların arasına düşüyor mu?* Daha önce hiç sorulmamış bir eksen vardı —
**devreye alma partisinin büyüklüğü.** Defterin başka bir yerinde (§3f) bu
eksenin yeni trafo davranışını değiştirdiğini zaten ölçmüştük; mevsim kanalında
kimse bakmamıştı. Baktığımızda:

| yeni trafo kohortu, Tem−May 2025 | rampa | se | n | λ\* |
|---|---|---|---|---|
| parti <10 | 0,979 | 0,148 | 94 | **1,57** |
| parti 10–49 | 0,668 | 0,169 | 16 | **1,07** |
| **parti ≥50** | — | — | **0** | **ölçülemiyor** |

Uygulanacağı nüfus — soğuk **test** trafoları — ise %12,9 / %6,4 / **%80,7**.

**λ\* partinin %0 büyük olduğu yerde kestirilmiş, %80,7 büyük olduğu yere
uygulanacaktı.** Bu bir ara değer değil; ölçülen aralığın tamamen dışında, ve
üstelik etkiyi değiştirdiğini zaten bildiğimiz bir eksende. **#7'nin birebir
aynı yapılandırması.** Değişiklik kuyruktan düşürüldü, λ 1,0'da kaldı.

Üç ayrıntı bunu 0,0009 puanlık bir tasarruftan fazlası yapıyor:

- **Düzeltilmemiş bir ölçüm göndermeyi desteklerdi.** Kısmi ay etkisini
  (May'ta devreye giren bir trafonun Mayıs'ı eksiktir, o da rampanın paydası)
  düzeltmeden önce parti eğilimi **ters** yönde okunuyordu — büyük parti = sert
  rampa — ki bu 1,35'i *yetersiz* düzeltme yapardı. Kararı veren ölçüm, bir
  yanlılık düzeltmesi kadar derinde.
- **n=16 hücresi bir şey kanıtlamıyor ve kanıtlaması da gerekmiyor.** (c)
  şartını ≥50'deki **n=0** tek başına düşürüyor. 10–49'un eklediği tek şey,
  uygulama nüfusuna en yakın ölçülebilir komşunun 1,07 ± 0,17 vermesi — yani
  1,0 ile uyumlu — buna karşılık öneriyi süren 1,57'nin %12,9'luk kuyruktan
  gelmesi.
- **Düzenek, çürüttüğü belgeye karşı önce doğrulandı:** aynı harness yerleşik
  filoyu 0,6245 (kayıtlı: 0,631) ve Oca02–Mar14 kohortunu 0,9336 (kayıtlı:
  0,936) olarak yeniden üretiyor. Sayılarda anlaşıp **sonuçta** ayrılıyoruz.

Gönderilen tek değişiklik `--boundary`: birinci kapıyı geçiyor (kaydırma
sabitleri *tam geçmiş* üzerinde kestirildiği için (c) tanım gereği sağlanıyor),
ikinci kapıda kalıyor (0,7σ). Yani **bedava olduğu için gönderildi, sınama
olduğu için değil** — ve skorun değişmemesini bekledik.

**Değişmedi. −0,0017 bekledik, +0,00002 aldık: 0,008σ.** Bu bölümü buraya kadar
yazdıktan *sonra* gelen sonuç, iki kapının da amacına uygun çalıştığını
gösteriyor:

- Bir *sınama* olsaydı, işaretin ters çıkması `--boundary`'yi çürütürdü. Değil:
  tahminle sonuç en fazla **0,69σ** uzaklıkta, yani +0,00002 −0,0017'yi
  çürütmüyor. Tıpkı #8'in −0,00024'ünün −0,0039'u çürütmemesi gibi.
- Ve tam olarak bu yüzden **çerçeveyi bu sonuca göre güncellemiyoruz.** Bunu
  yüklemeden önce yazdık; sonucu gördükten sonra fikir değiştirmek, bu
  bölümdeki bütün disiplini geçersiz kılardı.

Okunamaz bir yükleme okunamaz bir cevap verdi. **Kural bunu önceden söylemişti**
— ve asıl kazanç, dönen sayıya bakıp yanlış bir ders çıkarmamış olmak.
"""))

cells.append(md(r"""
Aşağıdaki grafik bütün tezi tek karede topluyor. Her satır bir çağrı: çubuk,
**yüklemeden önce yazdığımız** beklenti aralığı; nokta, liderlik tablosunun
verdiği cevap. Şartı düşen iki çağrıda nokta ya **20 kat** dar çıkıyor ya da
**ters işaretli**. Ama asıl ders **son iki satırda**: #8 ve #9 şartların
üçünü de geçiyor ve **ikisinin de büyüklüğü sıfıra çakılıyor** — #8'de −0,0039
bekleyip −0,00024, #9'da −0,0017 bekleyip +0,00002 aldık.

Bu iki satırı doğru okumak önemli. **Hiçbiri bir çürütme değil:** her ikisinde
de tahminle sonuç, eşleştirilmiş gürültünün 1,6σ ve 0,69σ kadar yakınında, yani
bu yüklemeler kendi hipotezlerini sınayacak **çözünürlükte değildi.**
Söyledikleri şey daha dar ve daha sağlam: üç şart bize **işareti** veriyor,
**büyüklüğü değil** — ve bir büyüklük ancak gürültü tabanının 2σ üstündeyse
ölçülebilir. Kırmızı satırlarda kaybettiğimiz şey işaretti; mavi satırlarda
kaybettiğimiz şey yalnızca çözünürlük.
"""))

cells.append(code(r"""
CALLS = [   # (ad, tahmin aralığı, gerçekleşen, üç şart da geçiyor mu)
    ("#5  soğuk yönlendirme paketi",  (-0.090, -0.020), -0.01466, False),
    ("#7  soğuk satırları eğitimden çıkar", (-0.018, -0.007), +0.00858, False),
    ("#6  önseli aktif filoya kur",   (-0.012, -0.005), -0.01080, True),
    ("#8  önselde sıralı guc + tanim_len", (-0.0039, -0.0039), -0.00024, True),
    ("#9  kısmi okuma düzeltmesi",     (-0.0020, -0.0010), +0.00002, True),
]
f, ax = viz.fig(7.8, 3.6)
ax.axvline(0, color=viz.INK_2, lw=1.2, zorder=2)
for i, (nm, (lo, hi), real, ok) in enumerate(CALLS):
    y = len(CALLS) - 1 - i
    c = viz.BLUE if ok else viz.RED
    ax.hlines(y, lo, hi, color=c, lw=7, alpha=0.28, zorder=3)
    if lo == hi:
        ax.plot([lo], [y], marker="|", ms=16, color=c, mew=2.5, zorder=4)
    ax.plot([real], [y], "o", ms=9, color=c, mec="white", mew=1.4, zorder=5)
ax.set_yticks(range(len(CALLS)))
ax.set_yticklabels([c[0] for c in reversed(CALLS)], fontsize=9)
ax.set_xlabel("Δ RMSLE  (negatif = iyileşme)")
ax.set_xlim(-0.095, 0.020)
ax.scatter([], [], s=70, color=viz.BLUE, label="üç şartı da geçiyor")
ax.scatter([], [], s=70, color=viz.RED, label="en az bir şart düşüyor")
ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92,
          bbox_to_anchor=(0.005, 0.62))
viz.title(ax, "Şartlar İŞARETİ veriyor; BÜYÜKLÜĞÜ hiçbiri garanti etmiyor",
          "çubuk = yüklemeden ÖNCE yazılan beklenti · nokta = gerçekleşen")
ax.grid(axis="x", color=viz.GRID, lw=0.8, zorder=0)
ax.set_axisbelow(True)
plt.tight_layout(); plt.show()
"""))

cells.append(md(r"""
## 8. Kısıtlar

Açıkça yazıyoruz, çünkü her biri özel sıralama skoru için gerçek bir risk.

1. **Yaz rampasında eksik tahmin kalmaya devam ediyor** — havaya göre
   düzeltilmiş beklentiye kıyasla **−0,123 log birim** (Tem−May). Kontrolün
   naif hali — 2026 tahminini ham 2025 gerçekleşmeleriyle karşılaştırmak —
   *yanlı*: 2026 Nis–Tem'i 2025'ten hem daha serin hem daha yağışlı geçti ve
   ham farkın +0,088'i doğru davranış. `src/season_check.py` artık ikisini de
   düzeltiyor.

   Bu açığı ayrıştırdık, çünkü iki farklı soru tek sayının içinde saklıydı.
   **Mevsim indeksi düşük ölçekli değil:** dört ayda da bulunan sıcak
   trafolarda `naive_log`'un ima ettiği Tem−May rampası **+0,701**, yani 2025
   gerçekleşmesinin (+0,654) *üstünde*. Model **+0,436** tahmin ediyor. Açığın
   tamamı, modelin sinyali küçültmesinden geliyor ve küçültme ölçülebilir:

   ```
   model_rampa ≈ 0,113 × naive_rampa + 0,356     (trafo başına, n=3.888)
   trafo başına rampa sd:  model 0,249   naif 0,703   2025 gerçek 0,763
   ```

   **Peki bu küçültme yanlış mı? Hayır.** Ocak/Şubat/Mart hem 2025'te hem
   2026'da var, dolayısıyla bir trafonun kendi ay sapmasının yıldan yıla ne
   kadar kaldığı doğrudan ölçülebilir. Yıl içinde trendden arındırdıktan sonra
   (ham korelasyon −0,46'dır, ama bu tamamen büyüyen bir trafonun ortak
   ortalamaya göre iki yılı zorunlu olarak iki yana düşürmesinden gelen bir
   artefakttır):

   | | korelasyon | eğim |
   |---|---|---|
   | trafoya özgü mevsim şekli, 2025 → 2026 | 0,149 | **0,136** |
   | ilçe indeksi | 0,220 | 0,208 |

   Yani geçen yılın kendi ay sapmasının **optimal küçültme katsayısı ~0,14**;
   model 0,113 kullanıyor. Gürültü payı içinde doğru. Bu aynı zamanda α=0,7'lik
   naif karışımının liderlik tablosunda neden 0,023 kaybettirdiğinin daha
   keskin açıklaması: karışım, trafo başına mevsim genliğini tam ağırlıkla geri
   koyuyor, oysa o genlik yıldan yıla ~%86 gürültü.

   Geriye kalan, **toplam** seviyedeki kesme terimi: aylık ortalamaları tam
   düzeltmek ≈0,0026 RMSLE değerinde. Gerçek bir yanlılık, ama soğuk
   başlangıcın bir mertebe altında — bu yüzden bunu artık "en büyük bilinen
   yanlılık" diye sunmuyoruz.
2. **Soğutma tepkisi, önemli olan yapılandırmada doğrulanabilir değil** (§6) ve
   gerçek kesimde trafoların yalnızca **%52,6'sı** için ölçülebiliyor. Toprak
   nemi sürücüsü bu tavanı **%79,7'ye** çıkarıyor (§4b) — kısıtı kaldırmıyor
   ama daraltıyor.
3. **Soğuk başlangıç en büyük hata havuzu olmayı sürdürüyor** — test satırlarının
   %22'si, sıcak satırların kabaca iki katı hatayla. Yönlendirme ve ölü-filo
   düzeltmesinden *sonra* bile toplam kare hatanın **%60-70'i** hiç görülmemiş
   trafolarda: yönlendirdiğimiz önselin kendisi o satırlarda ~1,84 puanlıyor.
   Önselin doğrusal ölçeği neredeyse doğru (gerçeğin önsele regresyon eğimi
   0,906; en iyi küçültme w≈0,80 yalnızca −0,011 kazandırıyor), yani kalan hata
   bir **kalibrasyon** hatası değil. Ama indirgenemez de değil: kâhin seviyeyle
   soğuk RMSLE 1,9136 → **0,3480**, yani soğuk kare hatanın **%96,7'si seviye
   hatası** (§3f). Kalan asıl problem burası ve **daha iyi kalibre edilmiş
   değil, daha iyi bir soğuk tahminci** gerekiyor — ne var ki onu sağlayacak
   bilgi bu dosyada yok: test ettiğimiz her sütun soğuk R²'yi 0,174'te
   bırakıyor.
4. **Tahmin edilmiş değil gözlenmiş hava durumu** (§4). Kurallara uygun ve beyan
   edildi, ama 2026-03-31'de kurulmuş gerçek bir sistemde tahmin verisi olurdu.
5. **Tur sayısını sonunda ölçtük; optimumu hâlâ bilmiyoruz.** 2000 başlangıçta
   bir dış değerlemeydi: eğriler fold ölçeğinde ölçülmüştü (§7b) ve 2000, 31
   yaprakta tablodaki en iyi referansın etkin kapasitesini (`yaprak × tur`)
   koruyordu. Bu gerekçenin **iki ayağı da yıkıldı.** Birincisi, "tam eğitim ~2
   kat satır görüyor, demek ki optimum yukarıda" akıl yürütmesi kayıtlı
   `best_iter` değerleriyle çelişiyor — yaz fold'u 3939–4990'da, ondan *daha
   çok* satırla eğitilen sonbahar fold'u 138–161'de duruyor. Ölçeği değil
   **mevsimi** izliyor. İkincisi, 3000 turu tabloda denedik (#11) ve fark
   **+0,00004** çıktı, yani **0,016σ** — oysa fold eğrisi aynı adım için kışta
   +0,0252 (karışımsız; 0,7 karışımda +0,0148) vaat ediyordu.

   Geriye kalan kısıt bu yüzden şekil değiştirdi ama kaybolmadı: **[2000, 3000]
   bir parantez, bir optimum değil.** Skorun o aralıkta düz olduğunu biliyoruz;
   1400'ün ya da 4500'ün ne yapacağını bilmiyoruz, ve bu konuda fikri olan tek
   araç — fold eğrisi — bu eksende az önce **0,0016×'lık** bir aktarım oranı
   sergiledi. Yani onu bir daha yön göstermek için kullanamayız. Final tarif
   3000 turlu, çünkü özel tablodaki sonuç o yüklemeden (#11) geldi — "daha iyi"
   olduğu için değil.
6. **`agrilite` seçimi fold'lar arası oybirliği değil** (§7). Yaz fold'u lehine,
   kış fold'u aleyhine. Ufkun yaz olması gerekçemiz; mekanizmayı sınayabilen tek
   fold'un oyunu aldık.
7. **Kaydettiğimiz beklentilerin BÜYÜKLÜĞÜ güvenilir değil — yalnızca işareti**
   (§7b, §7c). Üç şartı geçen üç yükleme, üç ayrı oranla aktarıldı: #6 **0,96×**,
   #8 **~16×**, #9'da ise oran hesaplanamıyor bile — −0,0017 bekleyip **+0,00002**
   aldık. Dördüncü bir ölçüm bu yelpazeyi alttan da açtı: #11 (tur sayısı
   2000 → 3000, üç şartın üçünden de düşüyor) fold eğrisinin karışımsız
   **+0,0252**'sine karşılık tabloda **+0,00004** getirdi — **0,0016×**. Dört ölçülmüş aktarım
   oranı **dört büyüklük mertebesine** yayılıyor. Büyüklüğün taşınmadığı
   iddiasının kanıtı budur.

   #6 ile #8 arasındaki farkı açıklayacak hipotezimiz vardı (*yanlılık düzeltmeleri
   büyüklüğünü taşır, düşük R²'de çözünürlük iyileştirmeleri taşımayabilir*) ve
   kendi iki sınamasını kendisi seçmişti: `--boundary` ile `--cold-seas 1,35`.
   Biri (c) şartından düştüğü için gönderilmedi (§7c), diğeri **0,008σ**'lık bir
   cevap döndürdü. Yani hipotez **çürütülmedi; sınanamaz olduğu için rafa
   kaldırıldı** — ve bunu yazarken zaten sınanamazdı, çünkü önerdiği iki sınama
   0,7σ ve 0,35σ'lık hareketlerdi. Diriltmek için ≥2σ değerinde bir yanlılık
   düzeltmesi gerekiyor; o büyüklükteki tek kanal (soğuk seviye, 1,042 → 0,602)
   §3f'de bu dosyanın sütunlarıyla erişilemez olarak fiyatlanıyor.

   Özel sıralama açısından pratik sonucu şu: **bu defterdeki hiçbir sayı bir
   büyüklük tahmini olarak okunmamalı.** #6, #8 ve #9 genel tabloda toplam
   **0,00022 = 0,09σ** içinde — üçü aynı skor. Bir yükleme yalnızca eşleştirilmiş
   gürültünün 2σ'sını (genel tabloda 0,0025, %20'lik bir tabloda 0,0055) aşarsa
   bir şey öğretir; **son dört yüklememiz aşmadı** — genel tablodaki en iyi skorumuz olan #10
   dahil — ve dördünde de bunu göndermeden önce yazdık.

   **Ve bunu en sonunda doğrudan ölçtük.** `feature_fraction=0,7` uyumu gerçekten
   tohuma bağlı kılıyor, ama hiçbir gönderim bunu hesaba katmamıştı: fold
   sayılarının hepsi **iki tohumla** ölçülmüşken tam eğitim **tek tohumla**
   koşuyordu. Aynı tarifi beş farklı tohumla, gerçek kesimde, gerçek test
   çerçevesinde koştuk (hedef gerekmiyor):

   | | |
   |---|---|
   | satır başına tohumlar arası sd, **sıcak** satırlar | **0,0701** |
   | aynısı, **soğuk** satırlar | **tam olarak 0** (önsele yönlendiriliyorlar) |
   | iki tek-tohumlu gönderim arasındaki fark (sıcak, RMS) | **0,0991 log birimi** |
   | beş tohumu ortalamanın **ölçülen** tablo değeri (#10) | **−0,00220** |

   Soğuk satırdaki tam sıfır, varsayılan değil **ölçülen** bir sonuç: `COLD_PRIOR
   = 0,0` o satırları modele hiç uğratmıyor. Asıl sonuç ise şu: iki gönderim
   sıcak hatanın **%15'i** kadar ayrışıyor, ama bu skora **karesel** girdiği için
   beş tohumu ortalamak tabloda **−0,00220** ediyor — **yani ayırmaya
   çalıştığımız üç yüklemenin arasındaki toplam farkın 10 katı.** Üç tarif
   birbirinin gürültüsünde değil; **tek bir tarifin iki kez koşulmasının**
   gürültüsünün içindeler. Skorun bittiğini söylerken kastettiğimiz tam olarak
   bu — ve gönderilen model artık **beş tohumun log-uzayı ortalaması** (#10,
   **1,03992**, genel tablodaki en iyi skor; özel tablodaki **1,03576** aynı
   ortalamanın 3000 turlu hâlinden, #11'den geldi).

   **Ama bunu bir sınama olarak sunmuyoruz, ve bu ayrım önemli.** Yükleme
   öncesinde −0,0015 bekledik, −0,00220 aldık; bu genel tablodaki en iyi skorumuz olsa da
   eşleştirilmiş gürültünün yalnızca **1,76σ'sı** — kendi koyduğumuz 2σ
   okunabilirlik eşiğinin **altında**. Üstelik gerçekleşen kazancın ima ettiği
   σ (0,0858), ölçtüğümüz σ'nın beş tohumluk örnekleme bandının (0,045–0,095)
   **içinde**: yani beklentiyi aşması yeni bir mekanizma değil, beş tohumla
   ölçülen bir standart sapmanın kendi belirsizliği. Bu yüzden §7b'deki sicili
   **8/8'de bırakıyoruz**; önceden "sınama değildir" diye kaydedilmiş bir
   yüklemeyi sonuç iyi geldi diye başarı hanesine yazmak, bu çerçevenin
   engellemek için var olduğu şeyin ta kendisi olurdu. İşareti zaten mekanizma
   garanti ediyordu: ortalama almak beklenen kare hatayı **yükseltemez**.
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
      f"imports repo src/ directly, modules: {', '.join(_mods)}")
