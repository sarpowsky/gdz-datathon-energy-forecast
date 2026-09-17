# GDZ Elektrik — Trafo Bazlı Günlük Tüketim Tahmini
## Jüri Final Sunumu · 2026-09-02 · online

> **Bu dosya nedir.** Slayt slayt sunum iskeleti + konuşma metni. Her slaytta
> **[EKRAN]** = slayta konacak içerik, **[SÖZ]** = konuşulacak metin,
> **[⏱]** = hedef süre. Toplam çekirdek **13,0 dk**, `[+]` dahil **15,5 dk**;
> `[+]` işaretli slaytlar soru gelirse veya süre uzunsa açılacak yedeklerdir.
>
> **Kaynak defter:** `notebooks/submission/01-gdz-forecast.ipynb` (39 hücre,
> Türkçe). Jüri bu defteri okumuş olacak — sunum defterle **çelişmemeli**;
> aşağıdaki her sayı defterdeki karşılığıyla birebir aynıdır ve yanına
> defterdeki bölüm numarası yazılmıştır.
>
> **AÇIK SORU (Sarp'a):** sunum süresi ve slayt sınırı henüz bilinmiyor.
> İskelet ~13 dk'ya kurulu; 8 dk'ya inmek gerekirse **S5, S9, S11** düşer
> (−2,5 dk) ve S10 kısaltılır, 15+ dk varsa `[+]` slaytları girer. Çekirdek
> anlatı ikisinde de bozulmaz.

---

## S0 — Kapak · [⏱ 0:15]

**[EKRAN]**
- GDZ Elektrik & ADM Elektrik × Coderspace — Grid Up Datathon
- Trafo bazlı günlük tüketim tahmini · 2026-04-01 → 2026-07-31
- Takım / isim · Kaggle: **RMSLE 1,03992**

**[SÖZ]** Merhaba. 122 günlük, tamamen kör bir ufuk için 7.036 trafonun günlük
tüketimini tahmin ettik. On iki dakikada size üç şey anlatacağım: problemi ne
belirledi, şebekeniz hakkında ne öğrendik, ve hangi sayılarımıza güvenilir —
sonuncusuna en çok vakit ayıracağım, çünkü asıl sonucumuz o.

---

## S1 — Problem tek slaytta · [⏱ 0:45]

**[EKRAN]**

| | |
|---|---|
| Hedef | `tuketim`, trafo (`tanim`) × gün |
| Ufuk | **2026-04-01 → 2026-07-31 = 122 gün** |
| Geçmiş | 2025-01-01 → 2026-03-31 (15 ay) |
| Test | 7.036 trafo · 714.688 satır |
| Metrik | **RMSLE** (düşük iyi, negatifler 0) |
| Sonuç | **1,03992** · 11 yükleme · 3.537.347 eğitim satırı · 165 öznitelik (77'si dış kaynaklı) |

**[SÖZ]** Hedef **beş büyüklük mertebesine** yayılıyor; trafo gücü de 50'den
35.800'e uzanıyor — küçük bir köy trafosuyla bir sanayi trafosu aynı tabloda.
Ufuk 122 gün ve **kör**: içine hiç gerçekleşme girmiyor. Bu iki cümle çözümün
geri kalanını neredeyse tamamen belirledi.

---

## S2 — Modeli metrik seçti · [⏱ 0:45] · *defter §1*

**[EKRAN]**
- RMSLE = √( ort( (log(1+tahmin) − log(1+gerçek))² ) )
- **RMSLE, `log1p(y)` üzerinde alınmış RMSE'nin ta kendisidir**
- ⇒ LightGBM, `log1p(tuketim)` üzerinde **L2** amacıyla → metriği *doğrudan*
  optimize eder. Vekil kayıp yok, metriğe özel son işlem yok.
- Tahminde tek adım: `expm1` + 0'da kırpma
- Trafo başına korelasyon: **log uzayında 0,86 · ham uzayda 0,30**

**[SÖZ]** Bu bir tercih değil, bir özdeşlik. Metriğin kendisi log uzayında bir
L2 olduğu için modeli log uzayında L2 ile eğitmek yarışma metriğini yaklaşık
olarak değil bizzat optimize ediyor. Düzenleyiciler metriği kendi ifadeleriyle
*"100 kWh'lik bir trafoda 2 kat hata ile 1M kWh'lik bir trafoda 2 kat hata aynı
cezayı alsın"* diye seçmiş; biz de modeli aynı teraziye kurduk.

---

## S3 — Her şeyi belirleyen kısıt — ve yaptığımız hata · [⏱ 1:30] · *defter §2*

**[EKRAN]**

**122 kör gün ⇒ gecikmeli öznitelik yok.** `lag1`, `lag7`, ufkun içinde biten
hareketli ortalamalar — hepsi elendi. Test anında gecikmesi alınacak değer yok.

Daha sinsi versiyonunu **biz yaptık**:

| | RMSLE |
|---|---|
| sızıntılı model — eğitimde her gösterge "çalışıyor" diyordu | **2,19** |
| naif mevsimsel temel model — *hiçbir şey yapmamak* | **1,04** |

> Öznitelikleri tek bir kesimde üretip o kesimden **önceki** satırlarla
> eğitmek, trafonun kendi geleceğinin kendi ortalamasını beslemesine izin verir.

**Çözüm yama değil, yapısal:** `src/samples.py` — her kayan başlangıç için
öznitelikler *t*'de donmuş, hedefler *(t, t+122]*'den. 12 kesim üst üste
yığılıyor; her eğitim satırı gerçek ufkun sunacağı matrisin **aynısını** görüyor.

**[SÖZ]** Bunu gömmüyoruz çünkü en pahalı dersimiz. Sızıntı, eğitimde mükemmel
görünen ve sahada hiçbir şey yapmamaktan **iki kat kötü** puan alan bir model
üretti. Buradaki asıl nokta şu: sızıntıyı bir öznitelik denetimiyle değil,
eğitim kümesinin **inşa biçimini** değiştirerek kapattık. Örnek üreticisi her
satırı kendi kesiminde donduruyor, dolayısıyla sızıntı yeniden ortaya çıkmak
için mimarinin değişmesi gerekiyor — bir gözden kaçma yetmiyor.

---

## S4 — Soğuk başlangıç: hatanın büyük bloğu · [⏱ 1:30] · *defter §3*

**[EKRAN]**
- Test trafolarının **%29'u** eğitimde **hiç görülmemiş** → test satırlarının
  **%22,16'sı** (158.369 satır)
- Bu satırlarda geçmişe dayalı hiçbir öznitelik tanımlı değil
- **`tanim` önekleri dağıtım hiyerarşisini taşıyor** — elimizdeki en güçlü sinyal
- Çözüm: **ebeveyne çapalı (iç içe) ampirik-Bayes daraltma** — `tanim_p6` →
  `p5` → … → genel; sığ gruplar sert büzülür
- Önsel yalnızca **kesimde hâlâ ölçüm gönderen** trafolar üzerinden kurulur
  (ölü filo düzeltmesi, `PRIOR_ACTIVE_DAYS = 91`): **1,05316 → 1,04236**, yani
  **−0,01080** — tablodaki en büyük **tek adımlık** kazanç (yükleme #6)
- Sıralı `guc` + `tanim_len` katmanı: **−0,0100 soğuk, 5/5 kesim**

**[SÖZ]** Test trafolarının neredeyse üçte biri eğitim setinde yok. Bunlar için
tek bildiğimiz kimlik ve güç. `tanim` öneklerinin dağıtım merkezi hiyerarşisini
taşıdığını fark edince iç içe bir ampirik-Bayes önsel kurduk: trafo kendi p6
grubuna, o grup ebeveynine çapalanıyor, veri azaldıkça büzülme sertleşiyor.

Buradaki **en öğretici** ayrıntı şu: önseli önce bütün geçmiş üzerinden
kurmuştuk. Oysa filonun bir kısmı ölmüş — kesimde artık ölçüm göndermiyor — ve
onların seviyeleri önseli aşağı çekiyordu. Önseli yalnızca *hâlâ aktif* filo
üzerinden kurmak tablodaki en büyük tek kazancımız oldu.

---

## S5 — `[+]` Ve `guc` kategorik değil, **sıralı** · [⏱ 0:45] · *defter §3f*

**[EKRAN]**

| eklenen katman | Δ soğuk RMSLE | kazandığı kesim |
|---|---|---|
| **sıralı `guc` + `tanim_len`** | **−0,0100** | **5/5** |
| + devreye alma ayı | −0,0034 | 4/5 |
| + `ilce` (düz) | +0,0049 | 1/5 |
| + parti-boyu kovası | **+0,0207** | **0/5** |

**[SÖZ]** `guc` 50'den 35.800'e uzanan fiziksel bir büyüklük. Kategorik katman
her dereceyi küresel ortalamaya çekip **sıralamayı yok ediyor**: testte hiç
görülmemiş tek derece, 30930, komşusu 32250 yerine genel önsele düşüyor.
`log1p(guc)` üzerinde doğrusal bir uyum ekseni koruyor.

Ve ayakta duran hipotezimiz **çürüdü**: 2026-05-11'de 1.326 trafo birlikte
devreye alınıyor, bir "parti" olmalı diye düşündük. Beş kesimin **sıfırında**
kazanıyor. O trafolar bir *tarih* paylaşıyor, bir *seviye* değil.

---

## S6 — Şebekeniz hakkında: rampayı klima değil **sulama** sürüyor · [⏱ 1:45] · *defter §4b*

**[EKRAN]**
- Nis→Tem rampası gerçek ve büyük. Sebebi ne?
- İlçe bazında ölçtük — rampa büyüklüğünün korelasyonu:
  - **kuraklık tepkisi: −0,45**
  - soğutma tepkisi: **+0,15**
- En dik rampa: **Küçük Menderes** ve **Gediz** sulama ovaları
- En düz rampa: **sahil-kentsel İzmir**
- Klima hikâyesi tam **tersini** söylerdi
- ⇒ Sürücü olarak **kök bölgesi toprak nemi** eklendi (Open-Meteo ERA5,
  47 ilçe merkezi, kaynakçada beyan edildi)

**[SÖZ]** Bu, jüriye getirdiğimiz operasyonel bulgu. Ege'de yaz tüketim
rampasının sebebi klima değil, sulama pompası. Bunu ilçe bazında ölçtük:
rampanın büyüklüğü kuraklık tepkisiyle **negatif 0,45** korelasyonlu, soğutma
tepkisiyle yalnızca artı 0,15. Sıralamaya bakınca da aynı şey görünüyor — en
dik rampalar Küçük Menderes ve Gediz ovalarında, en düzler sahil-kentsel
İzmir'de. Eğer sürücü klima olsaydı sıralama **tam tersi** olurdu.

Bunun sizin için modelden bağımsız bir sonucu var: yaz tepe yükünüz büyük
ölçüde bir **tarımsal sulama** yükü, dolayısıyla hava sıcaklığından çok yağış
rejimine ve sulama takvimine bağlı. Ve bu, filoyu en az iki tüketim rejimine
ayırıyor — sulayan ve sulamayan.

---

## S7 — Hatanın **%42'si**, satırların **%4'ünde** · [⏱ 1:15] · *defterde yok — bu oturumda ölçüldü*

**[EKRAN]**

Hatayı gerçekleşen değerin **büyüklüğüne** göre ayırdık — üç hafta boyunca
bizim de bakmadığımız kırılım:

| gerçekleşen | satır payı | **kare hata payı** |
|---|---|---|
| **= 0** | **%4,1** | **%41,9** |
| 1–10 | %1,0 | %2,4 |
| 10–100 | %9,0 | %6,2 |
| 100–1k | %35,0 | %14,5 |
| 1k–10k | %49,5 | %28,5 |
| > 10k | %1,4 | %6,4 |

- Soğuk satırlarda: zaten sıfır olanlar satırların %6,5'i, **soğuk kare
  hatanın %68,4'ü**
- RMSLE burada acımasız: gerçek **0**'ı tipik soğuk seviyeden (6,4 log birim)
  tahmin etmenin **kare hatası ~41**; 100.000'i 200.000 tahmin etmenin **0,48**.
  İki kat hata ile bir ölü trafo arasında **85 kat** fark var.

**[SÖZ]** Bu, kayıttaki en yararlı çerçeveleme ve bu hafta ölçtük. Hatamızın
%42'si, gerçekleşen değeri **tam olarak sıfır** olan satırlarda — ki onlar tüm
satırların %4'ü. Yani "soğuk trafo seviye hatası" dediğimiz şey büyük ölçüde
**"hangi trafo sıfır okuyor"** sorusu; ikisi ayrı problem değil.

Ve hemen ekleyeyim, çünkü akla gelen ilk hamle işe yaramıyor: sıfır olma
oranını ayrı modelleyip iki parçalı bir tahminci kurmayı denedik. Sıfır oranı
ile ortalama log seviye arasındaki korelasyon **−0,809** — bunlar iki değişken
değil, tek değişken. Örneklem dışı R² 0,157, soğuk seviye tavanımız olan
0,174'e karşı. **Aynı sinyal.** Önsel `p6` üzerinden onu zaten harcıyor.

> **Not (Sarp):** bu tablo defterde **yok**. Defter §3f'e eklenmesi öneriliyor
> ama hücre sayısı artışı senin onayını bekliyor — sunumda kullanmak için
> deftere eklenmesi *gerekmiyor*, ölçüm `models/_an/q22`–`q23` ile üretilebilir.

---

## S8 — Sızıntı disiplini: bir denetim, her yüklemede koşuyor · [⏱ 0:45] · *defter §5*

**[EKRAN]**
- `src/check_leakage.py` — **13 test, 6 grup**, her yüklemeden önce koşuyor
- Grup 6: **satır varlığı bir girdidir** (test çerçevesinin hangi günü içerdiği
  meşru bilgi; hedefi okumak değil)
- Kural: `w_*` / `c_*` dış sütunlar **yalnızca (ilçe, tarih)** fonksiyonu olmak
  zorunda — hedefe asla dokunamaz
- Hava *tepki katsayısı* hedefi okur ⇒ `weather.py`'de değil,
  `features.meter_features()` içinde, **kesimin arkasında**

**[SÖZ]** Sızıntı bizde bir yorum satırı değil, koşan bir denetim. On üç test,
altı grup, her yüklemeden önce. En ince ayrım şu: bir trafonun hava
*duyarlılığı* hedefe bakılarak hesaplanır, dolayısıyla o bir dış veri sütunu
değildir ve kesimin arkasında kalmak zorundadır. Denetim bunu mekanik olarak
kontrol ediyor.

---

## S9 — `[+]` Doğrulama ve bize söyleyemedikleri · [⏱ 1:00] · *defter §6, §6b*

**[EKRAN]**
- **Hiçbir fold gerçek kesimin bileşimini yeniden üretemiyor**: "2025 yazını
  içeren ≥1 yıl geçmiş + Nis–Tem hedef penceresi" ikinci bir yıl olmadan
  kurulamaz. Boşluk **yapısal** — örtmek yerine yazdık.
- Düzeneği yeniden kursak (defter §6b):
  1. Eşit oy yerine **ağırlıklı** fold toplamı (naifin kendi-ay kapsamasına
     göre) — α=0,7 hatası tam olarak bunun bedeliydi
  2. Kesimleri takvime göre değil **mekanizma değişkenine göre** seç, gerçek
     kesimi *kuşatacak* biçimde
  3. **Durdurma kuralını kapı yap:** erken durdurmayı süren satırlar,
     puanladığın satırlara eşit mi?

**[SÖZ]** Üçüncüsü somut bir kusurdu ve bulduk: doğrulama kümemiz, tahminlerini
zaten attığımız soğuk satırları içeriyordu, iki fold'u tur sayısının %8–13'ünde
kesiyordu ve bu defterdeki **bütün** sıcak sayıları kötümser yapmıştı. Tek
satırlık bir onaylama, üç fold'un ikisinde 0,035–0,076 RMSLE değerinde.

---

## S10 — Asıl sonuç: hangi kanıt liderlik tablosuna aktarılır · [⏱ 2:45] · *defter §7b, §7c*

**[EKRAN]**

**İki kez, iyi kurulmuş bir çapraz doğrulama bizi yanlış yöne gönderdi:**

| | fold ne dedi | tablo ne verdi |
|---|---|---|
| α=0,7 naif karışım | 3 fold'un 2'si onayladı | **+0,023** |
| soğuk satırları eğitimden çıkar | −0,007 … −0,018 vaat etti | **+0,0086** |

**Bunun üzerine üç şartlık bir sınıflandırma kuralı yazdık:**

> **(a)** kanıt bir *fold skoru farkı* değil, **modelden bağımsız** olmalı ·
> **(b)** mekanizma **gerçek kesimde** ölçülebilmeli ·
> **(c)** gerçek kesim, ölçülen noktaların **arasına düşmeli** (ekstrapolasyon değil)

**Sicil: 8 çağrının 8'i doğru** — 6 "tutmaz" / 2 "tutar", 7'si geriye dönük,
**biri (#7) yüklemeden önce**. Artı **bir yüklemeyi göndermeden durdurdu**
(`--cold-seas 1,35`, (c) düştü: λ %0 büyük-parti üzerinde uyduruldu, **%80,7**
büyük-parti üzerine uygulanacaktı).

**Ve kuralın kendi sınırını da ölçtük:** üç şartı geçmek **yalnızca işareti**
verir, büyüklüğü değil — aktarım oranları #6'da 0,96× · #8'de ~16× · #9'da
hesaplanamıyor.

**Son olarak kendi hassasiyet tabanımızı ölçtük** (bu oturumda, `q25`): aynı
tarifi yalnızca **tohum** (seed) değiştirerek beş kez koştuk.

| | |
|---|---|
| iki tek-tohumlu gönderim arasındaki fark (sıcak satır, RMS) | **0,0991 log birimi** |
| soğuk satırlarda tohum değişkenliği | **tam olarak 0** (önsele yönlendiriliyor) |
| beş tohumu ortalamanın **ölçülen** tablo değeri (#10) | **−0,00220** |
| #6 → #8 → #9 arasındaki **toplam** fark | 0,00022 |
| tur sayısını **1,5 katına** çıkarmanın tablo değeri (#11) | **0,00004** |

⇒ **Tek bir tarifin kendi tohum gürültüsü, ayırt etmeye çalıştığımız üç
yüklemenin arasındaki farkın 10 katı.** Önce ölçtük (−0,0015 bekledik), sonra
gönderdik ve **1,03992** aldık — ama bu bile hâlâ okunabilirlik eşiğinin
altında (1,76σ), o yüzden bunu bir *sınama* olarak sunmuyoruz.

**[SÖZ]** Bu, çözümün en aktarılabilir parçası ve sizin işinizde de doğrudan
karşılığı var. İki kez, düzgün kurulmuş bir çapraz doğrulama bizi yanlış yöne
gönderdi — ve ikisinde de fold'lar oybirliğine yakındı. Bunun üzerine soruyu
değiştirdik: "fold ne diyor" değil, **"bu kanıt gerçek kesime aktarılır mı"**.

Üç şart. Kanıt modelden bağımsız olacak; mekanizma gerçek kesimde
ölçülebilecek; ve gerçek kesim, ölçtüğümüz noktaların **arasına** düşecek —
dışına değil.

Kayıttaki sekiz çağrının sekizini de doğru ayırdı. Yedisi geriye dönük, biri
yüklemeden önce yazıldı. Ve bir kere de bizi durdurdu: göndermek üzere
olduğumuz bir düzeltmenin katsayısı, hiç büyük parti içermeyen bir kohorttan
uydurulmuştu ve uygulanacağı nüfusun **%80,7'si** büyük partiydi. (c) şartı
düştü, göndermedik.

Son olarak kuralın kendi sınırını da söyleyelim, çünkü bu bir sonuç: şartları
geçmek size **işareti** verir, **büyüklüğü vermez**. Üç yüklememiz üç ayrı oranla
aktarıldı. Bu yüzden bu defterdeki hiçbir sayıyı büyüklük tahmini olarak
sunmuyoruz.

Ve bunu somutlaştıran son bir ölçüm: aynı tarifi yalnızca tohumu değiştirerek
beş kez koştuk. İki tek-tohumlu gönderim sıcak satırlarda **0,0991 log birimi**
farkla ayrılıyor — sıcak hatanın %15'i. Kulağa çok geliyor, ama skora
**karesel** giriyor. Beş tohumu ortalamayı gönderdik: tabloda **−0,00220**,
yani **1,03992**. Kıyaslayın: son üç yüklememizin arasındaki toplam fark
0,00022. **Tek bir tarifin kendi tohum gürültüsü, aylardır ayırmaya
çalıştığımız üç yüklemenin arasındaki farkın on katı.**

Ve dürüst olalım: bu bizim en iyi skorumuz olsa da **hâlâ okunabilirlik
eşiğimizin altında** — eşleştirilmiş gürültünün 1,76σ'sı, 2σ'nın altı. Yani
bunu bir *sınama* olarak sunmuyoruz; işareti mekanizma garanti ediyordu
(ortalama alma beklenen kare hatayı yükseltemez), büyüklüğü ise hâlâ
okunamıyor. Skorun bittiğini söylerken kastettiğimiz tam olarak bu.

Son bir örnek: modelin kapasitesini **yüzde elli** artırdık — tur sayısı 2000'den
3000'e. Fold eğrisi 0,025'lik bir hareket vaat ediyordu; tabloda gerçekleşen
**0,00004** oldu. Tohum piyangomuz, en büyük hiperparametre değişikliğimizden
**elli kat** gürültülü.

---

## S11 — `[+]` Dürüstlük: tarımsal blok puan olarak **nötr** · [⏱ 0:45] · *defter §7*

**[EKRAN]**

Soğuk yönlendirme açıkken A/B (yani blok yalnız sıcak trafolarda ölçülüyor):

| fold | `agrilite` | `noagri` |
|---|---|---|
| `aug_sep_2025` (yaz) | **0,7087** | 0,7165 |
| `dec_mar_2026` (kış) | 0,9856 | **0,9803** |
| toplam | **2,9162** | 2,9171 |
| yalnız sıcak toplam | 2,3334 | **2,3317** |

**İki özet ters işaretli.** Gürültü tabanımız: aynı yapılandırma yalnızca sütun
sırası değişince soğuk RMSLE 1,9058 ↔ 1,9508.

**[SÖZ]** Tarımsal bloğu tutuyoruz ama **puan kazancı iddia etmiyoruz**. İki
özet ters işaretli ve farkların hepsi gürültü tabanımızın altında. Gerekçemiz
mekanizma: işaret deseni iki bağımsız koşumda da yazı kazanıp kışı kaybediyor —
Aralık'ta sulama pompası çalışmaz. Ölçüm desteklemediği hâlde kazanç iddia
etmemeyi tercih ediyoruz.

---

## S12 — Kısıtlar · [⏱ 1:00] · *defter §8*

**[EKRAN]**
1. **Yaz rampasında eksik tahmin** — havaya göre düzeltilmiş beklentiye kıyasla
   **−0,123 log birim**. Ama küçültme **yanlış değil**: trafoya özgü mevsim
   şeklinin yıldan yıla optimal küçültme katsayısı **~0,14**, model **0,113**
   kullanıyor. Gürültü payı içinde doğru.
2. **Soğuk başlangıç en büyük hata havuzu olmayı sürdürüyor** — toplam kare
   hatanın **%60–70'i** (fold'lardan ölçülmüş), liderlik tablosundan geri
   çözülünce **%69–74** (*ölçüm değil, geri çözüm* — defter §3f bunu böyle
   etiketliyor). O havuzun içinde **%96,7'si seviye hatası**: kâhin seviyeyle
   soğuk 1,91 → **0,35**, tablo 1,042 → **0,602**. Denediğimiz **her** sütun
   soğuk R²'yi **0,174'te** bırakıyor.
3. **Gözlenmiş hava durumu, tahmin edilmiş değil** — kurallara uygun ve beyan
   edildi, ama gerçek bir sistemde tahmin verisi olurdu.
4. **Tur sayısı artık ölçüldü, ama optimumu bilmiyoruz** — 3000 turu gönderdik
   (#11) ve tablo 2000'den **0,00004** ayırdı. `[2000, 3000]` bir *parantez*,
   optimum değil; ve bu eksende fikri olan tek araç (fold eğrisi) 0,0016×
   aktarım oranı sergiledi, yani dışarısı için yön veremez.
5. **`agrilite` seçimi fold'lar arası oybirliği değil** (S11).

**[SÖZ]** Beşini de açıkça yazıyoruz çünkü her biri özel sıralama için gerçek
bir risk. En önemlisi ikincisi: kalan hatanın büyük bloğu soğuk trafo seviye
hatası, ve onu **kullanılmamış bir sütun** kapatmıyor — denediğimiz altı
sütun ailesinin hepsi R²'yi 0,17'de bırakıyor. Ödül devasa: mükemmel soğuk
seviye tablomuzu 1,042'den 0,602'ye taşırdı. Bilgi dosyada yok.

---

## S13 — Kapanış: sizden istediğimiz tek sütun · [⏱ 0:45] · *defter §6b-4*

**[EKRAN]**

**Ölçtük, sonra da bunun neden ölçülemediğini ölçtük:**
- Soğuk seviye ödülü: tabloda **1,042 → 0,602**
- Dosyadaki sütunlar trafonun **dağıtım hiyerarşisindeki yerini** anlatıyor —
  **ne beslediğini** değil
- §4b bulgusu tam burada işe yarıyor: filo en az **iki tüketim rejimine**
  ayrılıyor (sulama / değil) ve hiç geçmişi olmayan bir trafonun hangisinde
  olduğunu işaretleyen **tek bir sütun yok**
- Dış veriyle de kapanmıyor: her açık kaynak **(ilçe, tarih)** anahtarlı;
  5.344 trafonun yalnızca **6'sı** insan-okunur ada sahip

> ### İstediğimiz: **abone sınıfı / tarife tipi ya da bağlı yük**
> Ölçülmüş değil, mekanizmadan türetilmiş bir hipotez — ama **test edilebilir**
> ve ödülün büyüklüğü onu listedeki her şeyden değerli kılıyor.

**[SÖZ]** Kapatırken tek bir istekle bitireyim. Kalan hatanın büyük bloğunu
kapatacak bilgi bu veri setinde yok ve dışarıdan da gelmiyor — çünkü her açık
kaynak ilçe-tarih anahtarlı, oysa problem **trafo başına**. Beş bin üç yüz
kırk dört trafonun yalnızca altısının okunabilir bir adı var.

Sulama bulgusu bize hangi sütunu isteyeceğimizi söylüyor: filo en az iki
rejime ayrılıyor ve yeni bir trafonun hangisinde olduğunu işaretleyen hiçbir
alan yok. **Abone sınıfı, tarife tipi ya da bağlı yük.** Bir sonraki veri
turunda bu tek sütun, bizim üç haftada denediğimiz her modelleme fikrinden
daha değerli olurdu. Teşekkürler.

---

# EK — Soru geldiğinde

**"Neden LightGBM, neden derin öğrenme değil?"**
165 sütunlu, ağırlıklı kategorik, 3,5 milyon satırlık bir tablo; gradyan
artırma bu rejimde referans. Asıl kısıt model ailesi değil, **bilgi**: soğuk
R² her sütun ailesinde 0,174'te duruyor — mimari değiştirmek o tavanı
oynatmaz.

**"Neden lag kullanmadınız?"**
Ufuk 122 gün ve kör. Test anında gecikmesi alınacak bir değer **yok**.
Geriye dönük testte muhteşem görünürler, sahada tanımsızdırlar.

**"Fold skorunuz neden tablodan farklı?"**
Farklı olması gerekiyor ve farkın kendisini ölçtük (S10). Fold'lar iyimser;
dört yüklememizin aktarım oranı **0,0016× ile 16×** arasında, yani dört
büyüklük mertebesine yayılıyor. Bu yüzden fold farkına değil, üç şarta göre
karar veriyoruz.

**"Dış veri kullanmak serbest miydi?"**
Evet — kaynakça bölümünde beyan şartıyla. `docs/EXTERNAL-DATA.md` tam listedir:
Open-Meteo ERA5 (47 ilçe merkezi, hava + kök bölgesi toprak nemi) ve Türkiye
resmî çalışma takvimi. Her ikisi de **yalnızca (ilçe, tarih)** fonksiyonu ve
`check_leakage.py` bunu mekanik olarak doğruluyor.

**"Sıfır okuyan trafoları ayrı sınıflandırsanız?"**
Denedik (S7). Sıfır oranı ile seviye korelasyonu −0,809 — tek değişken.
Örneklem dışı R² 0,157, seviye tavanı 0,174. Aynı sinyal, iki isim.

**"Devreye alınan trafolarda bir ısınma rampası yok mu?"**
Ölçtük, yok. Aynı ilçenin yerleşik trafolarına karşı gün 1'den sonra sıfır
(8–14. günlerde −0,008); sıfır okuma olasılığı da gün 0'dan gün 61+'ya kadar
~0,05'te düz. Gerçek olan tek şey **gün 0'daki kısmi okuma** (−0,656). Onun
için bir düzeltme yazdık, **yükleme #9 olarak gönderdik** ve tabloda
**+0,00002** getirdi — yani ölçülebilir bir etkisi yok. Bu yüzden birincil
adayımız (#10) o düzeltmeyi **kapalı** tutuyor: ölçüm desteklemediği bir
karmaşıklığı taşımıyoruz.

---

# SUNUM ÖNCESİ KONTROL LİSTESİ

- [ ] **Kaggle finalleri seçildi mi?** Aday: **#10** (1,03992); iki slot varsa
      **#10 + #11**. #11 kasten #8 değil: #10, #8'in tohum ortalaması olduğu
      için #8'i beklenen değerde **domine ediyor**, dolayısıyla ikinci slotu
      #8'e vermek onu boşa harcamak olurdu. #11 gerçekten *farklı* bir tarif
      (1,5 kat kapasite) ve 0,016σ içinde aynı skoru alıyor.
      (Karar verilmiş, Kaggle'da **uygulanmamış**. `docs/LEDGER.md`.)
- [ ] Sunum süresi ve slayt sınırı teyit edildi mi? (S5/S9/S11 düşer/girer)
- [ ] Defter son hâliyle koşuyor mu — `models/_an/run_nb_jury.py` **14/14**
- [ ] Ekran paylaşımında defterin **§4b** ve **§7b** hücreleri açık dursun —
      soru gelirse oradan gösterilecek
- [ ] Sayı tutarlılığı: sunumdaki her rakam defterdeki karşılığıyla aynı
