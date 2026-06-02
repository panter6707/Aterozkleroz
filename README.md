# Ateroskleroz Yolak Olasılığı Simülatörü

Bu depo, Tkinter arayüzü ve NumPy hesaplaması kullanan basit ve genişletilebilir bir ateroskleroz olasılığı simülatörü içerir; damar geometrisi, damar tabakaları, tabakalar arası kan girişi ve kan akış hızını da görselleştirir.

> **Uyarı:** Bu uygulama eğitim/prototip amaçlıdır. Varsayılan ağırlıklar, damar ölçüsü katsayıları, tabaka hasarı katsayıları ve akış katsayıları klinik olarak doğrulanmış tanı veya tedavi katsayıları değildir.

## Çalıştırma

```bash
python athero_pathway_app.py
```

NumPy kurulu değilse:

```bash
python -m pip install numpy
```

## Kullanım

1. Her hücre yolağı için anlaşılır bir **değer + birim** girin. Varsayılan yolaklar **0-100 % aktivasyon** kabul eder; özel yolakta `pg/mL`, `kopya`, `adet` gibi birim ve referans/maksimum değer tanımlayabilirsiniz.
2. **Damar dış çapı (mm)** ve **damar duvar kalınlığı / plak kalınlığı (mm)** alanlarını doldurun.
3. **İntima, media ve adventisya** tabaka kalınlıklarını mm olarak girin.
4. Her tabaka için **hasar değerini 0-10** aralığında girin.
5. Tabakalar arasına kan girmesi varsa **kan derinliği (mm)** ve **kan uzunluğu (mm)** değerlerini girin; yoksa 0 bırakın.
6. **Başlangıç kan akış hızı (cm/sn)** alanına damar daralmadan önceki tahmini akış hızını girin.
7. **Olasılığı Hesapla** düğmesine basın.
8. Uygulama NumPy ile yolak değerlerini kendi referans/maksimum değerlerine göre normalize eder; yolak skorunu, damar geometrisi skorunu, tabaka hasarı/kan girişi skorunu ve akış/hemodinami skorunu birleştirir, lojistik fonksiyonla 0-100 arası yüzde olasılık üretir.
9. Sağ panelde olasılığı renkli risk çubuğu olarak; damar kesitini, damar tabakalarını, tabaka arası kanı ve ateroskleroz öncesi/sonrası kan akışını görsel olarak inceleyebilirsiniz.
10. **Görselleri Dosyaya Kaydet** düğmesi risk çubuğu, damar kesiti, tabaka görünümü ve akış görünümünü `generated_visuals/` klasörüne PostScript (`.ps`) dosyaları olarak kaydeder.
11. Sağ panelde kendi yolağınızı, ağırlığını, varsayılan değerini, birimini ve referans/maksimum değerini ekleyebilirsiniz.

Pozitif ağırlıklar olasılığı artırır; negatif ağırlıklar olasılığı azaltır. Eklenen özel yolaklar `custom_pathways.json` dosyasına kaydedilir. Referans/maksimum değer, o yolaktaki girilen değerin model içinde 0-1 aralığına çevrilmesi için kullanılır; örneğin 40 pg/mL değeri ve 100 pg/mL referansı modelde 0.40 aktivasyon gibi değerlendirilir.

## Damar görselleştirmesi

Damar görselinde turuncu alan damar duvarını, sarı alan plak/kalınlaşmayı, mavi alan ise lümeni temsil eder. Duvar/plak kalınlığı arttıkça tahmini lümen çapı küçülür, alan daralması yüzdesi ve modeldeki damar geometrisi katkısı artar.

## Damar tabakaları ve tabaka arası kan

Tabaka görseli intima, media ve adventisyayı ayrı şeritler halinde gösterir. Hasar değeri arttıkça ilgili tabaka daha riskli renkle işaretlenir. Tabakalar arasına kan girmesi halinde girilen derinlik ve uzunluk değerlerinden kan yayılım indeksi ve ayrışma/hematom olasılığı hesaplanır.

## Kan akışı görselleştirmesi

Kan akışı bölümünde başlangıç hızını cm/sn olarak girebilirsiniz. Uygulama, lümen alanı daraldığında aynı debinin korunması varsayımıyla daralma sonrası tahmini hızı hesaplar. Akış görseli artık referans görseldeki mantığa benzer şekilde dört aşamalı damar şeridi çizer: normal akış, plak başlangıcı, akışın plağın etrafından yamulması ve ileri daralmada türbülans/geri akım. Eğri oklar akış yönünün bozulmasını, koyu girdap işaretleri ise türbülansı temsil eder.
