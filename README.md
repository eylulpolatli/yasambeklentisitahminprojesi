# Ortalama Yaşam Beklentisi Tahmini Projesi

Bu proje, ülkelerin demografik, çevresel ve ekonomik verilerini kullanarak ortalama yaşam beklentisini tahmin eden uçtan uca bir Makine Öğrenmesi (Machine Learning) regresyon uygulamasıdır. Aynı zamanda modelin tahminlerini yaparken hangi faktörlerden ne kadar etkilendiği, SHAP (Açıklanabilir Yapay Zeka - XAI) kullanılarak görselleştirilmiştir.

## Proje Akışı
Projenin ana dosyası olan `yasam_suresi_tahmini.py` çalıştırıldığında otonom olarak şu işlemleri gerçekleştirir:

1. **Veri Simülasyonu:** 100 ülke için mantıklı verilere dayanan sentetik veriler (GSYİH, PM2.5 Kirliliği, Temiz Suya Erişim, Sağlık Harcaması vb.) oluşturur.
2. **Keşifçi Veri Analizi (EDA):** Veriyi analiz eder, korelasyon matrisi ve saçılım grafiği çizip resim dosyası olarak kaydeder.
3. **Özellik Mühendisliği (Feature Engineering):** Modelin ilişki yakalama gücünü artırmak için `cevresel_risk_endeksi` ve `saglik_yatirimi_gucu` isimli iki yeni sütun türetir.
4. **Veri Hazırlığı:** Verileri StandardScaler ile standartlaştırır ve model eğitimi için Train/Validation/Test olarak böler.
5. **Model Seçimi:** Linear Regression, Ridge Regression, Random Forest Regressor ve XGBoost modellerinin performansını doğrulama seti üzerinde R² skoru ile karşılaştırır.
6. **Model Optimizasyonu:** Random Forest modeli için GridSearchCV ile hiperparametre ayarı yapar ve nihai test seti üzerinden hata (MSE, RMSE, MAE) ve doğruluk (R²) metriklerini hesaplar.
7. **SHAP Analizi:** Yaşam süresini uzatan veya kısaltan en kritik özelliklerin analizini çıkararak raporlar.

## Kurulum
Bu projenin çalışabilmesi için bilgisayarınızda bazı Python kütüphanelerinin yüklü olması gerekir.

Proje klasörü içindeyken (yani masaüstündeki `final ödev` klasörünün içindeyken) terminalinizde/komut satırınızda şu komutu çalıştırarak gerekli kütüphaneleri otomatik kurabilirsiniz:

```bash
pip install -r requirements.txt
```

## Çalıştırma
Kütüphaneler yüklendikten sonra komut satırına şu komutu yazarak projeyi çalıştırabilirsiniz:

```bash
python yasam_suresi_tahmini.py
```

## Çıktılar
Uygulama çalışmasını tamamladığında konsolda süreçlerin ve doğruluk oranlarının yazdığı detaylı bir rapor göreceksiniz. Aynı zamanda kodun çalıştığı bu klasör içerisine analizleri barındıran 4 adet görsel (PNG formatında) otomatik olarak kaydedilecektir:
- `korelasyon_matrisi.png`: Veriler arasındaki ilişkinin sayısal haritası
- `gsyih_vs_yasam.png`: Gelir ile ömür beklentisi arasındaki ilişki
- `gercek_vs_tahmin.png`: Modelin test setindeki tahmin başarısı
- `shap_ozet.png`: Yaşam beklentisini en çok etkileyen faktörlerin SHAP önemi
