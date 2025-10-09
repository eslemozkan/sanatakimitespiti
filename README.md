# Sanat Akımı Tespiti (Art Style Classification)

Bu proje, WikiArt veri setini kullanarak tablo görsellerini sanat akımlarına (ör. Barok, Empresyonizm, Kübizm, Gerçekçilik, Soyut, Ekspresyonizm) göre sınıflandırmak için transfer learning tabanlı bir derin öğrenme pipeline'ı içerir. Eğitim ve değerlendirme tek bir Jupyter Notebook içinde yapılır ve basit bir Gradio arayüzü ile tahmin alınabilir.

## Özellikler
- Önceden eğitilmiş CNN (ResNet50) ile transfer learning
- Veri artırma (horizontal flip, rotation, zoom, contrast)
- Doğrulama seti ile izleme, erken durdurma ve en iyi model kaydı
- Karışıklık matrisi ve sınıflandırma raporu
- Gradio tabanlı basit web arayüzü

## Gereksinimler
- Python 3.10 önerilir
- GPU (isteğe bağlı ama önerilir)
- Gerekli kütüphaneler `requirements.txt` içinde pinlenmiştir

Kurulum:
```bash
pip install -r requirements.txt
```

## Veri Seti
- Kaynak: `https://www.kaggle.com/datasets/cdminix/wikiart`
- Beklenen klasör yapısı:
```
wikiart/
  baroque/
    img1.jpg
    ...
  impressionism/
  cubism/
  realism/
  abstract_art/
  expressionism/
```

Veriyi yerleştirme:
- `wikiart/` klasörünü proje kök dizinine koyun.

Kaggle API ile indirmek isterseniz:
- `~/.kaggle/kaggle.json` (Windows: `C:\Users\<kullanıcı>\.kaggle\kaggle.json`) konumuna API anahtarınızı ekleyin.
- Notebook içinde `USE_KAGGLE = True` yaparak indirmeyi etkinleştirebilirsiniz.

## Notebook
Tüm akış `ArtStyleClassification.ipynb` içindedir:
- Kurulum ve importlar
- Veri yükleme ve ön işleme
- Model kurulumu (ResNet50) ve eğitim (2 aşama: dondurulmuş + ince ayar)
- Değerlendirme (karışıklık matrisi, rapor)
- Modeli kaydetme ve Gradio arayüzü

Çalıştırma:
1. `wikiart/` klasörünü yerleştirin.
2. Jupyter/VSCode ile `ArtStyleClassification.ipynb` notebook'unu açın.
3. Hücreleri sırayla çalıştırın.

Parametreler:
- Görsel boyutu: `(224, 224)`
- Batch: `32`
- Epochs: `10` (donanıma göre artırılabilir)

## Gradio Arayüzü
Notebook sonunda Gradio arayüzü tanımlanır. Çalıştırmak için notebook'taki son hücrede:
```python
demo.launch()
```
Ardından tarayıcıda açılan arayüz üzerinden bir tablo görseli yükleyip tahmin alabilirsiniz.

## Model Kaydetme ve Yükleme
Notebook eğitim sonunda modeli `outputs/models/art_style_resnet50.keras` olarak ve sınıf isimlerini `outputs/models/class_names.json` olarak kaydeder. Notebook içindeki örnek kod ile yükleme ve tahmin yapılmaktadır.

## Sonuçlar
- Eğitim/Doğrulama doğruluğu grafikleri
- Karışıklık matrisi ve sınıflandırma raporu
- Örnek tahminler Gradio üzerinden gözlemlenebilir

## Notlar
- Sınıf sayısını başlangıçta 5–6 ile sınırlamak, eğitim süresini azaltır.
- Donanıma göre `EPOCHS`, `BATCH_SIZE` ve ince ayar (fine-tuning) katman sayısını değiştirin.
- Veri dengesizliği varsa sınıf ağırlıkları veya daha agresif augmentasyon düşünebilirsiniz.