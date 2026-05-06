<div align="center">
  <h1>🌟 Customer Classification with Deep Learning 🌟</h1>
  <p><i>A modern, end-to-end Deep Learning Web Application for Customer Segmentation</i></p>

  [![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org)
  [![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
  [![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
</div>

<hr/>

## 🚀 Proje Hakkında

Bu proje, müşteri verilerini analiz ederek **Deep Learning (Derin Öğrenme)** yöntemleriyle müşterileri farklı segmentlere ayıran ve bunu modern bir Web Arayüzü ile sunan bir uygulamadır. PyTorch kullanılarak eğitilen model, bir FastAPI backend'i üzerinden yayınlanmakta ve HTML/CSS/JS tabanlı şık bir arayüz ile kullanılabilmektedir.

## 📁 Proje Yapısı

```bash
Customer_Classification/
│
├── app/                  # FastAPI web uygulaması ve arayüzü
│   ├── main.py           # Backend API sunucusu
│   ├── templates/        # HTML sayfaları
│   └── static/           # CSS ve JS dosyaları
│
├── src/                  # Makine öğrenimi kodları
│   ├── data_preprocessing.py  # Veri hazırlama ve temizleme
│   ├── model.py          # PyTorch model mimarisi
│   └── train.py          # Modeli eğitme scripti
│
├── data/                 # Ham ve işlenmiş veri setleri
├── notebooks/            # Keşifsel veri analizi (Jupyter Notebooks)
├── requirements.txt      # Gerekli kütüphaneler
└── README.md             # Proje dokümantasyonu
```

## 🛠️ Kurulum

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyebilirsiniz:

1. **Gereksinimleri Yükleyin:**
   Kullanılan kütüphaneleri (PyTorch, FastAPI, Pandas vb.) kurmak için:
   ```bash
   pip install -r requirements.txt
   ```

2. **Veri Ön İşleme (İsteğe Bağlı):**
   Verileri temizleyip modele hazır hale getirmek için:
   ```bash
   python src/data_preprocessing.py
   ```

3. **Modeli Eğitme (İsteğe Bağlı):**
   Eğer modeli sıfırdan eğitmek isterseniz:
   ```bash
   python src/train.py
   ```

## 🌐 Web Uygulamasını Başlatma

Arayüzü çalıştırmak ve modeli web üzerinden denemek için FastAPI sunucusunu başlatın:

```bash
uvicorn app.main:app --reload
```

Sunucu başladıktan sonra tarayıcınızdan **`http://127.0.0.1:8000`** adresine giderek uygulamayı kullanabilirsiniz.

## ✨ Özellikler
- **Modern Arayüz:** Kullanıcı dostu ve göze hitap eden tasarım.
- **Hızlı Tahmin:** FastAPI sayesinde milisaniyeler içinde sonuç döndüren API.
- **Güçlü Model:** PyTorch ile geliştirilmiş yüksek doğruluk oranına sahip sınıflandırma.

---
*Geliştirici:* [İrem Özkaynak](https://github.com/iremmozkaynak)
