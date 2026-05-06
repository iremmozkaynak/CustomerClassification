import pandas as pd
import numpy as np
import os

def preprocess_data(input_filepath, output_filepath):
    print(f"--- '{input_filepath}' dosyası okunuyor ---")
    
    # Dosyanın varlığını kontrol edelim
    if not os.path.exists(input_filepath):
        print(f"HATA: '{input_filepath}' dosyası bulunamadı!")
        return None
        
    df = pd.read_csv(input_filepath)
    print(f"Orijinal Veri Boyutu: {df.shape}")
    
    # Gereksiz ID sütununu düşürelim
    if 'ID' in df.columns:
        df = df.drop('ID', axis=1)
        print("'ID' sütunu veri setinden çıkarıldı.")
        
    print("\n--- Eksik Değerler (Doldurulmadan Önce) ---")
    missing_before = df.isnull().sum()
    print(missing_before[missing_before > 0])
    
    # Sayısal ve Kategorik sütunları ayıralım
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    cat_cols = df.select_dtypes(include=['object']).columns
    
    # Sayısal sütunlardaki boşlukları o sütunun medyanı (ortanca değeri) ile dolduralım
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
            
    # Kategorik sütunlardaki boşlukları o sütunun modu (en çok tekrar eden değeri) ile dolduralım
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])
            
    print("\n--- Eksik Değerler (Doldurulduktan Sonra) ---")
    print("Kalan eksik veri sayısı:", df.isnull().sum().sum())
    
    print("\n--- Object (Kategorik) Veriler Sayısallaştırılıyor ---")
    # Hedef (Target) değişken olan 'Segmentation'ı sadece 0, 1, 2, 3 gibi etiketlere (Label Encode) çevirmeliyiz.
    if 'Segmentation' in cat_cols:
        df['Segmentation'] = df['Segmentation'].astype('category').cat.codes
        # Segmentation'ı cat_cols listesinden çıkarıyoruz ki One-Hot Encoding'e girmesin
        cat_cols = cat_cols.drop('Segmentation')
        
    # Kalan tüm kategorik özellikler (Meslek, Şehir vs.) için One-Hot Encoding uyguluyoruz
    df = pd.get_dummies(df, columns=cat_cols, drop_first=False, dtype=int)
        
    print("\nYeni Veri Tipleri:")
    print(df.dtypes)
    
    # Hedef dizinin var olduğundan emin olalım
    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
    
    # Temizlenmiş veriyi yeni bir CSV dosyası olarak kaydedelim
    df.to_csv(output_filepath, index=False)
    print(f"\nTemizlenmis veri kullanima hazir! '{output_filepath}' olarak kaydedildi.")
    
    return df

if __name__ == "__main__":
    # Scriptin bulunduğu dizine göre yolları ayarlayalım
    # src/data_preprocessing.py içindeyiz, data/ klasörü bir üst dizinde
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    
    input_path = os.path.join(project_root, "data", "raw", "merged_data.csv")
    output_path = os.path.join(project_root, "data", "processed", "cleaned_data.csv")
    
    cleaned_df = preprocess_data(input_path, output_path)
    
    if cleaned_df is not None:
        print("\n--- Temizlenmiş Verinin İlk 5 Satırı ---")
        print(cleaned_df.head())
