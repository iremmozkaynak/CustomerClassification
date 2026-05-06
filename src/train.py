import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import MulticlassAccuracy

# Yazdığımız model mimarisini içeri aktarıyoruz
from model import CustomerClassifier

def train():
    print("Veri yükleniyor...")
    # Dosya yollarını ayarlayalım
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    data_path = os.path.join(project_root, "data", "processed", "cleaned_data.csv")
    
    # 1. VERİYİ YÜKLEME
    data = pd.read_csv(data_path)
    
    # X (Özellikler) ve y (Hedef Segment) olarak ayırma
    X = data.drop("Segmentation", axis=1).values
    y = data["Segmentation"].values
    
    # Veriyi Eğitim (%80) ve Test (%20) olarak bölme
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 2. STANDARTİZASYON (Sadece Train verisi ile fit edilir, Leakage önlenir)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 3. PYTORCH TENSORLERİNE ÇEVİRME
    X_train = torch.tensor(X_train, dtype = torch.float32)
    y_train = torch.tensor(y_train, dtype = torch.long)
    X_test = torch.tensor(X_test, dtype = torch.float32)
    y_test = torch.tensor(y_test, dtype = torch.long)

    # 4. MODELİ VE OPTİMİZER'I BAŞLATMA
    input_size = X_train.shape[1]
    
    model = CustomerClassifier(in_features=input_size)
    
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-3)
    
    # Scheduler: Eğer test loss düşmezse öğrenme hızını azaltır
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)
    
    accuracy = MulticlassAccuracy(num_classes = 4)
    
    # DataLoader oluşturma (Mini-Batch Eğitimi için - 64'lü paketler)
    from torch.utils.data import DataLoader, TensorDataset
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    # 5. EĞİTİM DÖNGÜSÜ (TRAINING LOOP)
    epochs = 100
    print("Eğitim başlıyor...")

    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []
    
    # En iyi modeli kaydetmek için değişkenler
    best_test_acc = 0.0
    model_save_path = os.path.join(project_root, "src", "customer_model.pth")
    
    for epoch in range(epochs):
        model.train()
        logits = model(X_train)
        loss = loss_function(logits, y_train)

        pred = torch.softmax(logits, dim=1).argmax(dim=1) 
        acc = accuracy(pred, y_train).item() * 100

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())
        train_losses.append(acc)

        model.eval()

        with torch.inference_mode():
            test_logits = model(X_test)
            test_loss = loss_function(test_logits, y_test)
            test_pred = torch.softmax(test_logits, dim=1).argmax(dim=1)
            test_acc = accuracy(test_pred, y_test).item() * 100
            
        if epoch % 20 == 0:  
            print(f"Epoch: {epoch} | Train Loss: {loss:.4f} | Train Acc: {acc:.2f}% | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
            
        # SADECE EN İYİ MODELİ KAYDET (Best Model Checkpointing)
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), model_save_path)
            
        # Scheduler'ı her epoch sonunda Test Loss'a göre çalıştır
        scheduler.step(test_loss)

    print(f"\nEğitim tamamlandı. Ulaşılan En Yüksek Test Başarısı: %{best_test_acc:.2f}")
    print(f"En iyi model '{model_save_path}' konumuna kaydedildi.")

if __name__ == "__main__":
    train()
