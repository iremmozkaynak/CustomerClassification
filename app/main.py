import sys
import os
import torch
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

# src klasörünü path'e ekleyelim (model.py'yi import edebilmek için)
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from model import CustomerClassifier

app = FastAPI(title="Customer Classification API")

# Template ve Static dosyalarını bağlayalım
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))
app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static")

# --- MODEL YÜKLEME ---
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "customer_model.pth")
NUM_FEATURES = 28  # cleaned_data.csv'deki feature sayısı (Segmentation hariç)
SEGMENT_LABELS = {0: "A", 1: "B", 2: "C", 3: "D"}
SEGMENT_COLORS = {0: "#7C9CBF", 1: "#9DB5B2", 2: "#C2A878", 3: "#B07D9E"}
SEGMENT_DESCRIPTIONS = {
    0: "Yuksek gelirli, markalara sadik premium musteri profili.",
    1: "Orta gelirli, duzensiz harcama aliskanliklari olan musteri profili.",
    2: "Dusuk harcamali, butce odakli tuketici profili.",
    3: "Genc, dijital kanallarda aktif yeni nesil musteri profili.",
}

# Modeli yükle
model = CustomerClassifier(in_features=NUM_FEATURES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu"), weights_only=True))
model.eval()

# --- SCALER BİLGİLERİ ---
# Train sırasında kullanılan StandardScaler'ın mean ve scale değerlerini
# cleaned_data.csv'den yeniden hesaplıyoruz (tek seferlik)
import pandas as pd
data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed", "cleaned_data.csv")
data = pd.read_csv(data_path)
X_all = data.drop("Segmentation", axis=1).values

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_train_all, _, _, _ = train_test_split(X_all, data["Segmentation"].values, test_size=0.2, random_state=42)
scaler = StandardScaler()
scaler.fit(X_train_all)


# --- REQUEST MODEL ---
class CustomerInput(BaseModel):
    age: int
    work_experience: float
    family_size: float
    gender: str           # "Male" veya "Female"
    ever_married: str     # "Yes" veya "No"
    graduated: str        # "Yes" veya "No"
    profession: str       # Artist, Doctor, Engineer, Entertainment, Executive, Healthcare, Homemaker, Lawyer, Marketing
    spending_score: str   # "Low", "Average", "High"
    var_1: str            # Cat_1 ... Cat_7


def build_feature_vector(inp: CustomerInput) -> np.ndarray:
    """Kullanıcı girdisini modelin beklediği 28 boyutlu vektöre dönüştürür."""
    vec = np.zeros(NUM_FEATURES, dtype=np.float64)

    # Sıra: Age, Work_Experience, Family_Size, Gender_Female, Gender_Male,
    #        Ever_Married_No, Ever_Married_Yes, Graduated_No, Graduated_Yes,
    #        Profession_Artist..Marketing (9 adet), Spending_Score_Average/High/Low,
    #        Var_1_Cat_1..Cat_7 (7 adet)
    vec[0] = inp.age
    vec[1] = inp.work_experience
    vec[2] = inp.family_size

    # Gender
    vec[3] = 1 if inp.gender == "Female" else 0  # Gender_Female
    vec[4] = 1 if inp.gender == "Male" else 0    # Gender_Male

    # Ever_Married
    vec[5] = 1 if inp.ever_married == "No" else 0   # Ever_Married_No
    vec[6] = 1 if inp.ever_married == "Yes" else 0  # Ever_Married_Yes

    # Graduated
    vec[7] = 1 if inp.graduated == "No" else 0   # Graduated_No
    vec[8] = 1 if inp.graduated == "Yes" else 0  # Graduated_Yes

    # Profession (index 9-17)
    professions = ["Artist", "Doctor", "Engineer", "Entertainment", "Executive",
                   "Healthcare", "Homemaker", "Lawyer", "Marketing"]
    for i, p in enumerate(professions):
        vec[9 + i] = 1 if inp.profession == p else 0

    # Spending Score (index 18-20)
    vec[18] = 1 if inp.spending_score == "Average" else 0
    vec[19] = 1 if inp.spending_score == "High" else 0
    vec[20] = 1 if inp.spending_score == "Low" else 0

    # Var_1 (index 21-27)
    for i in range(7):
        vec[21 + i] = 1 if inp.var_1 == f"Cat_{i+1}" else 0

    return vec


# --- ROUTES ---
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/predict")
async def predict(inp: CustomerInput):
    # 1. Feature vektörünü oluştur
    feature_vec = build_feature_vector(inp)

    # 2. StandardScaler uygula
    feature_vec_scaled = scaler.transform(feature_vec.reshape(1, -1))

    # 3. PyTorch tensörüne çevir
    tensor_input = torch.FloatTensor(feature_vec_scaled)

    # 4. Tahmin yap
    with torch.inference_mode():
        logits = model(tensor_input)
        probabilities = torch.softmax(logits, dim=1)
        predicted_class = probabilities.argmax(dim=1).item()
        confidence = probabilities[0][predicted_class].item() * 100

    segment_label = SEGMENT_LABELS[predicted_class]
    segment_color = SEGMENT_COLORS[predicted_class]
    segment_desc = SEGMENT_DESCRIPTIONS[predicted_class]

    # Tüm sınıfların olasılıklarını da gönder
    all_probs = {SEGMENT_LABELS[i]: round(probabilities[0][i].item() * 100, 1) for i in range(4)}

    return {
        "segment": segment_label,
        "confidence": round(confidence, 1),
        "color": segment_color,
        "description": segment_desc,
        "probabilities": all_probs,
    }
