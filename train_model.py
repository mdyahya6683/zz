
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# =====================================
# ZORO PRO - AI MODEL TRAINING
# =====================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "raw" / "hand_sign_data.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "hand_sign_model.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"

# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded.")
print("Total samples:", len(df))

# Separate features and labels
X = df.drop(columns=["label"])
y = df["label"]

# Check dataset
if y.nunique() < 2:
    raise ValueError("At least two different labels are required.")

counts = y.value_counts()

if counts.min() < 2:
    raise ValueError(
        "Each letter needs at least 2 samples. "
        "Your current dataset has only 1 sample per letter. "
        "Collect more samples before training."
    )

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# Create AI model
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Train
print("\nTraining AI model...")
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nTraining completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=list(range(len(encoder.classes_))),
        target_names=encoder.classes_,
        zero_division=0
    )
)

# Save model
joblib.dump(model, MODEL_PATH)
joblib.dump(encoder, ENCODER_PATH)

print("\nModel saved successfully!")
print("Model:", MODEL_PATH)
print("Encoder:", ENCODER_PATH)
