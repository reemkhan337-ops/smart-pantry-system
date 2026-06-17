"""
train_model.py — SmartPantry Shelf-Life Prediction Model
=========================================================
Dataset : dataset/Grocery_Inventory_and_Sales_Dataset.csv
Output  : model/shelf_model.pkl
          (contains model, label_encoder, feature list, category averages)

Run:
    python train_model.py

Requirements:
    pip install pandas scikit-learn joblib
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ─────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
CSV_PATH    = os.path.join(BASE_DIR, "dataset", "Grocery_Inventory_and_Sales_Dataset.csv")
MODEL_DIR   = os.path.join(BASE_DIR, "model")
MODEL_PATH  = os.path.join(MODEL_DIR, "shelf_model.pkl")

# ─────────────────────────────────────────────────────────────
# 1. Load CSV
# ─────────────────────────────────────────────────────────────
print("=" * 55)
print(" SmartPantry — Shelf-Life Model Trainer")
print("=" * 55)

if not os.path.exists(CSV_PATH):
    print(f"\n[ERROR] CSV not found at:\n  {CSV_PATH}")
    sys.exit(1)

print(f"\n[1/6] Loading dataset from:\n      {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
print(f"      Rows loaded : {len(df):,}")
print(f"      Columns     : {list(df.columns)}")

# Fix typo in column name ('Catagory' → 'Category')
if "Catagory" in df.columns:
    df.rename(columns={"Catagory": "Category"}, inplace=True)

# ─────────────────────────────────────────────────────────────
# 2. Calculate shelf_life_days = Expiration_Date - Date_Received
# ─────────────────────────────────────────────────────────────
print("\n[2/6] Calculating shelf_life_days ...")

df["Date_Received"]   = pd.to_datetime(df["Date_Received"],   errors="coerce", format="%m/%d/%Y")
df["Expiration_Date"] = pd.to_datetime(df["Expiration_Date"], errors="coerce", format="%m/%d/%Y")
df["shelf_life_days"] = (df["Expiration_Date"] - df["Date_Received"]).dt.days

# Drop rows where dates couldn't be parsed or shelf life is invalid
rows_before = len(df)
df = df.dropna(subset=["shelf_life_days", "Category", "Date_Received", "Expiration_Date"])
df = df[df["Category"].str.strip() != ""]
df = df[df["shelf_life_days"] > 0]   # negative = data error (expiry before receive date)
rows_after = len(df)

print(f"      Rows before cleaning : {rows_before:,}")
print(f"      Rows after  cleaning : {rows_after:,}  ({rows_before - rows_after} dropped)")

if rows_after < 50:
    print("[ERROR] Not enough clean data to train a model. Check your CSV.")
    sys.exit(1)

# Per-category stats (useful for fallback predictions)
cat_stats = (
    df.groupby("Category")["shelf_life_days"]
    .agg(mean="mean", median="median", count="count")
    .round(1)
)
print("\n      Category shelf-life summary:")
print(cat_stats.to_string())

# ─────────────────────────────────────────────────────────────
# 3. Feature Engineering
# ─────────────────────────────────────────────────────────────
print("\n[3/6] Engineering features ...")

# Clean numeric columns
df["Unit_Price"] = (
    df["Unit_Price"].astype(str)
    .str.replace(r"[\$,\s]", "", regex=True)
    .replace("", np.nan)
    .astype(float)
    .fillna(df["Unit_Price"].astype(str)
             .str.replace(r"[\$,\s]", "", regex=True)
             .replace("", np.nan)
             .astype(float)
             .median())
)

for col in ["Sales_Volume", "Inventory_Turnover_Rate", "Stock_Quantity"]:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# Encode Category as integers
le = LabelEncoder()
df["Category_enc"] = le.fit_transform(df["Category"])
print(f"      Categories encoded: {list(le.classes_)}")

FEATURES = [
    "Category_enc",
    "Sales_Volume",
    "Inventory_Turnover_Rate",
    "Stock_Quantity",
    "Unit_Price",
]

X = df[FEATURES]
y = df["shelf_life_days"]

print(f"      Feature matrix shape : {X.shape}")
print(f"      Target range         : {int(y.min())}d – {int(y.max())}d  (mean {y.mean():.0f}d)")

# ─────────────────────────────────────────────────────────────
# 4. Train / Test Split + Model Training
# ─────────────────────────────────────────────────────────────
print("\n[4/6] Splitting data and training RandomForestRegressor ...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"      Train samples : {len(X_train)}")
print(f"      Test  samples : {len(X_test)}")

model = RandomForestRegressor(
    n_estimators=150,
    max_depth=8,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)
print("      Training complete ✅")

# ─────────────────────────────────────────────────────────────
# 5. Evaluate
# ─────────────────────────────────────────────────────────────
print("\n[5/6] Evaluating on test set ...")

preds = model.predict(X_test)
mae   = mean_absolute_error(y_test, preds)
r2    = r2_score(y_test, preds)

print(f"      MAE (Mean Absolute Error) : {mae:.1f} days")
print(f"      R² Score                  : {r2:.3f}")

# Feature importances
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\n      Feature importances:")
for feat, imp in importances.items():
    bar = "█" * int(imp * 40)
    print(f"        {feat:28} {imp:.3f}  {bar}")

# Sample predictions vs actual
print("\n      Sample predictions (first 8 test rows):")
print(f"        {'Actual':>8}  {'Predicted':>9}  {'Error':>8}")
for actual, pred in zip(list(y_test)[:8], list(preds)[:8]):
    err = pred - actual
    print(f"        {actual:>8.0f}d  {pred:>8.0f}d  {err:>+8.0f}d")

# ─────────────────────────────────────────────────────────────
# 6. Save Model
# ─────────────────────────────────────────────────────────────
print(f"\n[6/6] Saving model to:\n      {MODEL_PATH}")

os.makedirs(MODEL_DIR, exist_ok=True)

payload = {
    "model":          model,
    "label_encoder":  le,
    "features":       FEATURES,
    "category_stats": cat_stats.to_dict(),   # fallback averages per category
    "trained_at":     datetime.now().isoformat(),
    "mae_days":       round(mae, 1),
    "r2_score":       round(r2, 3),
    "train_rows":     len(X_train),
    "test_rows":      len(X_test),
}

joblib.dump(payload, MODEL_PATH)
size_kb = os.path.getsize(MODEL_PATH) / 1024
print(f"      File size : {size_kb:.1f} KB")

print("\n" + "=" * 55)
print(" ✅  Model saved successfully!")
print(f"     Load it with:  joblib.load('{MODEL_PATH}')")
print("=" * 55)

# ─────────────────────────────────────────────────────────────
# Quick predict() helper — import from app.py later
# ─────────────────────────────────────────────────────────────

def predict_shelf_life(category: str, sales_volume=0,
                       inventory_turnover=0, stock_quantity=0,
                       unit_price=5.0, model_path=MODEL_PATH) -> dict:
    """
    Predict shelf life for a single grocery item.

    Parameters
    ----------
    category          : str   — one of the trained category names
    sales_volume      : int   — from your inventory record
    inventory_turnover: float — from your inventory record
    stock_quantity    : int   — from your inventory record
    unit_price        : float — item price

    Returns
    -------
    dict with 'predicted_days', 'category_mean_days', 'confidence_note'
    """
    pkg = joblib.load(model_path)
    m   = pkg["model"]
    le_ = pkg["label_encoder"]
    cat_s = pkg["category_stats"]

    if category not in le_.classes_:
        known = list(le_.classes_)
        return {
            "predicted_days": None,
            "error": f"Unknown category '{category}'. Known: {known}",
        }

    cat_enc = le_.transform([category])[0]
    row = pd.DataFrame([[cat_enc, sales_volume, inventory_turnover,
                         stock_quantity, unit_price]],
                       columns=pkg["features"])
    predicted = int(round(m.predict(row)[0]))
    cat_mean  = round(cat_s["mean"].get(category, 0))

    return {
        "category":          category,
        "predicted_days":    predicted,
        "category_mean_days": cat_mean,
        "confidence_note":   f"Model MAE ≈ {pkg['mae_days']} days",
    }


# Run a quick demo prediction when executed directly
if __name__ == "__main__":
    print("\n--- Demo Predictions ---")
    test_cases = [
        ("Dairy",              20, 5, 100, 3.50),
        ("Fruits & Vegetables", 50, 8,  30, 1.20),
        ("Bakery",             15, 3,  40, 2.00),
        ("Beverages",          60, 6,  80, 4.50),
        ("Grains & Pulses",    10, 2, 200, 6.00),
    ]
    for cat, sv, it, sq, up in test_cases:
        result = predict_shelf_life(cat, sv, it, sq, up)
        print(f"  {cat:22} → predicted {result['predicted_days']:>4}d  "
              f"(category avg {result['category_mean_days']}d)")
