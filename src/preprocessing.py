import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import joblib

# ================================================================
# 1) إعداد المسارات
# ================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ================================================================
# 2) الدوال المساعدة
# ================================================================
def add_cyclic_features(df, col_name, max_val):
    df[f"{col_name}_sin"] = np.sin(2 * np.pi * df[col_name] / max_val)
    df[f"{col_name}_cos"] = np.cos(2 * np.pi * df[col_name] / max_val)
    return df


def causal_fill_time(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    s = s.interpolate(method="time", limit_direction="forward")
    s = s.ffill()
    return s


# ================================================================
# 3) قراءة ودمج البيانات (توقيت محلي LST)
# ================================================================
print("⏳ جاري دمج البيانات (توقيت محلي LST)...")
kacare = pd.read_csv(RAW_DIR / "Qassim University-Hourly Data.csv")
nasa = pd.read_csv(RAW_DIR / "POWER_Point_Hourly_DateOnly.csv")

# توحيد التواريخ
kacare["Date"] = pd.to_datetime(kacare["Date"], dayfirst=True, errors="coerce")
nasa["Date"] = pd.to_datetime(nasa["Date"], errors="coerce")

# تنظيف وتكرارات
kacare = kacare.dropna(subset=["Date"]).drop_duplicates(subset=["Date"]).sort_values("Date")
nasa = nasa.dropna(subset=["Date"]).drop_duplicates(subset=["Date"]).sort_values("Date")

# الدمج المباشر (لأن كلاهما LST الآن)
merged = kacare.merge(nasa, on="Date", how="left", suffixes=("", "_NASA"))
merged = merged.sort_values("Date").set_index("Date")

# ================================================================
# 4) معالجة الأعمدة بناءً على ترويسة ناسا
# ================================================================
# 1. الحرارة والرطوبة
if "T2M" in merged.columns:
    merged["Air Temperature (C°)"] = merged["Air Temperature (C°)"].fillna(merged["T2M"])
if "RH2M" in merged.columns:
    merged["Relative Humidity (%)"] = merged["Relative Humidity (%)"].fillna(merged["RH2M"])

# 2. سرعة الرياح (المعايرة على التدريب فقط)
ws3_col = "Wind Speed at 3m (m/s)"
merged["WS3"] = pd.to_numeric(merged[ws3_col], errors="coerce")

if "WS10M" in merged.columns:
    merged["WS10"] = pd.to_numeric(merged["WS10M"], errors="coerce")
    train_end = int(len(merged) * 0.70)
    train_part = merged.iloc[:train_end]
    mask = train_part["WS3"].notna() & train_part["WS10"].notna()

    if mask.sum() >= 50:
        a, b = np.polyfit(train_part.loc[mask, "WS10"], train_part.loc[mask, "WS3"], 1)
        merged["WS_final"] = a * merged["WS10"] + b
    else:
        merged["WS_final"] = merged["WS10"] * (3 / 10) ** 0.14
else:
    merged["WS_final"] = merged["WS3"]

# 3. التعبئة السببية (No Leakage)
core_cols = ["GHI (Wh/m2)", "DNI (Wh/m2)", "DHI (Wh/m2)", "Air Temperature (C°)", "Relative Humidity (%)", "WS_final"]
for c in core_cols:
    if c in merged.columns:
        merged[c] = causal_fill_time(merged[c])
        merged[c] = merged[c].clip(lower=0)

merged = merged.reset_index()

# 4. الميزات الزمنية
merged["hour"] = merged["Date"].dt.hour
merged["month"] = merged["Date"].dt.month
merged = add_cyclic_features(merged, "hour", 24)
merged = add_cyclic_features(merged, "month", 12)

# ================================================================
# 5) التحجيم والحفظ
# ================================================================
feature_cols = ["DNI (Wh/m2)", "DHI (Wh/m2)", "Air Temperature (C°)", "Relative Humidity (%)", "WS_final", "hour_sin",
                "hour_cos", "month_sin", "month_cos"]
target_col = ["GHI (Wh/m2)"]

final_df = merged[["Date"] + target_col + feature_cols].dropna().reset_index(drop=True)

train_size = int(len(final_df) * 0.70)
train_df = final_df.iloc[:train_size].copy()

f_scaler, t_scaler = MinMaxScaler(), MinMaxScaler()
f_scaler.fit(train_df[feature_cols])
t_scaler.fit(train_df[target_col])

joblib.dump(f_scaler, MODELS_DIR / "feature_scaler.pkl")
joblib.dump(t_scaler, MODELS_DIR / "target_scaler.pkl")
final_df.to_csv(PROCESSED_DIR / "model_ready_dataset.csv", index=False)

print("\n✅ تم الحفظ بنجاح مع مراعاة توقيت LST ومعايرة الرياح.")