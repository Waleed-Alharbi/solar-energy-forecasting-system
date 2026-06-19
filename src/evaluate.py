import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =================================================================
# 1) إعداد المسارات
# =================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports" / "plots"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = PROCESSED_DIR / "model_ready_dataset.csv"
F_SCALER_PATH = MODELS_DIR / "feature_scaler.pkl"
T_SCALER_PATH = MODELS_DIR / "target_scaler.pkl"

# =================================================================
# 2) الإعدادات (نفس شروط الـ Workflow)
# =================================================================
WINDOW_SIZE = 24
HORIZONS = [1, 3, 24]
# قائمة الموديلات اللي نبي نقارنها (تأكد إنك دربت الـ GRU أول)
MODEL_TYPES = ["lstm", "gru", "cnn_lstm"]

FEATURE_COLS = [
    "DNI (Wh/m2)", "DHI (Wh/m2)",
    "Air Temperature (C°)", "Relative Humidity (%)", "WS_final",
    "hour_sin", "hour_cos", "month_sin", "month_cos"
]
TARGET_COL = "GHI (Wh/m2)"


# =================================================================
# 3) Helper: سحب النوافذ (نفس طريقتك الجديدة المضمونة)
# =================================================================
def create_sliding_window_xy(df, feature_cols, target_col, window_size, horizon):
    X, y, dates = [], [], []
    v_X = df[feature_cols].values
    v_y = df[target_col].values
    v_d = df["Date"].values

    last_i = len(df) - window_size - horizon + 1
    for i in range(last_i):
        tgt_idx = i + window_size + horizon - 1
        X.append(v_X[i:i + window_size])
        y.append(v_y[tgt_idx])
        dates.append(v_d[tgt_idx])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(dates)


# =================================================================
# 4) تحميل البيانات (تقسيم 70:10:20)
# =================================================================
print("📖 Loading data & scalers for unified evaluation...")
df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])

f_scaler = joblib.load(F_SCALER_PATH)
t_scaler = joblib.load(T_SCALER_PATH)

# التقييم فقط على آخر 20% (مستقبل البيانات)
n = len(df)
test_start = int(n * 0.80)
test_df = df.iloc[test_start:].copy()
test_df[FEATURE_COLS] = f_scaler.transform(test_df[FEATURE_COLS])

# =================================================================
# 5) حلقة التقييم والمقارنة (الفرق الجوهري هنا)
# =================================================================
for h in HORIZONS:

    print(f"\n" + "=" * 60)
    print(f"📊 Forecasting Horizon: {h} hour(s)")
    print(f"=" * 60)

    # تجهيز بيانات الاختبار لهذا الأفق
    X_test, y_true_raw, t_test = create_sliding_window_xy(test_df, FEATURE_COLS, TARGET_COL, WINDOW_SIZE, h)
    y_true = y_true_raw.reshape(-1)

    # 🌟 إضافة نموذج Naïve (Baseline) هنا 🌟
    # التنبؤ الساذج هو ببساطة أخذ القيمة الحقيقية قبل h من الساعات
    y_naive = test_df[TARGET_COL].values[WINDOW_SIZE - 1: -h]

    mae_naive = mean_absolute_error(y_true, y_naive)
    rmse_naive = np.sqrt(mean_squared_error(y_true, y_naive))
    r2_naive = r2_score(y_true, y_naive)

    print(f"🤖 Model: NAÏVE (Baseline)")
    print(f"   MAE  : {mae_naive:.2f} Wh/m²")
    print(f"   RMSE : {rmse_naive:.2f} Wh/m²")
    print(f"   R²   : {r2_naive:.4f}")
    print("-" * 20)
    # -------------------------------------------------------------

    # نجهز الرسمة عشان نحط فيها كل الموديلات مع بعض
    plt.figure(figsize=(15, 8))
    plt.plot(t_test[:200], y_true[:200], label="Actual GHI (Measured)", color='black', linewidth=2, alpha=0.6)

    # نمر على كل نوع موديل (LSTM ثم GRU)
    for m_type in MODEL_TYPES:
        # ندور على الموديل (نفضل الـ best إذا موجود)
        best_p = MODELS_DIR / f"best_{m_type}_h{h}.keras"
        last_p = MODELS_DIR / f"{m_type}_h{h}.keras"
        model_path = best_p if best_p.exists() else last_p

        if not model_path.exists():
            print(f"⚠️ {m_type.upper()} model not found for {h}h. Skip.")
            continue

        model = load_model(model_path)
        y_pred_scaled = model.predict(X_test, verbose=0).reshape(-1, 1)
        y_pred = t_scaler.inverse_transform(y_pred_scaled).reshape(-1)
        y_pred = np.clip(y_pred, 0, None)  # تصحيح فيزيائي

        # حساب المقاييس
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)

        print(f"🤖 Model: {m_type.upper()}")
        print(f"   MAE  : {mae:.2f} Wh/m²")
        print(f"   RMSE : {rmse:.2f} Wh/m²")
        print(f"   R²   : {r2:.4f}")
        print("-" * 20)

        # رسم خط الموديل الحالي
        plt.plot(t_test[:200], y_pred[:200], label=f"Pred: {m_type.upper()}", linestyle="--", linewidth=2)

    # تضبيط وحفظ الرسمة
    plt.title(f"Comparison: LSTM vs GRU (Horizon: {h}h)\nQassim Region", fontsize=14)
    plt.xlabel("Date & Time")
    plt.ylabel("GHI (Wh/m²)")
    plt.legend(loc="upper right", frameon=True, shadow=True)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.gcf().autofmt_xdate()

    fig_name = f"comparison_h{h}.png"
    plt.savefig(REPORTS_DIR / fig_name, dpi=300)
    plt.close()
    print(f"🖼️ Saved comparison plot: {REPORTS_DIR / fig_name}")

print("\n🎉 Unified evaluation complete. Now you have side-by-side results!")