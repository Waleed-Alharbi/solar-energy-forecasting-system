import numpy as np
import pandas as pd
from pathlib import Path
import joblib

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

# =========================
# 1. إعداد المسارات
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_READY_PATH = PROCESSED_DIR / "model_ready_dataset.csv"
F_SCALER_PATH = MODELS_DIR / "feature_scaler.pkl"
T_SCALER_PATH = MODELS_DIR / "target_scaler.pkl"

# =========================
# 2. الإعدادات التقنية (Hyperparameters)
# =========================
WINDOW_SIZE = 24
HORIZONS = [1, 3, 24]

# ✅ تحديث قائمة الميزات لتشمل ميزات الوقت التي أضفناها في المعالجة
FEATURE_COLS = [
    "DNI (Wh/m2)", "DHI (Wh/m2)",
    "Air Temperature (C°)", "Relative Humidity (%)", "WS_final",
    "hour_sin", "hour_cos", "month_sin", "month_cos"
]
TARGET_COL = "GHI (Wh/m2)"

BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-3

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================
# 3. الدوال المساعدة (Helpers)
# =========================
def create_sliding_window(df, feature_cols, target_col, window_size, horizon):
    """تحويل البيانات إلى نافذة منزلقة (Sliding Window)"""
    X, y = [], []
    v_X = df[feature_cols].values
    v_y = df[target_col].values
    for i in range(len(df) - window_size - horizon + 1):
        X.append(v_X[i:i + window_size])
        y.append(v_y[i + window_size + horizon - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)



def build_improved_lstm(input_shape):
    """بناء نموذج LSTM هرمي متطور"""
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # الطبقة الأولى: استخراج الأنماط الزمنية المعقدة
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.2),

        # الطبقة الثانية: ضغط المعلومات وترسيخها
        layers.LSTM(64),
        layers.Dropout(0.2),

        # طبقة كثيفة وسيطة لتعلم العلاقات غير الخطية
        layers.Dense(32, activation="relu"),

        # ✅ مخرج Softplus لضمان قيم إشعاع موجبة (فيزياء الطاقة)
        layers.Dense(1, activation="softplus")
    ])

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LR),
        loss="mse",
        metrics=["mae", tf.keras.metrics.RootMeanSquaredError(name="rmse")]
    )
    return model

# =========================
# 4. تحميل البيانات والموازين
# =========================
print("📖 Loading dataset & scalers...")
df = pd.read_csv(MODEL_READY_PATH)
f_scaler = joblib.load(F_SCALER_PATH)
t_scaler = joblib.load(T_SCALER_PATH)

# التحقق من وجود جميع الأعمدة المحدثة
needed = set(FEATURE_COLS + [TARGET_COL])
missing = [c for c in needed if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in dataset: {missing}. تأكد من تشغيل preprocessing.py المحدث.")

# تحويل البيانات (Scaling)
df[FEATURE_COLS] = f_scaler.transform(df[FEATURE_COLS])
df[[TARGET_COL]] = t_scaler.transform(df[[TARGET_COL]])

# تقسيم البيانات زمنياً (70% تدريب، 10% تحقق، 20% اختبار)
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.80)

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:val_end]
test_df = df.iloc[val_end:]

# =========================
# 5. عملية التدريب (Training Loop)
# =========================
for h in HORIZONS:
    print("\n" + "=" * 60)
    print(f"🚀 Training LSTM (Horizon = {h} hour(s))")

    # إنشاء النوافذ المنزلقة
    X_train, y_train = create_sliding_window(train_df, FEATURE_COLS, TARGET_COL, WINDOW_SIZE, h)
    X_val, y_val     = create_sliding_window(val_df, FEATURE_COLS, TARGET_COL, WINDOW_SIZE, h)

    print(f"X_train shape: {X_train.shape} | Features count: {len(FEATURE_COLS)}")

    # بناء النموذج بناءً على عدد الميزات الجديد (9 ميزات بدلاً من 5)
    model = build_improved_lstm(input_shape=(WINDOW_SIZE, len(FEATURE_COLS)))

    # أدوات التحكم في التدريب
    cbs = [
        # التوقف المبكر لمنع الإفراط في التعلم (Overfitting)
        callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        # تقليل معدل التعلم عند ثبات الدقة
        callbacks.ReduceLROnPlateau(monitor="val_loss", patience=5, factor=0.5, min_lr=1e-5),
        # حفظ أفضل نسخة من النموذج فقط
        callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / f"best_lstm_h{h}.keras"),
            monitor="val_loss",
            save_best_only=True
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cbs,
        verbose=1
    )

    # حفظ النموذج النهائي
    final_path = MODELS_DIR / f"lstm_h{h}.keras"
    model.save(final_path)
    print(f"✅ Saved model: {final_path}")

print("\n🎉 Training complete successfully with 9 features (including Time Cyclic Features).")