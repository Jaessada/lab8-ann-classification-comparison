import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Import Classifiers
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# 2. ทำความสะอาดและแปลงข้อมูลเบื้องต้น (Data Preprocessing)
df = pd.DataFrame()
df_clean = df.copy()

# ลบสัญลักษณ์พิเศษ เช่น ',' หรือ '%' ออกจากคอลัมน์ที่เป็นข้อความ แล้วแปลงเป็นตัวเลข
for col in df_clean.columns:
    if df_clean[col].dtype == 'object':
        # แปลงเป็น string -> ลบเครื่องหมายจุลภาค (,) และเปอร์เซ็นต์ (%) -> ตัดขอบว่าง
        cleaned_series = (
            df_clean[col]
            .astype(str)
            .str.replace(',', '', regex=False)
            .str.replace('%', '', regex=False)
            .str.strip()
        )
        # พยายามแปลงเป็นตัวเลข (ถ้าแปลงไม่ได้ให้คงค่าเดิมไว้)
        converted = pd.to_numeric(cleaned_series, errors='coerce')
        if not converted.isna().all():  # ถ้าแปลงแล้วมีตัวเลขสำเร็จ
            df_clean[col] = converted

# ตั้งค่าหน้าเว็บ Streamlit
st.set_page_config(page_title="ML & ANN Classification Comparison", layout="wide")

st.title("📊Lab 8 โปรแกรมจำแนกข้อมูลด้วย ANN และเปรียบเทียบโมเดล Machine Learning")
st.write("แบ่งข้อมูลแบบ **Train 70% / Test 30%** พร้อมแสดงค่า Accuracy, Precision, Recall และ F-measure")

# 1. โหลดชุดข้อมูลตัวอย่าง
try:
    df = pd.read_csv("World Population Growth.csv")
    st.info("💡 กำลังใช้ไฟล์ตัวอย่าง: `World Population Growth.csv`")
except Exception:
    st.error("⚠️ ไม่พบไฟล์ World Population Growth.csv")
    st.stop()

st.subheader("📌 ตัวอย่างข้อมูล (Dataset Preview)")
st.dataframe(df.head())

# 2. ทำความสะอาดและแปลงข้อมูลเบื้องต้น (Data Preprocessing)
df_clean = df.copy()

# ลบสัญลักษณ์พิเศษ เช่น ',' หรือ '%' ออกจากคอลัมน์ที่เป็นข้อความ แล้วแปลงเป็นตัวเลข
for col in df_clean.columns:
    if df_clean[col].dtype == 'object':
        cleaned_series = (
            df_clean[col]
            .astype(str)
            .str.replace(',', '', regex=False)
            .str.replace('%', '', regex=False)
            .str.strip()
        )
        df_clean[col] = pd.to_numeric(cleaned_series, errors='coerce')

# กำหนดคอลัมน์เป้าหมายและให้ผู้ใช้เลือกฟีเจอร์
st.sidebar.header("⚙️ การตั้งค่าข้อมูล")
all_columns = df_clean.columns.tolist()
target_col = all_columns[-1]
feature_cols = st.sidebar.multiselect(
    "เลือกคอลัมน์ฟีเจอร์ (Features):",
    [col for col in all_columns if col != target_col],
    default=[col for col in all_columns if col != target_col],
)

if not feature_cols:
    st.error("กรุณาเลือกอย่างน้อย 1 ฟีเจอร์สำหรับการเทรนโมเดล")
    st.stop()

X = df_clean[feature_cols].copy()

# แปลงค่าตัวเลขที่มี comma/percent เป็น float ก่อนใช้กับ StandardScaler
X = X.apply(lambda col: pd.to_numeric(col.astype(str).str.replace(',', '', regex=False).str.replace('%', '', regex=False).str.strip(), errors='coerce'))

if X.isnull().any().any():
    st.error("พบค่าตัวเลขที่ไม่ถูกต้องในฟีเจอร์ กรุณาลบค่าที่ว่างหรือไม่ใช่ตัวเลขก่อน")
    st.stop()

y = df_clean[target_col].copy()

# จัดการข้อมูลประเภทข้อความด้วย Label Encoding
for col in X.columns:
    if X[col].dtype == 'object':
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

# หาก Target เป็นค่าต่อเนื่อง (Continuous/Regression) สำหรับโจทย์นี้สร้าง Class เพื่อทำ Classification
if y.dtype in ['float64', 'float32'] or len(np.unique(y)) > 10:
    st.warning("⚠️ คอลัมน์เป้าหมายเป็นข้อมูลแบบต่อเนื่อง (Continuous) ระบบจะทำการแบ่งกลุ่ม (Binning) เป็น 2 คลาส (Low / High) สำหรับงาน Classification")
    y = pd.qcut(y, q=2, labels=[0, 1])

if y.dtype == 'object':
    le_y = LabelEncoder()
    y = le_y.fit_transform(y.astype(str))

# 3. แบ่งข้อมูล Train 70% และ Test 30%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Normalization / Scaling ข้อมูลเพื่อประสิทธิภาพของ ANN และอัลกอริทึมอื่นๆ
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

st.write(f"🔹 **จำนวนข้อมูลสแกนทั้งหมด:** {len(df_clean)} แถว | **Train Set (70%):** {len(X_train)} แถว | **Test Set (30%):** {len(X_test)} แถว")

# 4. กำหนดค่าของ ANN ผ่านหน้าจอ
ann_hidden_layers_input = st.sidebar.text_input(
    "ค่า Hidden Layer Sizes (เช่น: 64, 32, 16)",
    value="32, 16",
)

try:
    ann_hidden_layers = tuple(
        int(value.strip())
        for value in ann_hidden_layers_input.split(",")
        if value.strip()
    )
    if not ann_hidden_layers or any(layer <= 0 for layer in ann_hidden_layers):
        raise ValueError
except ValueError:
    st.error("กรุณากรอก Hidden Layer Sizes เป็นจำนวนเต็มบวก และคั่นด้วยเครื่องหมายจุลภาค")
    st.stop()

models = {
    "ANN (Multi-Layer Perceptron)": MLPClassifier(
        hidden_layer_sizes=ann_hidden_layers,
        max_iter=500,
        random_state=42,
    ),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=3),
    "Naive Bayes (Gaussian)": GaussianNB(),
}

# 5. เทรนโมเดลและคำนวณ Metrics
results = []

for name, model in models.items():
    # เลือกใช้ scaled data สำหรับโมเดลที่ไวต่อขนาดข้อมูล
    if name in ["ANN (Multi-Layer Perceptron)", "K-Nearest Neighbors (KNN)", "Support Vector Machine (SVM)", "Logistic Regression"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F-measure (F1-score)": round(f1, 4)
    })

# 6. แสดงผลการเปรียบเทียบ
st.subheader("🏆 ผลการเปรียบเทียบประสิทธิภาพของแต่ละวิธี")
df_results = pd.DataFrame(results)

# ไฮไลต์ค่าสูงสุดในแต่ละคอลัมน์
st.dataframe(df_results.style.highlight_max(axis=0, color='lightgreen', subset=["Accuracy", "Precision", "Recall", "F-measure (F1-score)"]))

# แสดงกราฟเปรียบเทียบ Accuracy และ F-measure
st.subheader("📈 กราฟเปรียบเทียบค่า Accuracy และ F-measure")
chart_data = df_results.set_index("Model")[["Accuracy", "F-measure (F1-score)"]]
st.bar_chart(chart_data)