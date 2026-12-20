# 💘 Cupid's Algorithm: Couple Compatibility Predictor

โปรเจกต์ End-to-End Machine Learning สำหรับวิเคราะห์และทำนายความเข้ากันได้ของคู่รัก (`compatible`) จากข้อมูลส่วนตัว พฤติกรรม และคะแนนบุคลิกภาพของบุคคล 2 คน (Person A และ Person B) กว่า 44,500 คู่ ครอบคลุมตั้งแต่กระบวนการทำความสะอาดข้อมูล การวิเคราะห์กลไกการหายของข้อมูล (Missingness Analysis) การสร้างฟีเจอร์เชิงความสัมพันธ์ (Feature Engineering) การเปรียบเทียบโมเดล ไปจนถึงการสร้างเว็บแอปพลิเคชั[README.md.md](https://github.com/user-attachments/files/36613280/README.md.md)
นสำหรับใช้งานจริงด้วย Gradio

---

## 🎯 Project Overview

* **Objective:** พัฒนาโมเดล Classification เพื่อทำนายว่าคู่รักแต่ละคู่มีแนวโน้มเข้ากันได้หรือไม่ (`1 = Compatible`, `0 = Not Compatible`)
* **Dataset:** ข้อมูลคู่รักจาก 2 ตาราง (`cupid_person_a.csv` และ `cupid_person_b.csv`) จำนวน 44,500 คู่หลังตัดข้อมูลซ้ำ ประกอบด้วยตัวแปรด้านประชากรศาสตร์ (อายุ, การศึกษา, ที่อยู่, สายอาชีพ) และคะแนนบุคลิกภาพ/ไลฟ์สไตล์ (Big Five, Chronotype, Spontaneity, Career Ambition, Emotional Expressiveness, Love Language)
* **Key Challenge:** ข้อมูลดิบมีปัญหาด้านคุณภาพหลายรูปแบบ ทั้งข้อมูลซ้ำ, ค่าผิดปกติ (Outliers), ข้อความไม่สม่ำเสมอ (Inconsistent Cases/Typos) และข้อมูลสูญหายแบบมีเงื่อนไข (MAR)

---

## 🛠️ Tech Stack

* **Language:** Python
* **Data Manipulation & Analysis:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn, Missingno
* **Machine Learning:** Scikit-learn (Decision Tree, Random Forest), XGBoost
* **Model Serialization & Deployment:** Joblib, Gradio

---

## 🔍 End-to-End Workflow

### 1. Data Understanding & Data Preparation
* **Data Integration & Deduplication:** รวมข้อมูลฝั่ง A และ B เข้าด้วยกันและคัดกรอง `pair_id` ที่ซ้ำซ้อนออกจนเหลือข้อมูลที่พร้อมใช้งาน 44,500 คู่
* **Text Standardization:** ปรับรูปแบบตัวอักษรให้เป็นมาตรฐานเดียวกันทั้งหมด แก้ไขคำสะกดผิดในกลุ่ม `location` (เช่น `Urbn`, `Sub-Urban`) และแปลงค่า Implicit Missing (เช่น `?`, `Unknown`) ให้เป็น `NaN`
* **Outlier Handling:** ตรวจสอบและจัดการค่าผิดปกติที่ไม่สมเหตุสมผล เช่น อายุติดลบหรือสูงเกินจริง (`-99`, `999`) รวมถึงคะแนนบุคลิกภาพที่หลุดกรอบ `0–1` ด้วยการแปลงเป็นค่าว่างและทำ Capping
* **Missing Value Analysis (MAR vs. MCAR):** วิเคราะห์รูปแบบการหายของข้อมูลจนพบกลไกแบบ **MAR (Missing At Random)** อย่างชัดเจนใน 2 ตัวแปรหลัก:
  * `career_ambition_a` มีอัตราการหายสูงขึ้นตามช่วงอายุ (หาย 40% ในกลุ่มอายุ 51–60 ปี)
  * `career_ambition_b` มีอัตราการหายสูงในกลุ่มระดับการศึกษา High School (34.13%) และลดลงตามระดับการศึกษาที่สูงขึ้น
  * **Imputation Strategy:** เลือกใช้ Group-based Median Imputation ตามช่วงอายุและระดับการศึกษาสำหรับกลุ่ม MAR, ใช้ Median/Mode สำหรับกลุ่มที่หายน้อย และสร้างหมวดหมู่ `"Not Specified"` สำหรับตัวแปรที่หายเกิน 40% (`favorite_color`)

### 2. Exploratory Data Analysis (EDA) & Feature Engineering
* วิเคราะห์ความสัมพันธ์แบบจับคู่ (Pairwise Interaction) ผ่าน Heatmap และ Distribution Plot เพื่อหาปัจจัยที่ส่งผลต่อความเข้ากันได้จริง
* สร้างฟีเจอร์ใหม่จำนวน **8 ฟีเจอร์หลัก** ที่สะท้อนความเหมือนและความต่างระหว่างบุคคล A และ B:
  * **Matching Features:** `same_location`, `same_love_language`
  * **Career Interaction:** `career_match_signal` (แปลงอัตราความเข้ากันได้ในอดีตของคู่สายอาชีพเป็นสัญญาณ `+1`, `0`, `-1`)
  * **Personality Difference Features:** `diff_emotional`, `diff_ambition`, `diff_spontaneity`, `diff_conscientiousness`, `diff_extraversion`
* คัดเลือกฟีเจอร์ที่สำคัญด้วย Correlation Analysis และ Random Forest Feature Importance

### 3. Modeling & Evaluation
* แบ่งข้อมูลเป็นชุด Train (80%) และ Test (20%) แบบ Stratified Split เพื่อรักษาสัดส่วนของ Target
* ทดลองเทรนและเปรียบเทียบประสิทธิภาพของโมเดล 3 รูปแบบ ได้แก่ **Random Forest**, **XGBoost** และ **Decision Tree**
* ประเมินผลด้วย Accuracy, Classification Report (Precision, Recall, F1-Score) และ Confusion Matrix พร้อมบันทึกโมเดลด้วย `joblib`

| Model | Notes |
| :--- | :--- |
| Decision Tree (`max_depth=4`) | ตีความกฎการตัดสินใจได้ง่าย (Interpretable) |
| Random Forest | ลด Variance และจับความสัมพันธ์ซับซ้อนได้ดี |
| XGBoost | Gradient Boosting สำหรับข้อมูลแบบตาราง |

### 4. Deployment (Gradio Web App)
* พัฒนา Interactive Web UI ด้วย **Gradio** ให้ผู้ใช้สามารถกรอกข้อมูลส่วนตัวและปรับ Slider คะแนนบุคลิกภาพของบุคคล A และ B เพื่อคำนวณฟีเจอร์และทำนายผลความเข้ากันได้แบบ Real-time

---

## 🚀 How to Run

1. **Clone Repository & Install Dependencies**
   ```bash
   pip install pandas numpy matplotlib seaborn missingno scikit-learn xgboost joblib gradio
   ```

2. **Run the Notebook**
   เปิดไฟล์ Jupyter Notebook เพื่อรันขั้นตอนตั้งแต่ Data Preparation, Training และสร้างไฟล์โมเดล (`cupid_dt_model.pkl`, `career_lookup.pkl`)

3. **Launch the Gradio App**
   รันเซลล์ส่วน Deployment ใน Notebook หรือรันสคริปต์แอปพลิเคชันเพื่อเปิดหน้าเว็บสำหรับทดสอบการทำนาย

---

## 💡 Future Improvements
* ป้องกัน Data Leakage โดยคำนวณ `career_lookup` จากชุด Train Set เท่านั้นก่อนนำไป Map กับ Test Set
* ปรับใช้ `career_lookup.pkl` ใน Pipeline ของหน้า Gradio เพื่อให้ตรรกะการสร้าง `career_match_signal` ตรงกับตอนเทรน 100% และแสดงผลความน่าจะเป็น (`predict_proba`) เป็นเปอร์เซ็นต์ความเข้ากันได้
