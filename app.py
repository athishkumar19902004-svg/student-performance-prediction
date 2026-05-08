from flask import Flask, render_template, request
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

# ================= LOAD DATA =================
df = pd.read_csv("student_dataset_100k.csv")

# Clean data
df.replace(['?', 'NA', 'null'], np.nan, inplace=True)
df = df.dropna()
df.columns = df.columns.str.strip()

# Encode categorical columns
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# ================= IMPORTANT FIX =================
# 👉 Use ONLY 3 features (same as frontend)
# ⚠️ Change column names if needed
X = df.iloc[:, [1, 2, 3]]   # StudyHours, Attendance, PreviousMarks
y = df.iloc[:, -1]

# Scale
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train model
model = DecisionTreeClassifier(max_depth=8)
model.fit(X, y)

# ================= ROUTES =================
@app.route('/')
def home():
    return render_template(
        'index.html',
        prediction_text='',
        form_data={
            'study_hours': '',
            'attendance': '',
            'marks': ''
        }
    )

@app.route('/predict', methods=['POST'])
def predict():
    try:
        study_hours = float(request.form['study_hours'])
        attendance = float(request.form['attendance'])
        marks = float(request.form['marks'])

        # Must match training features (3 values)
        data = np.array([[study_hours, attendance, marks]])
        data_scaled = scaler.transform(data)

        prediction = model.predict(data_scaled)[0]

        result = "Pass" if prediction == 1 else "Fail"

        return render_template(
            'index.html',
            prediction_text=f"Result: {result}",
            form_data={
                'study_hours': request.form['study_hours'],
                'attendance': request.form['attendance'],
                'marks': request.form['marks']
            }
        )

    except Exception as e:
        print(e)   # helps debug if error occurs
        return render_template(
            'index.html',
            prediction_text="Invalid Input",
            form_data={
                'study_hours': request.form.get('study_hours', ''),
                'attendance': request.form.get('attendance', ''),
                'marks': request.form.get('marks', '')
            }
        )

if __name__ == "__main__":
    app.run(debug=True)
