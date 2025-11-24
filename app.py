import streamlit as st
import pandas as pd
import numpy as np
import pickle
import base64
import os

def get_binary_file_downloader_html(df):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()  # some strings <-> bytes conversions necessary here
    href = f'<a href="data:file/csv;base64,{b64}" download="predictions.csv">Download Predictions</a>'
    return href

st.title("Heart Disease Predictor")
tab1, tab2, tab3 = st.tabs(["Predictor", "Bulk Predict", "Model Information"])
with tab1:
    age = st.number_input("Age (years)", min_value=0, max_value=150)
    sex = st.selectbox("Sex", ["Male", "Female"])
    chest_pain = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"])
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300)
    cholesterol = st.number_input("Serum Cholesterol (mg/dl)", min_value=0, max_value=600)
    fasting_blood_sugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", ["Yes", "No"])
    resting_ecg = st.selectbox("Resting ECG Results", ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
    max_hr = st.number_input("Maximum Heart Rate Achieved", min_value=0, max_value=202)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"])
    oldpeak = st.number_input("Oldpeak (ST depression induced by exercise relative to rest)", min_value=0.0, max_value=10.0, format="%.1f")
    st_slope = st.selectbox("Slope of Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])
# Convertir les inputs catégoriels en numérique
    sex_num = 0 if sex == "Male" else 1
    chest_pain_num = ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"].index(chest_pain)
    fasting_bs_num = 1 if fasting_blood_sugar == "Yes" else 0
    restecg_num = ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"].index(resting_ecg)
    exercise_angina_num = 1 if exercise_angina == "Yes" else 0
    st_slope_num = ["Upsloping", "Flat", "Downsloping"].index(st_slope)

    # Créer DataFrame prêt pour le modèle
    input_data = pd.DataFrame({
        'age': [age],
        'sex': [sex_num],
        'chest_pain_type': [chest_pain_num],
        'resting_bp': [resting_bp],
        'Cholesterol': [cholesterol],
        'fasting_blood_sugar': [fasting_bs_num],
        'resting_ecg': [restecg_num],
        'max_hr': [max_hr],
        'exercise_angina': [exercise_angina_num],
        'oldpeak': [oldpeak],
        'st_slope': [st_slope_num]
    })

    algonames = ["Logistic Regression", "Decision Tree", "Random Forest", "Support Vector Machine", "GridRandom"]
    modelname = [
        "tree.pkl",
        "LogisticRegression.pkl",
        "RandomForest.pkl",
        "SVM.pkl",
        "griddf.pkl"
    ]

    def predict_heart_disease(data):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        local_predictions = []
        for model_name in modelname:
            model_path = os.path.join(script_dir, model_name)
            if not os.path.exists(model_path) or os.path.getsize(model_path) == 0:
                st.error(f"Model file missing or empty: {model_path}")
                local_predictions.append([None])
                continue
            try:
                with open(model_path, 'rb') as fh:
                    model = pickle.load(fh)
            except Exception as e:
                st.error(f"Failed to load model {model_path}: {type(e).__name__}: {e}")
                local_predictions.append([None])
                continue
            try:
                prediction = model.predict(data)
            except Exception as e:
                st.error(f"Model predict failed for {model_name}: {type(e).__name__}: {e}")
                local_predictions.append([None])
                continue
            local_predictions.append(prediction)
        return local_predictions
    if st.button("Submit"):
        st.subheader('Results ...')
        st.markdown("-------------------------")

        results = predict_heart_disease(input_data)

        for i in range(len(results)):
            st.subheader(algonames[i])
            res = results[i]
            if res is None or res[0] is None:
                st.write("No prediction available for this model.")
            else:
                if res[0] == 0:
                    st.write("No Heart Disease Detected")
                else:
                    st.write("Heart Disease Detected")
            st.markdown("-------------------------")

with tab2:
    st.title("Upload CSV File")
    st.subheader("Instructions to note before uploading the file :")
    st.info("""
        1. No Nan values are allowed in the CSV file.
        2. Total 11 Features in this order('age', 'sex', 'chest_pain_type', 'resting_bp', 'Cholesterol', 'fasting_blood_sugar', 'resting_ecg', 'max_hr', 'exercise_angina', 'oldpeak', 'st_slope')
        3. Check the spelling of the features names.
        4. Feature values conventions:
            - 'Age': Age of the patient [years] \n
            - 'Sex': sex of the patient (0 = male; 1 = female) \n
            - 'Chest Pain Type': chest pain type (3 = typical angina; 0 = atypical angina; 1 = non-anginal pain; 2 = asymptomatic) \n
            - 'Resting BP': resting blood pressure [mm Hg] \n
            - 'Cholesterol': serum Cholesterol [mg/dl] \n
            - 'Fasting Blood Sugar': fasting blood sugar [1 : if fastingBS > 120 mg/dl, 0 : otherwise] \n
            - 'Resting ECG': resting electrocardiographic results [0 = normal; 1 = having ST-T wave abnormality (T wave inversions and/or ST elevation or )] \n
            - 'Max HR': maximum heart rate achieved [Numeric value between 60 and 202] \n
            - 'Exercise Angina': exercise induced angina (1 = yes; 0 = no) \n
            - 'Oldpeak': oldpeak = ST [Numeric value measured in depression] \n
            - 'ST Slope': the slope of the peak exercise ST segment (0 = upsloping; 1 = flat; 2 = downsloping) \n

            """)
    
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded_file is not None:
        input_data = pd.read_csv(uploaded_file)
        model = pickle.load(open('LogisticRegression.pkl', 'rb'))

        expected_columns = ['age', 'sex', 'chest_pain_type', 'resting_bp', 'Cholesterol', 'fasting_blood_sugar', 'resting_ecg', 'max_hr', 'exercise_angina', 'oldpeak', 'st_slope']
        if set(expected_columns).issubset(input_data.columns) :
            input_data['Prediction LR'] = ''

            for i in range(len(input_data)):
                arr = input_data.iloc[i,:-1].values
                input_data['Prediction LR'][i] = model.predict([arr])[0]
            input_data.to_csv('PredictedHeartLR.csv', index=False)

            st.subheader("Predictions")
            st.write(input_data)
        #create a button to download the updated csv file
            st.markdown(get_binary_file_downloader_html(input_data), unsafe_allow_html=True)
        else:   
            st.warning("Please make sure the uploaded CSV file has the correct columns.")
    
    else:
        st.info("Upload a CSV file to get Predictions.")
    
with tab3:
    import plotly.express as px
    data ={"Decision Tree":80.97,
          "Logistic Regression":85.86,
          "Random Forest":84.23,
          "Support Vector Machine":84.22,
          "GridRF":89.75}
    Models = list(data.keys())
    Accuracies = list(data.values())
    df = pd.DataFrame(list(zip(Models, Accuracies)), columns=['Models', 'Accuracies'])
    fig = px.bar(df, y='Accuracies', x='Models')
    st.plotly_chart(fig)
