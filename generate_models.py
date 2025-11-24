import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

print("\n=== Loading Dataset ===")
df = pd.read_csv("heart.csv")

# Renommer les colonnes si nécessaire
df.columns = ['age','sex','chest_pain_type','resting_bp','cholestrol',
              'fasting_blood_sugar','resting_ecg','max_hr','exercise_angina',
              'oldpeak','st_slope','target']

print("\n=== Converting Categorical Columns ===")

# Mapping automatique pour éviter les erreurs
df['sex'] = df['sex'].map({'M':0, 'F':1})

df['chest_pain_type'] = df['chest_pain_type'].map({
    'TA':0,   # Typical Angina
    'ATA':1,  # Atypical Angina
    'NAP':2,  # Non-Anginal Pain
    'ASY':3   # Asymptomatic
})

df['fasting_blood_sugar'] = df['fasting_blood_sugar'].map({
    0:0, 1:1, 'Y':1, 'N':0
})

df['resting_ecg'] = df['resting_ecg'].map({
    'Normal':0,
    'ST':1,
    'LVH':2
})

df['exercise_angina'] = df['exercise_angina'].map({'N':0, 'Y':1})

df['st_slope'] = df['st_slope'].map({
    'Up':0,
    'Flat':1,
    'Down':2
})

# Vérifie qu’il n’y a plus de valeurs textuelles
if df.select_dtypes(include='object').shape[1] > 0:
    print("ATTENTION : Il reste des colonnes textuelles")
    print(df.select_dtypes(include='object').columns)
    exit()

print("Categorical conversion ✔")

# Features + target
X = df.drop("target", axis=1)
y = df["target"]

# Scale continuous features
scaler = StandardScaler()
X_scaled = X.copy()
X_scaled[['age','resting_bp','cholestrol','max_hr','oldpeak']] = scaler.fit_transform(
    X_scaled[['age','resting_bp','cholestrol','max_hr','oldpeak']]
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("\n=== Training Models ===")

# 1 Decision Tree
dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)
pickle.dump(dt, open("tree.pkl", "wb"))
print("tree.pkl saved ✔")

# 2 Logistic Regression
lr = LogisticRegression(max_iter=2000)
lr.fit(X_train, y_train)
pickle.dump(lr, open("LogisticRegression.pkl", "wb"))
print("LogisticRegression.pkl saved ✔")

# 3 Random Forest
rf = RandomForestClassifier(n_estimators=200)
rf.fit(X_train, y_train)
pickle.dump(rf, open("RandomForest.pkl", "wb"))
print("RandomForest.pkl saved ✔")

# 4 SVM
svm = SVC(kernel="rbf", probability=True)
svm.fit(X_train, y_train)
pickle.dump(svm, open("SVM.pkl", "wb"))
print("SVM.pkl saved ✔")

# 5 GridSearch RF
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [4, 6, 8]
}
grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=3)
grid.fit(X_train, y_train)
pickle.dump(grid, open("griddf.pkl", "wb"))
print("griddf.pkl saved ✔")

print("\n=== ALL MODELS GENERATED SUCCESSFULLY ===")
