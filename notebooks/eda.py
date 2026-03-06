import pandas as pd
#loading dataset
df = pd.read_csv("data/german_credit_data.csv")
print("Dataset shape: ", df.shape)
print("\n-----Columns-----")
print(df.columns)
print("\n-----First rows-----")
print(df.head())
#after loading datasets
print(df.dtypes)
print(df.isnull().sum())
print(df['kredit'].value_counts())
X = df.drop('kredit', axis=1) #feature variable
y = df['kredit'] #target variable

#checking the number of unique values
for col in X.columns:
    print(col, X[col].nunique())
categorical_ohe_cols = ['moral', 'verw', 'sparkont', 'famges', 'buerge', 'verm',
                        'weitkred', 'wohn', 'bishkred', 'beruf', 'pers', 'telef', 'gastarb', 'laufkont']
numeric_cols = ['hoehe', 'alter', 'laufzeit']
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Columns
categorical_ohe_cols = ['moral', 'verw', 'sparkont', 'famges', 'buerge', 'verm',
                        'weitkred', 'wohn', 'bishkred', 'beruf', 'pers', 'telef', 'gastarb', 'laufkont']
integer_cols = ['beszeit', 'rate', 'wohnzeit']
numeric_cols = ['hoehe', 'alter', 'laufzeit']

# Preprocessor
preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numeric_cols),
    ('cat', OneHotEncoder(drop='first'), categorical_ohe_cols)  # drop='first' avoids dummy variable trap
])

#splitting dataset: split 80% train, 20% test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Train shape: ", X_train.shape)
print("Test shape: ", X_test.shape)
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
#Define Pipeline
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestClassifier(random_state=42))
])
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
from sklearn.metrics import classification_report, confusion_matrix
print("Confusion Matrix: \n", confusion_matrix(y_test, y_pred))
print("\n Classification Report:\n", classification_report(y_test, y_pred))

import matplotlib.pyplot as plt
import numpy as np
ohe_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_ohe_cols)
all_features = np.concatenate([numeric_cols, ohe_features, integer_cols])

importances = pipeline.named_steps['model'].feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10,6))
plt.title("Top 15 Feature Importances")
plt.barh(range(15), importances[indices][:15][::-1], align='center')
plt.yticks(range(15), [all_features[i] for i in indices][:15][::-1])
plt.xlabel("Importance")
plt.show()

import joblib
joblib.dump(pipeline, "credit_risk_model.pkl")
print("Model successfully saved")