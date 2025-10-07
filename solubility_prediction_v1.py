# QSAR Project: Improving Solubility Prediction with Stacking and Feature Engineering
# This project builds on the simple QSAR by adding feature engineering (RDKit descriptors + fingerprints),
# stacking multiple models (XGBoost, SVM, Neural Net), cross-validation, and a Streamlit dashboard.
# Requirements: Install rdkit-pypi, pandas, scikit-learn, xgboost, numpy, matplotlib, streamlit, seaborn (pip install rdkit-pypi pandas scikit-learn xgboost numpy matplotlib streamlit seaborn)
# Dataset: data_clean.csv with columns: "Compound ID", "measured log(solubility:mol/L)", "ESOL predicted log(solubility:mol/L)", "SMILES"

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.DataStructs import ConvertToNumpyArray
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import seaborn as sns

# Step 1: Load the dataset
data = pd.read_csv('data_clean.csv', quotechar='"')
print("Dataset loaded. Shape:", data.shape)
print(data.head())  # Preview the first few rows

# Step 2: Advanced Preprocessing with Feature Engineering
smiles_list = data['SMILES'].tolist()
measured_sol = data['measured log(solubility:mol/L)'].tolist()

# Initialize MorganGenerator for fingerprints
mg = AllChem.GetMorganGenerator(radius=2)

# Generate fingerprints + additional RDKit descriptors (MW, LogP, TPSA)
features = []
valid_indices = []
for idx, smile in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smile)
    if mol:
        # Fingerprint
        fp = mg.GetFingerprint(mol)
        np_fp = np.zeros(1024, dtype=np.int8)
        ConvertToNumpyArray(fp, np_fp)
        
        # Descriptors
        mw = Descriptors.MolWt(mol)  # Molecular Weight
        logp = Descriptors.MolLogP(mol)  # LogP
        tpsa = Descriptors.TPSA(mol)  # Topological Polar Surface Area
        
        # Combine fingerprint and descriptors
        combined_feature = np.concatenate([np_fp, [mw, logp, tpsa]])
        
        features.append(combined_feature)
        valid_indices.append(idx)
    else:
        print(f"Invalid SMILES at index {idx}: {smile}")

# Filter measured_sol to match valid features
measured_sol = [measured_sol[i] for i in valid_indices]

# Convert to numpy arrays and extract descriptors for correlation
X = np.array(features)
y = np.array(measured_sol)

# Extract descriptors for correlation heatmap
descriptors_df = pd.DataFrame({
    'MW': [x[1024] for x in features],
    'LogP': [x[1025] for x in features],
    'TPSA': [x[1026] for x in features],
    'Solubility': y
})

print("Features shape (with descriptors):", X.shape)
print("Target shape:", y.shape)

# Step 3: Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train size:", X_train.shape[0])
print("Test size:", X_test.shape[0])

# Step 4: Model Stacking
# Base models: XGBoost, SVM, Neural Net
base_models = [
    ('xgb', XGBRegressor(n_estimators=100, random_state=42)),
    ('svm', SVR(kernel='rbf')),
    ('nn', MLPRegressor(hidden_layer_sizes=(100,), max_iter=500, random_state=42))
]

# Meta-model: Linear Regression
stacking_model = StackingRegressor(estimators=base_models, final_estimator=LinearRegression())

# Train the stacking model
stacking_model.fit(X_train, y_train)
print("Stacking model trained.")

# Step 5: Evaluation with Cross-Validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_rmse = np.sqrt(-cross_val_score(stacking_model, X_train, y_train, cv=kf, scoring='neg_mean_squared_error'))
cv_r2 = cross_val_score(stacking_model, X_train, y_train, cv=kf, scoring='r2')

print(f"Cross-Validation RMSE: {cv_rmse.mean():.4f} (+/- {cv_rmse.std():.4f})")
print(f"Cross-Validation R²: {cv_r2.mean():.4f} (+/- {cv_r2.std():.4f})")

# Predict on test set
y_pred = stacking_model.predict(X_test)

# Test metrics
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_r2 = r2_score(y_test, y_pred)
print(f"Test RMSE: {test_rmse:.4f}")
print(f"Test R²: {test_r2:.4f}")

# Compare with ESOL on full data
esol_pred = data['ESOL predicted log(solubility:mol/L)'].tolist()
esol_pred = [esol_pred[i] for i in valid_indices]
esol_rmse = np.sqrt(mean_squared_error(y, esol_pred))
esol_r2 = r2_score(y, esol_pred)
print(f"ESOL RMSE: {esol_rmse:.4f}")
print(f"ESOL R²: {esol_r2:.4f}")

# Step 6: Feature Importance Analysis with Additional Visualizations
# Use XGBoost from stacking for importance
xgb_model = stacking_model.named_estimators_['xgb']
importances = xgb_model.feature_importances_
feature_indices = np.argsort(importances)[::-1]

# Plot top 20 features
top_n = 20
plt.figure(figsize=(12, 8))
plt.bar(range(top_n), importances[feature_indices[:top_n]])
plt.xticks(range(top_n), [f"Feature {i}" for i in feature_indices[:top_n]], rotation=90)
plt.xlabel('Feature Index (0-1023: Fingerprints, 1024: MW, 1025: LogP, 1026: TPSA)')
plt.ylabel('Importance')
plt.title('Top 20 Feature Importances (XGBoost)')
plt.tight_layout()
plt.savefig('feature_importance_stacked.png')  # Save the figure
st.pyplot(plt)  # Display in Streamlit
st.caption('feature_importance_stacked')  # Add caption separately

# Step 6.1: Actual vs Predicted Plot with Regression Line
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue', label='Predictions')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', label='Ideal')
coefficients = np.polyfit(y_test, y_pred, 1)
polynomial = np.poly1d(coefficients)
plt.plot(y_test, polynomial(y_test), 'g-', label=f'Regression (R²={test_r2:.4f})')
plt.xlabel('Actual log(Solubility)')
plt.ylabel('Predicted log(Solubility)')
plt.title('Actual vs Predicted Solubility with Regression Line')
plt.legend()
plt.grid(True)
plt.savefig('actual_vs_predicted_regression.png')  # Save the figure
st.pyplot(plt)  # Display in Streamlit
st.caption('actual_vs_predicted_regression')  # Add caption separately

# Step 6.2: Residual Plot
residuals = y_test - y_pred
plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals, alpha=0.5, color='purple')
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted log(Solubility)')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.grid(True)
plt.savefig('residual_plot.png')  # Save the figure
st.pyplot(plt)  # Display in Streamlit
st.caption('residual_plot')  # Add caption separately

# Step 6.3: Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(descriptors_df.corr(), annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation Heatmap of Descriptors and Solubility')
plt.savefig('correlation_heatmap.png')  # Save the figure
st.pyplot(plt)  # Display in Streamlit
st.caption('correlation_heatmap')  # Add caption separately

# Step 6.4: Distribution of Solubility
plt.figure(figsize=(8, 6))
sns.histplot(y, bins=30, kde=True, color='green')
plt.xlabel('log(Solubility)')
plt.ylabel('Frequency')
plt.title('Distribution of Solubility Values')
plt.grid(True)
plt.savefig('solubility_distribution.png')  # Save the figure
st.pyplot(plt)  # Display in Streamlit
st.caption('solubility_distribution')  # Add caption separately

# Step 7: Streamlit Dashboard (run with `streamlit run this_file.py`)
def predict_solubility(smiles, model):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        fp = mg.GetFingerprint(mol)
        np_fp = np.zeros(1024, dtype=np.int8)
        ConvertToNumpyArray(fp, np_fp)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        combined = np.concatenate([np_fp, [mw, logp, tpsa]])
        pred = model.predict([combined])[0]
        return pred
    else:
        return None

st.title("Solubility Prediction Dashboard")
user_smiles = st.text_input("Enter SMILES string:")
if st.button("Predict"):
    if user_smiles:
        pred = predict_solubility(user_smiles, stacking_model)
        if pred is not None:
            st.success(f"Predicted log(Solubility): {pred:.4f}")
        else:
            st.error("Invalid SMILES.")
    else:
        st.warning("Please enter a SMILES string.")

# Step 8: Predict for a new molecule (console example)
new_smile = 'CC(=O)NC1=CC=C(O)C=C1'  # Acetaminophen
new_pred = predict_solubility(new_smile, stacking_model)
print(f"Predicted log(Solubility) for {new_smile}: {new_pred:.4f}")