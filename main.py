# ============================
# main.py - Student Dropout Prediction with SVM
# ============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA

# ----------------------------
# 1. Load Dataset
# ----------------------------
data = pd.read_csv("students.csv")  # <-- YOUR FILE NAME HERE
print("Dataset loaded successfully!")
print("Shape:", data.shape)
print(data.head())

# ----------------------------
# 2. Encode target variable
# ----------------------------
le = LabelEncoder()
data['target'] = le.fit_transform(data['target'])  # make sure column is 'target'

# ----------------------------
# 3. Split Features & Target
# ----------------------------
X = data.drop('target', axis=1)
y = data['target']

# Convert categorical features to numeric
X = pd.get_dummies(X)

# Scale features for SVM
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ----------------------------
# 4. Train SVM
# ----------------------------
svm_model = SVC(kernel='rbf', C=1.0, gamma='scale')
svm_model.fit(X_train, y_train)

# Predict
y_pred = svm_model.predict(X_test)

# ----------------------------
# 5. Evaluation
# ----------------------------
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ----------------------------
# 6. PCA for 2D Visualization
# ----------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_train)

svm_pca = SVC(kernel='rbf', C=1.0, gamma='scale')
svm_pca.fit(X_pca, y_train)

# Create meshgrid
x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

Z = svm_pca.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plot PCA SVM decision boundary
plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')

sns.scatterplot(
    x=X_pca[:, 0],
    y=X_pca[:, 1],
    hue=le.inverse_transform(y_train),
    palette='Set1',
    edgecolor='k'
)

plt.title("SVM Decision Boundary (PCA Reduced Data)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Student Status")
plt.show()
