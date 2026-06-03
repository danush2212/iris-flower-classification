import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================
# 1. Load Dataset
# ==========================
df = pd.read_csv("IRIS.csv")

print("=" * 50)
print("IRIS FLOWER CLASSIFICATION")
print("=" * 50)

# Display first 5 rows
print("\nDataset Preview:")
print(df.head())

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# ==========================
# 2. Prepare Data
# ==========================
X = df.drop("species", axis=1)
y = df["species"]

# Convert species names into numbers
encoder = LabelEncoder()
y = encoder.fit_transform(y)

print("\nSpecies Mapping:")
for i, species in enumerate(encoder.classes_):
    print(f"{i} --> {species}")

# ==========================
# 3. Split Dataset
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================
# 4. Train Model
# ==========================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================
# 5. Predictions
# ==========================
y_pred = model.predict(X_test)

# ==========================
# 6. Evaluation
# ==========================
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_
))

# ==========================
# 7. Confusion Matrix
# ==========================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# ==========================
# 8. Feature Importance
# ==========================
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nFeature Importance:")
print(feature_importance)

# Plot Feature Importance
plt.figure(figsize=(6, 4))
plt.bar(
    feature_importance['Feature'],
    feature_importance['Importance']
)
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()

# ==========================
# 9. Test Prediction
# ==========================
sample = pd.DataFrame({
    'sepal_length': [5.1],
    'sepal_width': [3.5],
    'petal_length': [1.4],
    'petal_width': [0.2]
})

prediction = model.predict(sample)

print("\nSample Flower Measurements:")
print(sample)

print(
    "\nPredicted Species:",
    encoder.inverse_transform(prediction)[0]
)

print("\nProject Executed Successfully!")