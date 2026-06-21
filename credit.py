import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# Load Dataset
df = pd.read_csv("credit_data.csv")

# Features and Target
X = df.drop("Creditworthy", axis=1)
y = df["Creditworthy"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# ---------------------------
# Graph 1: Class Distribution
# ---------------------------
plt.figure(figsize=(6,4))
df["Creditworthy"].value_counts().plot(kind="bar")
plt.title("Creditworthy Distribution")
plt.xlabel("Creditworthy")
plt.ylabel("Count")
plt.show()

# ---------------------------
# Graph 2: Feature Importance
# ---------------------------
importance = model.feature_importances_

feature_importance = pd.Series(
    importance,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(8,5))
feature_importance.plot(kind="bar")
plt.title("Feature Importance")
plt.ylabel("Importance Score")
plt.show()

# ---------------------------
# Graph 3: Confusion Matrix
# ---------------------------
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()
plt.title("Confusion Matrix")
plt.show()

# ---------------------------
# Graph 4: Accuracy Chart
# ---------------------------
plt.figure(figsize=(5,4))
plt.bar(["Random Forest"], [accuracy * 100])
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy")
plt.show()

# Sample Prediction
sample = [[50000, 2, 700, 5]]

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Credit Approved")
else:
    print("Credit Rejected")