import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import pickle

# 📂 Load the dataset
csv_path = r"C:\Users\HomePC\.cache\kagglehub\datasets\uciml\pima-indians-diabetes-database\versions\1\diabetes.csv"
df = pd.read_csv(csv_path)

# 📊 Preview the dataset
print("Dataset Preview:")
print(df.head())

# 🔍 Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 🧠 Dataset structure
print("\nDataset Info:")
print(df.info())

# 📈 Summary statistics
print("\nStatistical Summary:")
print(df.describe())

# 🧪 Split features and target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# 🔀 Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ⚙️ Train the Logistic Regression model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 🎯 Make predictions
y_pred = model.predict(X_test)

# ✅ Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 📊 Confusion Matrix Heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# 📊 Feature Importance from Logistic Regression
features = X.columns
coefficients = model.coef_[0]

plt.figure(figsize=(8, 6))
sns.barplot(x=coefficients, y=features)
plt.title("Feature Importance - Logistic Regression")
plt.xlabel("Coefficient Value")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# 📊 Class distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Outcome', data=df)
plt.title('Class Distribution (Diabetes Presence)')
plt.xlabel('Outcome (0 = No Diabetes, 1 = Diabetes)')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# 📊 Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.show()

# 💾 Save the trained model (both methods)
joblib.dump(model, 'diabetes_model.pkl')
with open('diabetes_model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("✅ Model saved as diabetes_model.pkl")



