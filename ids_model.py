import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Sample dataset (simplified)
data = {
    'duration': [10, 200, 30, 400, 20],
    'src_bytes': [100, 5000, 150, 7000, 120],
    'dst_bytes': [50, 2000, 80, 3000, 60],
    'label': [0, 1, 0, 1, 0]  # 0 = Normal, 1 = Attack
}

df = pd.DataFrame(data)

X = df.drop('label', axis=1)
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print("Classification Report:\\n", classification_report(y_test, predictions))
