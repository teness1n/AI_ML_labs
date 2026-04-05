import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve, auc, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# датасет winequality-red https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009/data

df = pd.read_csv('winequality-red.csv')

df['recommend'] = (df['quality'] >= 7).astype(int)

X = df.drop(['quality', 'recommend'], axis=1)
y = df['recommend']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = DecisionTreeClassifier(
    max_depth= 8,
    min_samples_leaf=2,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print(f"Точность (accuracy): {model.score(X_test, y_test):.3f}")
print(classification_report(y_test, y_pred, target_names=['не советуем', 'советуем']))

cm = confusion_matrix(y_test, y_pred)
print("Матрица ошибок:")
print(f"не советуем: {cm[0,0]:4d}  {cm[0,1]:4d}")
print(f"советуем:    {cm[1,0]:4d}  {cm[1,1]:4d}")

fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Случайная модель')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-кривая: рекомендуем vs не рекомендуем')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

print(f"AUC = {roc_auc:.3f}")