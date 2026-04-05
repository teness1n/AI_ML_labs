import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt

# датасет Fish market https://www.kaggle.com/datasets/vipullrathod/fish-market

df = pd.read_csv('Fish.csv')

median_weight = df['Weight'].median()
df['big'] = (df['Weight'] > median_weight).astype(int)

X = df.drop(['Weight', 'big'], axis=1)
y = df['big']

X = pd.get_dummies(X, columns = ['Species'], drop_first = True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

model = DecisionTreeClassifier(max_depth = 5, min_samples_leaf = 3, random_state = 42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]


print(f"Точность (accuracy): {model.score(X_test, y_test):.3f}")

print(classification_report(y_test, y_pred, target_names=['мелкая', 'крупная']))

cm = confusion_matrix(y_test, y_pred)
print("Матрица ошибок:")
print(f"мелкая:     {cm[0,0]:3d}    {cm[0,1]:3d}")
print(f"крупная:    {cm[1,0]:3d}    {cm[1,1]:3d}")

fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, linewidth=2, label=f'AUC = {roc_auc:.3f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-кривая')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

print(f"AUC = {roc_auc:.3f}")