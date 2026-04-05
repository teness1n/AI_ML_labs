import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# датасет mushrooms https://www.kaggle.com/datasets/uciml/mushroom-classification

df = pd.read_csv('mushrooms.csv')

df['is_edible'] = (df['class'] == 'e').astype(int)
df = df.drop('class', axis=1)

X = pd.get_dummies(df.drop('is_edible', axis=1), drop_first=True)
y = df['is_edible']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


print(f"Accuracy = {accuracy_score(y_test, y_pred):.3f}")

print(classification_report(y_test, y_pred, target_names=['ядовитый', 'съедобный']))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt='d', cmap='bwr')
plt.title('Confusion matrix')
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.show()