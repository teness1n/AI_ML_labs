import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# датасет Fish market https://www.kaggle.com/datasets/vipullrathod/fish-market

df = pd.read_csv('Fish.csv')
df = df[df['Weight'] > 0]

X = df.drop(['Weight', 'Species'], axis=1)
y = df['Weight']

y_log = np.log(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

y_train_log = np.log(y_train)
y_test_log = np.log(y_test)

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_poly)
X_test_scaled = scaler.transform(X_test_poly)

model = LinearRegression()
model.fit(X_train_scaled, y_train_log)

y_pred_log = model.predict(X_test_scaled)
y_pred = np.exp(y_pred_log)

r2 = r2_score(y_test, y_pred)
print(f'R²: {r2:.4f}')

abs_errors = np.abs(y_test - y_pred)
rel_errors = abs_errors / y_test * 100

mask1 = y_test < 200
mask2 = (y_test >= 200) & (y_test < 500)
mask3 = (y_test >= 500) & (y_test < 1000)
mask4 = y_test >= 1000

if mask1.sum() > 0:
    print(f'\nМелкая рыба (< 200г):')
    print(f'  Средняя абсолютная ошибка: {abs_errors[mask1].mean():.2f} г')
    print(f'  Средняя относительная ошибка: {rel_errors[mask1].mean():.1f}%')

if mask2.sum() > 0:
    print(f'\nСредняя рыба (200-500г):')
    print(f'  Средняя абсолютная ошибка: {abs_errors[mask2].mean():.2f} г')
    print(f'  Средняя относительная ошибка: {rel_errors[mask2].mean():.1f}%')

if mask3.sum() > 0:
    print(f'\nКрупная рыба (500-1000г):')
    print(f'  Средняя абсолютная ошибка: {abs_errors[mask3].mean():.2f} г')
    print(f'  Средняя относительная ошибка: {rel_errors[mask3].mean():.1f}%')

if mask4.sum() > 0:
    print(f'\nОчень крупная (> 1000г):')
    print(f'  Средняя абсолютная ошибка: {abs_errors[mask4].mean():.2f} г')
    print(f'  Средняя относительная ошибка: {rel_errors[mask4].mean():.1f}%')