import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np

# 1. Membaca file CSV
df = pd.read_csv('avocado.csv')

# 2. Pembersihan Data (Data Cleaning)
df = df.dropna(subset=['Total Volume', 'AveragePrice'])

# 3. Analisis Harga Terbesar dan Terkecil
max_price = df['AveragePrice'].max()
min_price = df['AveragePrice'].min()

# Mencari data dengan harga tersebut
avocado_termahal = df[df['AveragePrice'] == max_price].iloc[0]
avocado_termurah = df[df['AveragePrice'] == min_price].iloc[0]

print("=== Analisis Harga Alpukat ===")
print(f"Harga Termahal: ${max_price}")
print(f"Detail Data Termahal: Total Volume {avocado_termahal['Total Volume']}")
print("-" * 30)
print(f"Harga Termurah: ${min_price}")
print(f"Detail Data Termurah: Total Volume {avocado_termurah['Total Volume']}")
print("=" * 30)

# 4. Visualisasi Data
plt.figure(figsize=(10, 6))
plt.scatter(df['Total Volume'], df['AveragePrice'], alpha=0.5)
plt.xlabel('Total Volume')
plt.ylabel('Average Price')
plt.title('Hubungan antara Total Volume dan Harga Alpukat')
plt.grid(True)
plt.show()

# 5. Persiapan Data untuk Model Regresi
X = df[['Total Volume']]
y = df['AveragePrice']

# Bagi data menjadi data latih dan data uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Bangun model regresi linier
model = LinearRegression()
model.fit(X_train, y_train)

# Prediksi harga pada data uji
y_pred = model.predict(X_test)

# Evaluasi model
r_squared = model.score(X_test, y_test)
print(f"R-squared (Kekuatan hubungan Volume vs Harga): {r_squared:.4f}")

# 7. Visualisasi hasil prediksi
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, label='Data Asli (Test)', alpha=0.5)
plt.plot(X_test, y_pred, color='red', label='Garis Regresi (Prediksi)')
plt.xlabel('Total Volume')
plt.ylabel('Average Price')
plt.title('Prediksi Harga Alpukat berdasarkan Total Volume')
plt.legend()
plt.grid(True)
plt.show()

# 8. Gunakan model untuk prediksi baru
volume_to_predict = [[500000], [1000000]]
predicted_prices = model.predict(volume_to_predict)

print("=== Prediksi Harga Baru ===")
print(f"Perkiraan harga untuk volume 500.000: ${predicted_prices[0]:.2f}")
print(f"Perkiraan harga untuk volume 1.000.000: ${predicted_prices[1]:.2f}")
