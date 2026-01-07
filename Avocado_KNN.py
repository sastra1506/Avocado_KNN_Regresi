import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score

# =====================================================
# 1. Membaca Dataset
# =====================================================
df = pd.read_csv('avocado.csv')

# =====================================================
# 2. Data Cleaning
# =====================================================
df = df.dropna(subset=['Total Volume', 'AveragePrice'])

# =====================================================
# 3. Analisis Harga Terbesar dan Terkecil
# =====================================================
max_price = df['AveragePrice'].max()
min_price = df['AveragePrice'].min()

avocado_termahal = df[df['AveragePrice'] == max_price].iloc[0]
avocado_termurah = df[df['AveragePrice'] == min_price].iloc[0]

print("=== Analisis Harga Alpukat ===")
print(f"Harga Termahal: ${max_price}")
print(f"Total Volume: {avocado_termahal['Total Volume']}")
print("-" * 30)
print(f"Harga Termurah: ${min_price}")
print(f"Total Volume: {avocado_termurah['Total Volume']}")
print("=" * 30)

# =====================================================
# 4. Visualisasi Data Awal
# =====================================================
plt.figure(figsize=(10, 6))
plt.scatter(df['Total Volume'], df['AveragePrice'], alpha=0.5)
plt.xlabel('Total Volume')
plt.ylabel('Average Price')
plt.title('Hubungan Total Volume dan Harga Alpukat')
plt.grid(True)
plt.show()

# =====================================================
# 5. Persiapan Data (Digunakan oleh Regresi & KNN)
# =====================================================
X = df[['Total Volume']]
y = df['AveragePrice']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =====================================================
# ================= REGRESI LINIER ====================
# =====================================================
print("\n=== MODEL REGRESI LINIER ===")

reg_model = LinearRegression()
reg_model.fit(X_train, y_train)

# Prediksi
y_pred_reg = reg_model.predict(X_test)

# Evaluasi
r2_reg = reg_model.score(X_test, y_test)
print(f"R-squared Regresi Linier: {r2_reg:.4f}")

# Prediksi Baru (Regresi)
volume_pred = [[500000], [1000000]]
pred_price_reg = reg_model.predict(volume_pred)

print("Prediksi Regresi Linier:")
print(f"Volume 500.000 → ${pred_price_reg[0]:.2f}")
print(f"Volume 1.000.000 → ${pred_price_reg[1]:.2f}")

# =====================================================
# ====================== KNN ==========================
# =====================================================
print("\n=== MODEL K-NEAREST NEIGHBOR (KNN) ===")

knn_model = KNeighborsRegressor(n_neighbors=5)
knn_model.fit(X_train, y_train)

# Prediksi
y_pred_knn = knn_model.predict(X_test)

# Evaluasi
r2_knn = r2_score(y_test, y_pred_knn)
print(f"R-squared KNN: {r2_knn:.4f}")

# Visualisasi KNN
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, alpha=0.5, label='Data Asli')
plt.scatter(X_test, y_pred_knn, color='green', alpha=0.5, label='Prediksi KNN')
plt.xlabel('Total Volume')
plt.ylabel('Average Price')
plt.title('KNN: Prediksi Harga Alpukat')
plt.legend()
plt.grid(True)
plt.show()

# Prediksi Baru (KNN)
pred_price_knn = knn_model.predict(volume_pred)

print("Prediksi KNN:")
print(f"Volume 500.000 → ${pred_price_knn[0]:.2f}")
print(f"Volume 1.000.000 → ${pred_price_knn[1]:.2f}")
