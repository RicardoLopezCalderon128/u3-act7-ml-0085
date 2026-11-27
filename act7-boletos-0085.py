
# =====================================================
# Ricardo Lopez NC 0085
# =====================================================
# EJEMPLO 2: Predicción del PRECIO DE UN BOLETO DE AVIÓN
# a partir de los DÍAS DE ANTICIPACIÓN DE COMPRA
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (30 registros de compra)
np.random.seed(7)

dias_anticipacion = np.arange(1, 31).reshape(-1, 1)

# Precio base: los boletos comprados con poca anticipación
# suelen ser más caros.
# El precio disminuye conforme aumenta la anticipación
# de compra, agregando un poco de variación aleatoria.

precios = 8000 - 120 * dias_anticipacion.flatten() + np.random.normal(0, 400, 30)

# Evitar precios negativos
precios = np.maximum(precios, 1000)

datos = pd.DataFrame({
    'Dias_Anticipacion': dias_anticipacion.flatten(),
    'Precio_Boleto': precios
})

print("📊 Primeros 5 registros de boletos de avión: Ricardo 0085")
print(datos.head())

# 3️⃣ SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Dias_Anticipacion']]
y = datos['Precio_Boleto']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ PREDECIR
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 MSE: {mse:.2f}")
print(f"📈 R²: {r2:.3f}")

print(f"📐 Fórmula: Precio = {modelo.intercept_:.2f} + "
      f"({modelo.coef_[0]:.3f} * Días de anticipación)")

# 7️⃣ PREDECIR DÍAS FUTUROS (31 al 40)
dias_futuros = np.arange(31, 41).reshape(-1, 1)
precios_futuros = modelo.predict(dias_futuros)

print("\n🔮 Predicción del precio de boletos para los próximos 10 días: Ricardo 0085")
for d, p in zip(dias_futuros.flatten(), precios_futuros):
    print(f"   {d:2d} días de anticipación → ${p:.2f} MXN")

# 8️⃣ VISUALIZAR
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos históricos
sns.scatterplot(
    x=X_train['Dias_Anticipacion'],
    y=y_train,
    color='dodgerblue',
    s=80,
    label='Entrenamiento'
)

sns.scatterplot(
    x=X_test['Dias_Anticipacion'],
    y=y_test,
    color='crimson',
    s=100,
    marker='X',
    label='Prueba'
)

# Línea de tendencia histórica
x_linea = np.arange(1, 31).reshape(-1, 1)
y_linea = modelo.predict(x_linea)

plt.plot(
    x_linea,
    y_linea,
    color='green',
    linewidth=2,
    label='Modelo (histórico)'
)

# Predicción futura (zona punteada)
plt.plot(
    dias_futuros,
    precios_futuros,
    color='purple',
    linewidth=2,
    linestyle='--',
    marker='o',
    label='Predicción futura'
)

plt.title(
    '✈️ Predicción del Precio de Boletos de Avión Ricardo lopez 0085',
    fontsize=14,
    fontweight='bold'
)

plt.xlabel('Días de anticipación de compra')
plt.ylabel('Precio del boleto (MXN)')
plt.legend()
plt.tight_layout()
plt.show()

# =====================================================
# Ricardo Lopez NC 0085
# =====================================================
