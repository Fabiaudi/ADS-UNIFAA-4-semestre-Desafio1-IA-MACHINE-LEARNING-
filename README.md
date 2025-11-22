# 📘 Machine Learning Supervisionado – Classificação de Câncer de Mama (Breast Cancer Wisconsin)

Este projeto utiliza técnicas de **aprendizado supervisionado** em Python para construir um modelo capaz de **classificar tumores de mama** como **benignos** ou **malignos**, utilizando o dataset **Breast Cancer Wisconsin** disponível na biblioteca *scikit-learn*.

O objetivo é realizar um fluxo completo de Machine Learning:

- Escolha do dataset  
- Análise exploratória  
- Pré-processamento  
- Treinamento usando algoritmo supervisionado  
- Avaliação com conjunto de teste  
- Interpretação dos resultados e métricas  

---

## 📂 1. Dataset Utilizado

O dataset **Breast Cancer Wisconsin** contém medições reais de tumores, como:

- raio médio  
- concavidade  
- textura  
- simetria  
- compacidade  

Cada amostra é rotulada como:

- **0 = malignant (maligno)**  
- **1 = benign (benigno)**  

---

## 🎯 2. Objetivo do Modelo

Treinar um classificador supervisionado capaz de **prever se um tumor é benigno ou maligno**, com base nas características presentes no dataset.

---

## 🔧 3. Tecnologias Utilizadas

- **Python 3**
- **Pandas**
- **Scikit-Learn**
- **Matplotlib**
- **Seaborn**
- **RandomForestClassifier**
- **StandardScaler**

---

## 📁 4. Estrutura do Projeto

```
ml-supervisionado-breast-cancer/
│
├── src/
│   └── main.py
│
├── README.md
├── requirements.txt
└── venv/   (não vai para o GitHub)
```

---

## 🧪 5. Etapas do Projeto

### ✔️ 5.1 Carregamento do Dataset

```python
from sklearn.datasets import load_breast_cancer
import pandas as pd

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target
```

### ✔️ 5.2 Análise Exploratória

```python
print(df.head())
print(df.describe())
print(df['target'].value_counts())
```

### ✔️ 5.3 Pré-processamento

```python
X = df.drop('target', axis=1)
y = df['target']
```

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### ✔️ 5.4 Treinamento do Modelo

```python
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)
```

### ✔️ 5.5 Avaliação do Modelo

```python
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
y_pred = model.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)
print("Acurácia:", acc)

print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
```

---

## 📊 6. Resultados Obtidos

### ✔️ Acurácia aproximada

**~96%**

### ✔️ Matriz de Confusão

|                      | Predito Maligno | Predito Benigno |
|----------------------|------------------|------------------|
| **Real Maligno**     | 40               | 3               |
| **Real Benigno**     | 1                | 70              |

---

## 💾 7. Como Rodar o Projeto

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/main.py
```

---

## 📌 8. requirements.txt

```
pandas
scikit-learn
matplotlib
seaborn
```

---

## 🧑‍🏫 9. Conclusão

Projeto completo de aprendizado supervisionado com alta acurácia (~96%) e uso de boas práticas de Machine Learning.
