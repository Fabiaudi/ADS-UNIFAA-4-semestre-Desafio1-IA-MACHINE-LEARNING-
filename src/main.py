# src/main.py

# ============================
# 1) IMPORTAÇÃO DE BIBLIOTECAS
# ============================

# Manipulação de dados (similar ao uso de listas/tabelas em Java, mas mais poderoso)
import pandas as pd

# Dataset e ferramentas de machine learning
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# Pré-processamento (opcional aqui, mas importante em geral)
from sklearn.preprocessing import StandardScaler

# Modelo supervisionado (não é rede neural!)
from sklearn.ensemble import RandomForestClassifier

# Métricas de avaliação
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Visualização (para gráficos)
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    # ============================
    # 2) CARREGAR O DATASET
    # ============================

    # Carrega o dataset de câncer de mama direto do scikit-learn
    data = load_breast_cancer()

    # data.data -> features (X)
    # data.target -> rótulos (y: 0 = maligno, 1 = benigno)
    # data.feature_names -> nomes das colunas
    # data.target_names -> nomes dos rótulos

    # Transformamos em DataFrame do pandas para facilitar a análise
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target  # adiciona coluna com o rótulo

    print("Primeiras linhas do dataset:")
    print(df.head())
    print("\nDescrição rápida do dataset:")
    print(df.describe())
    print("\nContagem de classes (0 = maligno, 1 = benigno):")
    print(df['target'].value_counts())

    # ============================
    # 3) DEFINIR FEATURES (X) E ALVO (y)
    # ============================

    # X: todas as colunas menos 'target'
    X = df.drop('target', axis=1)
    # y: apenas a coluna 'target'
    y = df['target']

    # ============================
    # 4) DIVIDIR EM TREINO E TESTE
    # ============================

    # test_size=0.2 -> 20% dos dados para teste
    # random_state=42 -> só para ter reprodutibilidade (como seed em Java)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"\nTamanho treino: {X_train.shape[0]} amostras")
    print(f"Tamanho teste: {X_test.shape[0]} amostras")

    # ============================
    # 5) PRÉ-PROCESSAMENTO (ESCALONAMENTO)
    # ============================

    # Muitos modelos se beneficiam de features escalonadas.
    # RandomForest não exige tanto, mas vamos usar para fins didáticos.
    scaler = StandardScaler()

    # Ajusta o scaler nos dados de treino e transforma
    X_train_scaled = scaler.fit_transform(X_train)
    # Usa o mesmo ajuste para transformar o conjunto de teste
    X_test_scaled = scaler.transform(X_test)

    # ============================
    # 6) TREINAR O MODELO SUPERVISIONADO
    # ============================

    # Aqui você pode trocar o modelo se quiser testar outros (SVM, LogisticRegression etc.)
    model = RandomForestClassifier(
        n_estimators=100,      # número de árvores
        random_state=42
    )

    # Treinamento (em Java você pensaria: model.train(X_train, y_train))
    model.fit(X_train_scaled, y_train)

    # ============================
    # 7) AVALIAR O MODELO
    # ============================

    # Faz previsões no conjunto de teste
    y_pred = model.predict(X_test_scaled)

    # Calcula acurácia
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAcurácia no conjunto de teste: {acc:.4f}")

    # Relatório de classificação (precision, recall, f1-score)
    print("\nRelatório de classificação:")
    print(classification_report(y_test, y_pred, target_names=data.target_names))

    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    print("\nMatriz de confusão:")
    print(cm)

    # ============================
    # 8) VISUALIZAÇÃO DA MATRIZ DE CONFUSÃO
    # ============================

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=data.target_names,
                yticklabels=data.target_names)
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.title("Matriz de Confusão - RandomForest (Câncer de Mama)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
