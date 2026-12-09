# ============================================================
# EXERCICE 3 : IMPLÉMENTATION RNA SUR TENSORFLOW
# Dataset : Spambase
# ============================================================

# Installation des bibliothèques si nécessaire :
# pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn tensorflow

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# ============================================================
# 1. TÉLÉCHARGEMENT / CHARGEMENT DU DATASET
# ============================================================

# Le fichier téléchargé depuis Kaggle doit être placé
# dans le même dossier que ce programme.
#
# Exemple :
# spambase.csv

df = pd.read_csv("/home/oussama/Documents/TP_data_minin/DL/spambase.csv")

print("=" * 60)
print("1. INFORMATIONS SUR LE DATASET")
print("=" * 60)

print("Dimensions du dataset :", df.shape)
print("\nPremières lignes :")
print(df.head())

print("\nNoms des colonnes :")
print(df.columns.tolist())


# ============================================================
# 2. PRÉ-TRAITEMENT
# ============================================================

# ------------------------------------------------------------
# 2.a. Vérifier si le dataset est équilibré
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("2.a. ÉQUILIBRE DES CLASSES")
print("=" * 60)

# Vérifier le nom de la colonne cible
# Dans certains fichiers Kaggle, elle peut être appelée
# "Class", "class" ou "spam".

if "Class" in df.columns:
    target_column = "Class"
elif "class" in df.columns:
    target_column = "class"
elif "spam" in df.columns:
    target_column = "spam"
else:
    # Si aucune colonne n'est détectée automatiquement,
    # la dernière colonne est considérée comme la cible.
    target_column = df.columns[-1]

print("Variable cible :", target_column)

print("\nNombre d'exemples par classe :")
print(df[target_column].value_counts())

print("\nPourcentage par classe :")
print(df[target_column].value_counts(normalize=True) * 100)


# Visualisation de l'équilibre des classes

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x=target_column
)

plt.title("Distribution des classes")
plt.xlabel("Classe")
plt.ylabel("Nombre d'exemples")
plt.show()


# ------------------------------------------------------------
# Détermination de l'équilibre
# ------------------------------------------------------------

class_counts = df[target_column].value_counts()

minority_ratio = class_counts.min() / class_counts.max()

print("\nRatio classe minoritaire / classe majoritaire :",
      round(minority_ratio, 3))

if minority_ratio < 0.80:
    print("Le dataset est considéré comme déséquilibré.")
    print("Application de SMOTE après la séparation train/test.")
else:
    print("Le dataset est suffisamment équilibré.")
    print("SMOTE ne sera pas appliqué.")


# ------------------------------------------------------------
# 2.b. Vérifier les valeurs manquantes
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("2.b. VALEURS MANQUANTES")
print("=" * 60)

missing_values = df.isnull().sum()

print("\nNombre de valeurs manquantes par colonne :")
print(missing_values[missing_values > 0])

total_missing = df.isnull().sum().sum()

print("\nNombre total de valeurs manquantes :", total_missing)

if total_missing == 0:
    print("Aucune valeur manquante dans le dataset.")
else:
    print("Le dataset contient des valeurs manquantes.")


# ============================================================
# 2.c. SÉPARER LES DONNÉES D'ENTRÉE DE LA VARIABLE CIBLE
# ============================================================

print("\n" + "=" * 60)
print("2.c. SÉPARATION X / y")
print("=" * 60)

X = df.drop(columns=[target_column])
y = df[target_column]

print("Dimensions de X :", X.shape)
print("Dimensions de y :", y.shape)

print("\nX = variables d'entrée")
print("y = variable cible")


# ============================================================
# 4. SÉPARATION TRAIN / TEST
# ============================================================

print("\n" + "=" * 60)
print("4. SÉPARATION TRAIN / TEST")
print("=" * 60)

# 80% entraînement
# 20% test
#
# stratify=y permet de conserver approximativement
# la même proportion de classes dans train et test.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Taille de X_train :", X_train.shape)
print("Taille de X_test  :", X_test.shape)
print("Taille de y_train :", y_train.shape)
print("Taille de y_test  :", y_test.shape)


# ============================================================
# APPLICATION DE SMOTE
# ============================================================

if minority_ratio < 0.80:

    print("\n" + "=" * 60)
    print("APPLICATION DE SMOTE")
    print("=" * 60)

    print("\nDistribution avant SMOTE :")
    print(y_train.value_counts())

    smote = SMOTE(
        random_state=42
    )

    X_train, y_train = smote.fit_resample(
        X_train,
        y_train
    )

    print("\nDistribution après SMOTE :")
    print(y_train.value_counts())

    print("\nDimensions après SMOTE :")
    print("X_train :", X_train.shape)
    print("y_train :", y_train.shape)

else:
    print("\nSMOTE n'est pas nécessaire.")


# ============================================================
# 2.d. NORMALISATION AVEC StandardScaler
# ============================================================

print("\n" + "=" * 60)
print("2.d. NORMALISATION")
print("=" * 60)

scaler = StandardScaler()

# On apprend les paramètres uniquement sur les données
# d'entraînement.
X_train = scaler.fit_transform(X_train)

# On applique les mêmes paramètres aux données de test.
X_test = scaler.transform(X_test)

print("Normalisation terminée avec StandardScaler().")

print("\nMoyenne approximative de X_train :",
      np.mean(X_train))

print("Écart-type approximatif de X_train :",
      np.std(X_train))


# ============================================================
# 3. TYPE DE CLASSIFICATION
# ============================================================

print("\n" + "=" * 60)
print("3. TYPE DE CLASSIFICATION")
print("=" * 60)

nombre_classes = len(np.unique(y))

print("Nombre de classes :", nombre_classes)

if nombre_classes == 2:
    print("Il s'agit d'une classification BINAIRE.")
    print("Classe 0 : Non-Spam")
    print("Classe 1 : Spam")
else:
    print("Il s'agit d'une classification MULTI-CLASSES.")


# ============================================================
# RÉSUMÉ FINAL
# ============================================================

print("\n" + "=" * 60)
print("RÉSUMÉ DU PRÉ-TRAITEMENT")
print("=" * 60)

print("Dataset original :", df.shape)

print("Variable cible :", target_column)

print("Nombre de classes :", nombre_classes)

print("Classification : BINAIRE")

print("Valeurs manquantes :", total_missing)

print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)

print("y_train :", y_train.shape)
print("y_test  :", y_test.shape)

print("Normalisation : StandardScaler")

if minority_ratio < 0.80:
    print("SMOTE : appliqué")
else:
    print("SMOTE : non appliqué")

print("=" * 60)