# ============================================================
# TP1 - RÉSEAUX DE NEURONES
# EXERCICE 3 : IMPLÉMENTATION RNA SUR TENSORFLOW
# Dataset : Spambase
# ============================================================

# Installation :
# python -m pip install pandas numpy matplotlib seaborn
# python -m pip install scikit-learn imbalanced-learn tensorflow


# ============================================================
# 1. IMPORTATION DES BIBLIOTHÈQUES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE

import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping


# ============================================================
# CONFIGURATION
# ============================================================

np.random.seed(42)
tf.random.set_seed(42)


# ============================================================
# 1. CHARGEMENT DU DATASET
# ============================================================

print("\n" + "=" * 70)
print("1. CHARGEMENT DU DATASET")
print("=" * 70)

# Le fichier est dans le même dossier que TP1.py
DATASET = Path(__file__).parent / "spambase.csv"

print("\nFichier utilisé :")
print(DATASET)

df = pd.read_csv(DATASET)

print("\nDataset chargé avec succès.")

print("\nDimensions du dataset :")
print(df.shape)

print("\nPremières lignes :")
print(df.head())


# ============================================================
# IDENTIFICATION DE LA VARIABLE CIBLE
# ============================================================

if "class" in df.columns:
    target_column = "class"

elif "Class" in df.columns:
    target_column = "Class"

elif "spam" in df.columns:
    target_column = "spam"

elif "Spam" in df.columns:
    target_column = "Spam"

else:
    target_column = df.columns[-1]

print("\nVariable cible :", target_column)


# ============================================================
# 2.a. VÉRIFICATION DE L'ÉQUILIBRE
# ============================================================

print("\n" + "=" * 70)
print("2.a. ÉQUILIBRE DES CLASSES")
print("=" * 70)

class_counts = df[target_column].value_counts()

print("\nNombre d'exemples par classe :")
print(class_counts)

class_percentages = (
    df[target_column]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nPourcentage par classe :")
print(class_percentages)


# Graphique des classes

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x=target_column
)

plt.title("Distribution des classes")
plt.xlabel("Classe")
plt.ylabel("Nombre d'exemples")

plt.tight_layout()
plt.show()


# Vérification du déséquilibre

minority_ratio = (
    class_counts.min() /
    class_counts.max()
)

print(
    "\nRatio classe minoritaire / classe majoritaire :",
    round(minority_ratio, 4)
)

if minority_ratio < 0.80:

    print(
        "\nLe dataset est considéré comme déséquilibré."
    )

    dataset_imbalanced = True

else:

    print(
        "\nLe dataset est considéré comme équilibré."
    )

    dataset_imbalanced = False


# ============================================================
# 2.b. VALEURS MANQUANTES
# ============================================================

print("\n" + "=" * 70)
print("2.b. VALEURS MANQUANTES")
print("=" * 70)

missing_values = df.isnull().sum()

total_missing = missing_values.sum()

print(
    "\nNombre total de valeurs manquantes :",
    total_missing
)

if total_missing == 0:

    print(
        "Aucune valeur manquante dans le dataset."
    )

else:

    print(
        "\nColonnes contenant des valeurs manquantes :"
    )

    print(
        missing_values[
            missing_values > 0
        ]
    )


# ============================================================
# 2.c. SÉPARATION X / y
# ============================================================

print("\n" + "=" * 70)
print("2.c. SÉPARATION DES DONNÉES")
print("=" * 70)

# Variables d'entrée
X = df.drop(
    columns=[target_column]
)

# Variable cible
y = df[target_column]

print(
    "\nDimensions de X :",
    X.shape
)

print(
    "Dimensions de y :",
    y.shape
)

print("\nX = variables d'entrée")
print("y = variable cible")


# ============================================================
# 3. TYPE DE CLASSIFICATION
# ============================================================

print("\n" + "=" * 70)
print("3. TYPE DE CLASSIFICATION")
print("=" * 70)

number_classes = y.nunique()

print(
    "\nNombre de classes :",
    number_classes
)

if number_classes == 2:

    print(
        "\nIl s'agit d'une CLASSIFICATION BINAIRE."
    )

else:

    print(
        "\nIl s'agit d'une CLASSIFICATION MULTI-CLASSES."
    )


# ============================================================
# 4. TRAIN / TEST
# ============================================================

print("\n" + "=" * 70)
print("4. SÉPARATION TRAIN / TEST")
print("=" * 70)

# 80% entraînement
# 20% test

X_train_original, X_test_original, y_train_original, y_test_original = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print("\nDonnées d'entraînement :")
print(
    "X_train :",
    X_train_original.shape
)

print(
    "y_train :",
    y_train_original.shape
)

print("\nDonnées de test :")
print(
    "X_test :",
    X_test_original.shape
)

print(
    "y_test :",
    y_test_original.shape
)


# ============================================================
# 2.d. NORMALISATION
# ============================================================

print("\n" + "=" * 70)
print("2.d. NORMALISATION AVEC STANDARDSCALER")
print("=" * 70)

scaler = StandardScaler()

# IMPORTANT :
# fit uniquement sur le train

X_train_original = scaler.fit_transform(
    X_train_original
)

# Transformation du test avec le même scaler

X_test_original = scaler.transform(
    X_test_original
)

print(
    "\nNormalisation terminée."
)

print(
    "Moyenne X_train :",
    round(np.mean(X_train_original), 4)
)

print(
    "Écart-type X_train :",
    round(np.std(X_train_original), 4)
)


# ============================================================
# PRÉPARATION DE SMOTE
# ============================================================

print("\n" + "=" * 70)
print("PRÉPARATION DE SMOTE")
print("=" * 70)

print(
    "\nDistribution avant SMOTE :"
)

print(
    y_train_original.value_counts()
)


smote = SMOTE(
    random_state=42
)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_original,
    y_train_original
)


print(
    "\nDistribution après SMOTE :"
)

print(
    y_train_smote.value_counts()
)

print(
    "\nTaille avant SMOTE :",
    X_train_original.shape
)

print(
    "Taille après SMOTE :",
    X_train_smote.shape
)


# ============================================================
# FONCTION DE CRÉATION DU MODÈLE
# ============================================================

def creer_modele(
    input_dim,
    architecture,
    utiliser_dropout=True
):

    model = Sequential()

    # --------------------------------------------------------
    # Couche d'entrée
    # --------------------------------------------------------

    model.add(
        Input(
            shape=(input_dim,)
        )
    )

    # --------------------------------------------------------
    # Couches cachées
    # --------------------------------------------------------

    for i, nombre_neurones in enumerate(
        architecture
    ):

        model.add(
            Dense(
                nombre_neurones,
                activation="relu"
            )
        )

        # Dropout
        if utiliser_dropout:

            # Première couche : 30%
            if i == 0:

                model.add(
                    Dropout(0.30)
                )

            # Autres couches : 20%
            else:

                model.add(
                    Dropout(0.20)
                )

    # --------------------------------------------------------
    # Couche de sortie
    # --------------------------------------------------------

    model.add(
        Dense(
            1,
            activation="sigmoid"
        )
    )

    # --------------------------------------------------------
    # Optimiseur
    # --------------------------------------------------------

    optimizer = Adam(
        learning_rate=0.001
    )

    # --------------------------------------------------------
    # Compilation
    # --------------------------------------------------------

    model.compile(

        optimizer=optimizer,

        loss="binary_crossentropy",

        metrics=["accuracy"]
    )

    return model


# ============================================================
# FONCTION D'ENTRAÎNEMENT ET D'ÉVALUATION
# ============================================================

def entrainer_evaluer(

    nom_cas,

    X_train_data,
    y_train_data,

    X_test_data,
    y_test_data,

    architecture,

    utiliser_dropout=True

):

    print("\n")
    print("=" * 70)
    print(nom_cas)
    print("=" * 70)

    print(
        "\nArchitecture :",
        architecture
    )

    if utiliser_dropout:

        print(
            "Dropout : OUI"
        )

    else:

        print(
            "Dropout : NON"
        )

    print(
        "Nombre de données d'entraînement :",
        len(X_train_data)
    )


    # ========================================================
    # CRÉATION DU MODÈLE
    # ========================================================

    model = creer_modele(

        input_dim=X_train_data.shape[1],

        architecture=architecture,

        utiliser_dropout=utiliser_dropout
    )


    # ========================================================
    # EARLY STOPPING
    # ========================================================

    es = EarlyStopping(

        monitor="val_loss",

        patience=10,

        restore_best_weights=True
    )


    # ========================================================
    # ENTRAÎNEMENT
    # ========================================================

    print("\nDébut de l'entraînement...")

    history = model.fit(

        X_train_data,

        y_train_data,

        epochs=100,

        batch_size=32,

        validation_split=0.20,

        callbacks=[es],

        verbose=1
    )


    # ========================================================
    # NOMBRE D'EPOCHS
    # ========================================================

    epochs_effectues = len(
        history.history["loss"]
    )


    # ========================================================
    # ÉVALUATION
    # ========================================================

    test_loss, test_accuracy = model.evaluate(

        X_test_data,

        y_test_data,

        verbose=0
    )


    # ========================================================
    # PRÉDICTIONS
    # ========================================================

    y_pred_proba = model.predict(

        X_test_data,

        verbose=0
    ).ravel()


    # Conversion probabilité → classe

    y_pred = (
        y_pred_proba >= 0.5
    ).astype(int)


    # ========================================================
    # MÉTRIQUES
    # ========================================================

    precision = precision_score(

        y_test_data,

        y_pred,

        zero_division=0
    )


    recall = recall_score(

        y_test_data,

        y_pred,

        zero_division=0
    )


    f1 = f1_score(

        y_test_data,

        y_pred,

        zero_division=0
    )


    auc = roc_auc_score(

        y_test_data,

        y_pred_proba
    )


    # ========================================================
    # AFFICHAGE DES RÉSULTATS
    # ========================================================

    print("\n" + "-" * 70)

    print(
        "Résultats :",
        nom_cas
    )

    print("-" * 70)

    print(
        f"Accuracy  : {test_accuracy:.4f}"
    )

    print(
        f"Precision : {precision:.4f}"
    )

    print(
        f"Recall    : {recall:.4f}"
    )

    print(
        f"F1-score  : {f1:.4f}"
    )

    print(
        f"AUC       : {auc:.4f}"
    )

    print(
        f"Epochs    : {epochs_effectues}"
    )


    # ========================================================
    # RAPPORT DE CLASSIFICATION
    # ========================================================

    print("\nRapport de classification :")

    print(

        classification_report(

            y_test_data,

            y_pred,

            target_names=[
                "Non-Spam",
                "Spam"
            ],

            zero_division=0
        )
    )


    # ========================================================
    # COURBE ACCURACY
    # ========================================================

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(

        history.history["accuracy"],

        label="Accuracy entraînement"
    )

    plt.plot(

        history.history["val_accuracy"],

        label="Accuracy validation"
    )

    plt.title(
        "Accuracy - " + nom_cas
    )

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.show()


    # ========================================================
    # COURBE LOSS
    # ========================================================

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(

        history.history["loss"],

        label="Loss entraînement"
    )

    plt.plot(

        history.history["val_loss"],

        label="Loss validation"
    )

    plt.title(
        "Loss - " + nom_cas
    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.show()


    # ========================================================
    # MATRICE DE CONFUSION
    # ========================================================

    cm = confusion_matrix(

        y_test_data,

        y_pred
    )


    plt.figure(
        figsize=(7, 5)
    )

    sns.heatmap(

        cm,

        annot=True,

        fmt="d",

        cmap="Blues",

        xticklabels=[
            "Non-Spam",
            "Spam"
        ],

        yticklabels=[
            "Non-Spam",
            "Spam"
        ]
    )

    plt.title(
        "Matrice de confusion - " + nom_cas
    )

    plt.xlabel(
        "Classe prédite"
    )

    plt.ylabel(
        "Classe réelle"
    )

    plt.tight_layout()

    plt.show()


    # ========================================================
    # RETOUR DES RÉSULTATS
    # ========================================================

    return {

        "Cas": nom_cas,

        "Architecture":
            " → ".join(
                str(x)
                for x in architecture
            ),

        "SMOTE":
            "Oui",

        "Dropout":
            "Oui"
            if utiliser_dropout
            else "Non",

        "Accuracy":
            test_accuracy,

        "Precision":
            precision,

        "Recall":
            recall,

        "F1-score":
            f1,

        "AUC":
            auc,

        "Epochs":
            epochs_effectues
    }


# ============================================================
# CAS 1
# MODÈLE DE DÉPART
#
# 128 → 64 → 32
# SMOTE : OUI
# Dropout : OUI
# ============================================================

resultat_1 = entrainer_evaluer(

    nom_cas=
        "CAS 1 - Modèle de départ",

    X_train_data=
        X_train_smote,

    y_train_data=
        y_train_smote,

    X_test_data=
        X_test_original,

    y_test_data=
        y_test_original,

    architecture=[
        128,
        64,
        32
    ],

    utiliser_dropout=True
)


# ============================================================
# CAS 2
# SANS ÉQUILIBRAGE
#
# 128 → 64 → 32
# SMOTE : NON
# Dropout : OUI
# ============================================================

resultat_2 = entrainer_evaluer(

    nom_cas=
        "CAS 2 - Sans équilibrage",

    X_train_data=
        X_train_original,

    y_train_data=
        y_train_original,

    X_test_data=
        X_test_original,

    y_test_data=
        y_test_original,

    architecture=[
        128,
        64,
        32
    ],

    utiliser_dropout=True
)

# Correction du champ SMOTE
resultat_2["SMOTE"] = "Non"


# ============================================================
# CAS 3
# SANS DROPOUT
#
# 128 → 64 → 32
# SMOTE : OUI
# Dropout : NON
# ============================================================

resultat_3 = entrainer_evaluer(

    nom_cas=
        "CAS 3 - Sans Dropout",

    X_train_data=
        X_train_smote,

    y_train_data=
        y_train_smote,

    X_test_data=
        X_test_original,

    y_test_data=
        y_test_original,

    architecture=[
        128,
        64,
        32
    ],

    utiliser_dropout=False
)


# ============================================================
# CAS 4
# NOUVELLE ARCHITECTURE
#
# 64 → 32
# SMOTE : OUI
# Dropout : OUI
# ============================================================

resultat_4 = entrainer_evaluer(

    nom_cas=
        "CAS 4 - Architecture 64 → 32",

    X_train_data=
        X_train_smote,

    y_train_data=
        y_train_smote,

    X_test_data=
        X_test_original,

    y_test_data=
        y_test_original,

    architecture=[
        64,
        32
    ],

    utiliser_dropout=True
)


# ============================================================
# 8-9. COMPARAISON DES RÉSULTATS
# ============================================================

print("\n" + "=" * 70)
print("COMPARAISON DES 4 CAS")
print("=" * 70)


resultats = pd.DataFrame([

    resultat_1,

    resultat_2,

    resultat_3,

    resultat_4

])


# Arrondir les métriques

resultats[
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "AUC"
    ]
] = resultats[
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "AUC"
    ]
].round(4)


print(
    "\n"
)

print(
    resultats.to_string(
        index=False
    )
)


# ============================================================
# SAUVEGARDE DU TABLEAU
# ============================================================

resultats.to_csv(

    "resultats_comparaison.csv",

    index=False
)


print(
    "\nRésultats sauvegardés dans :"
)

print(
    "resultats_comparaison.csv"
)


# ============================================================
# COMPARAISON GRAPHIQUE DES MÉTRIQUES
# ============================================================

metrics = [

    "Accuracy",

    "Precision",

    "Recall",

    "F1-score",

    "AUC"

]


for metric in metrics:

    plt.figure(
        figsize=(10, 6)
    )

    plt.bar(

        resultats["Cas"],

        resultats[metric]
    )

    plt.title(
        "Comparaison - " + metric
    )

    plt.xlabel(
        "Cas"
    )

    plt.ylabel(
        metric
    )

    plt.ylim(
        0,
        1.05
    )

    plt.xticks(
        rotation=15
    )

    plt.grid(
        axis="y"
    )

    plt.tight_layout()

    plt.show()


# ============================================================
# RÉSUMÉ FINAL
# ============================================================

print("\n" + "=" * 70)
print("RÉSUMÉ FINAL")
print("=" * 70)

print(
    "\nDataset : Spambase"
)

print(
    "Observations :",
    len(df)
)

print(
    "Variables d'entrée :",
    X.shape[1]
)

print(
    "Classes :",
    number_classes
)

print(
    "Type : Classification binaire"
)

print(
    "Valeurs manquantes :",
    total_missing
)

print(
    "Séparation : 80% entraînement / 20% test"
)

print(
    "Normalisation : StandardScaler"
)

print(
    "\nArchitecture de départ :"
)

print(
    "128 → 64 → 32 → 1"
)

print(
    "\nNouvelle architecture :"
)

print(
    "64 → 32 → 1"
)

print(
    "\nOptimiseur : Adam"
)

print(
    "Learning rate : 0.001"
)

print(
    "Fonction de perte : binary_crossentropy"
)

print(
    "Epochs maximum : 100"
)

print(
    "Batch size : 32"
)

print(
    "EarlyStopping : Oui"
)

print("\n" + "=" * 70)
print("FIN DU TP")
print("=" * 70)