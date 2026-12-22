# Prédiction du churn d'abonnés télécom

![Tests](https://github.com/DOWOU-Issa/churn-prediction-telecom/actions/workflows/tests.yml/badge.svg)

Identifier à l'avance les abonnés d'un opérateur télécom susceptibles de partir, pour cibler les actions de rétention. Projet réalisé dans le cadre de la Licence IT, IA & Big Data (publié avec l'accord de l'enseignant).

## Résultats

| Modèle | Accuracy | Précision | Rappel | F1 | AUC-ROC |
|---|---|---|---|---|---|
| KNN (k = 15) | 0,8570 | 0,6239 | 0,6038 | 0,6137 | — |
| **Régression logistique (L1, C = 0,1)** | **0,8586** | **0,6303** | 0,6002 | **0,6149** | **0,8918** |

**Modèle retenu : la régression logistique.** Performances équivalentes au KNN, mais elle donne une probabilité de départ par client, des coefficients interprétables et une prédiction quasi instantanée sur 2,3 M d'abonnés.

![Comparaison des modèles](results/figures/comparaison_modeles.png)

## Données

- 2 334 059 abonnés, 19 variables (montant et fréquence de recharge, revenu, ARPU, volume data, régularité, région, ancienneté…).
- Cible `CHURN` déséquilibrée : 81,25 % restent, **18,75 % partent**.
- Le fichier `dataset_churn.csv` n'est pas inclus dans le dépôt (taille). Placez-le dans `data/` pour relancer le notebook.

![Distribution du churn](results/figures/churn_distribution.png)

## Démarche

1. **Exploration** : statistiques descriptives, distribution de la cible, boxplots bivariés. La régularité d'usage est la variable la plus discriminante.
2. **Préparation** : valeurs manquantes (moyenne / « Inconnu »), séparation 80/20 aléatoire (graine 42), `StandardScaler`.
3. **Régression linéaire sur REVENUE** : R² = 1, identifié comme un artefact (corrélation de 0,9999 avec ARPU_SEGMENT) et non comme une performance.
4. **KNN** : k testé de 1 à 20, choisi sur le F1-score plutôt que l'accuracy à cause du déséquilibre.
5. **Régression logistique** : régularisation L1 et L2 avec C de 0,001 à 100.
6. **Comparaison et recommandation métier.**

![Courbe ROC](results/figures/logistic_regression_roc.png)

## Lancer le projet

```bash
git clone https://github.com/DOWOU-Issa/churn-prediction-telecom.git
cd churn-prediction-telecom
pip install -r requirements.txt
# placer dataset_churn.csv dans data/
jupyter notebook notebooks/churn_prediction.ipynb
```

## Pipeline reproductible (`src/`)

`src/churn_pipeline.py` reprend la démarche avec une méthode plus rigoureuse : séparation train / validation / test stratifiée, imputation et normalisation apprises sur le train seulement, hyperparamètres **et seuil de décision** choisis sur la validation, pondération des classes. Le jeu de test n'est utilisé qu'une fois.

```bash
python -m src.churn_pipeline --data data/dataset_churn.csv   # vraies données
python -m src.churn_pipeline --demo                           # données fictives, sans fichier
python -m pytest                                              # tests (données fictives)
```

Les chiffres du tableau ci-dessus viennent du notebook ; ce pipeline n'a pas encore été exécuté sur le fichier complet, donc aucun résultat n'en est affiché ici.

## Limites et pistes

- Rappel autour de 60 % : 4 départs sur 10 ne sont pas détectés.
- Dans le notebook, `k` et `C` sont choisis sur le même sous-échantillon de test que celui des résultats affichés, et les valeurs manquantes sont imputées avant la séparation : les scores sont donc légèrement optimistes. Le pipeline ci-dessous corrige ces deux points.
- Pistes : SMOTE, ajustement du seuil selon le coût réel d'un client perdu (le pipeline optimise le F1), modèles d'ensemble (Random Forest, Gradient Boosting) avec interprétation SHAP.

## Auteur

DOWOU Issa · [Portfolio](https://github.com/DOWOU-Issa) · [LinkedIn](https://www.linkedin.com/in/issa-dowou-4abbaa3a1)
