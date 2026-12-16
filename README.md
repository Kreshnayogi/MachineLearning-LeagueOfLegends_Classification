# League of Legends Match Outcome Classification (First 10 Minutes)

A supervised machine learning benchmark predicting **Blue Team** match victories in High Diamond ranked *League of Legends* games using only the first 10 minutes of in-game telemetry ([**Kaggle dataset**](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-diamond-ranked-games-10-min/data), **9,879** balanced matches). After pruning redundant and collinear statistics (`38 → 13` features) and running 10-fold cross-validation across **184 hyperparameter configurations**, a tuned **Linear SVM** edged out **K-Nearest Neighbors** on the unseen test set (**72.9%** vs. **72.2%** accuracy; **0.73** vs. **0.72** F1-score).

## Approach

- **Collinearity & Redundancy Pruning (`38 → 13` features):** Removed `gameId` and 25 redundant/collinear columns (derived per-minute ratios, gold/XP differences, and mirrored Red-team counters) identified via correlation analysis, retaining **13** Blue-side early-game predictors (`blueWardsPlaced`, `blueWardsDestroyed`, `blueFirstBlood`, `blueKills`, `blueDeaths`, `blueAssists`, `blueEliteMonsters`, `blueDragons`, `blueHeralds`, `blueTowersDestroyed`, `blueTotalGold`, `blueTotalExperience`, `blueTotalJungleMinionsKilled`).
- **Scaling & Split:** Normalized features with `MinMaxScaler` and evaluated on an 80/20 holdout split (**7,903** train / **1,976** test matches, `random_state=42`; dataset has 0 missing values and near-50/50 balance: `4,930` wins / `4,949` losses).
- **10-Fold Cross-Validation Tuning:**
  - **SVM (40 configs):** Searched `kernel ∈ {linear, rbf, poly, sigmoid}` × `C ∈ {1..10}` → best **`kernel='linear'`, `C=9`** (`0.717` mean 10-fold CV F1).
  - **KNN (144 configs):** Searched Minkowski distance `p ∈ {1, 2, 3}` × `n_neighbors ∈ {2..49}` → best **`p=1` (Manhattan), `n_neighbors=41`** (`0.714` mean 10-fold CV macro F1).

## Results

### Holdout Test Performance (`n = 1,976`: 983 Losses / 993 Wins)

| Model | Best Hyperparameters (10-Fold CV) | 10-Fold CV F1 | Test Accuracy | Test Precision / Recall / F1 |
| :--- | :--- | :---: | :---: | :---: |
| **Linear SVM (Best)** | `kernel='linear'`, `C=9` | **0.717** | **72.9%** | **0.73 / 0.73 / 0.73** |
| **K-Nearest Neighbors** | `p=1` (Manhattan), `n_neighbors=41` | 0.714 | 72.2% | 0.72 / 0.72 / 0.72 |

| SVM Test Confusion Matrix | KNN Test Confusion Matrix |
| :---: | :---: |
| ![SVM Confusion Matrix](assets/svm_confusion_matrix.png) | ![KNN Confusion Matrix](assets/knn_confusion_matrix.png) |

**Key takeaway:** Both models generalize cleanly with symmetric error rates across wins and losses (SVM: 268 FP / 268 FN; KNN: 275 FP / 274 FN), and a simple linear decision boundary slightly outperforms neighborhood distance voting. Reaching ~73% accuracy from 10-minute snapshots alone reflects the natural ceiling of early-game telemetry before mid/late-game teamfights and objective swings decide close matches.

## Tech Stack

`Python 3` · `scikit-learn` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `PrettyTable`

## Quick Start

```bash
pip install pandas numpy scikit-learn matplotlib seaborn prettytable
```

- **Run the benchmark notebook:** Open and run [`Primary Notebook.ipynb`](Primary%20Notebook.ipynb) (reads [`high_diamond_ranked_10min.csv`](high_diamond_ranked_10min.csv) directly from the repo root).

---

**Team:** Bagus Alwan Bambang, Fathi Al Adha Hylmi, Louis Widi Anandaputra, Kreshnayogi Dava Berliansyach (2024)
