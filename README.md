# Guess Grade

Student exam score prediction using machine learning.

## Purpose

This project explores whether a student's final exam score can be predicted from a small set of study-related variables. It walks through a basic machine learning workflow: data inspection, cleaning, train/validation/test splitting, model comparison, and evaluation.

## Dataset

- **Name:** Student Performance Factors
- **Source:** [Kaggle – lainguyn123/student-performance-factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)
- **Size:** 6,607 records, 20 columns
- **License:** CC0 1.0 (Public Domain), as stated on the Kaggle dataset page

The dataset is not part of this project's MIT license; it is released by its author under CC0. `data/Raw_Dataset.csv` is the original file, and `data/Cleaned_Dataset.csv` is the output of the cleaning step in the notebook.

## Features

The target is `Exam_Score`. The model uses five features:

| Feature | Description |
| --- | --- |
| `Hours_Studied` | Hours spent studying per week |
| `Attendance` | Percentage of classes attended |
| `Sleep_Hours` | Average hours of sleep per night |
| `Previous_Scores` | Scores from previous exams |
| `Tutoring_Sessions` | Tutoring sessions attended per month |

## Method

1. Inspect the raw data (shape, types, summary statistics, IQR, plots).
2. Clean it: remove duplicates, mark impossible values (negative values, attendance or previous scores above 100) as missing, and drop rows with an exam score above 100. This removes one row (6,607 → 6,606).
3. Split into training (60%), validation (20%) and test (20%) sets with a fixed random seed.
4. Fill any missing feature values with the training-set median.
5. Train two **Decision Tree Regressors** (`max_depth=3` and `max_depth=10`), select the one with the lower validation MAE, and evaluate it once on the test set.

## Results

| Model | Training MAE | Validation MAE |
| --- | --- | --- |
| Decision Tree, depth 3 | 1.81 | 1.87 |
| Decision Tree, depth 10 | 0.89 | 1.80 |

The depth-10 tree was selected. Test-set performance:

| Metric | Value |
| --- | --- |
| MAE | 1.94 |
| MSE | 15.13 |
| RMSE | 3.89 |
| R² | 0.020 |

## Limitations

- **The R² is very low (about 0.02).** The model explains only around 2% of the variance in exam scores on the test set, so it is barely better than always predicting the mean score. It should not be used to make real predictions about students.
- The MAE looks small mainly because exam scores in this dataset are tightly clustered (most are between 60 and 75).
- The depth-10 tree fits the training data much more closely (training MAE 0.89) than the validation data (1.80), which indicates overfitting.
- Only five features are used, and the other 14 columns are ignored.
- Only Decision Tree Regressors were tried, with two depths and no further hyperparameter tuning or cross-validation.
- The data comes from a public Kaggle dataset whose collection method is not documented, so conclusions may not transfer to real students.

## Getting started

Requires Python 3.9 or newer.

```bash
git clone https://github.com/YusufErkoyuncu/guess-grade.git
cd guess-grade
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Guess_Grade.ipynb
```

Run the notebook from the repository root so the relative `data/` paths resolve. Running it regenerates `data/Cleaned_Dataset.csv`.

## Libraries

- [pandas](https://pandas.pydata.org/)
- [scikit-learn](https://scikit-learn.org/)
- [Matplotlib](https://matplotlib.org/)
- [Jupyter](https://jupyter.org/)

## Project structure

```
guess-grade/
├── Guess_Grade.ipynb        # Full analysis and model
├── data/
│   ├── Raw_Dataset.csv      # Original Kaggle data
│   └── Cleaned_Dataset.csv  # Output of the cleaning step
├── requirements.txt
├── LICENSE                  # MIT (project code only)
└── README.md
```

Original Kaggle notebook: [kaggle.com/code/yusuferenerkoyuncu/notebooke119da1003](https://www.kaggle.com/code/yusuferenerkoyuncu/notebooke119da1003)

## AI usage

AI tools were used to assist with code and documentation. I reviewed the results and I am responsible for the final content.

## License

The code in this repository is released under the [MIT License](LICENSE). The dataset is licensed separately under CC0 1.0 by its original author (see above).
