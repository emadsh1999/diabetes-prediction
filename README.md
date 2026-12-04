# Diabetes Prediction

Machine-learning project for predicting whether a patient has diabetes using the Pima Indian Diabetes dataset.

## Results

The models were evaluated on a stratified 80/20 train-test split.

| Model | Accuracy | Recall | Precision | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 79.22% | 75.93% | 68.33% | 86.07% |
| Random Forest | 77.27% | 51.85% | 75.68% | 84.19% |
| Improved Logistic Regression | **79.87%** | **75.93%** | **69.49%** | **85.69%** |
| Improved Random Forest | 78.57% | 62.96% | 72.34% | 84.76% |

The improved logistic model achieved the highest test accuracy. It replaces impossible zero measurements with missing values, imputes those values, scales features, and adds BMI/age and glucose interaction features.

## Project Files

- `diabetes.ipynb` - original notebook with data loading, preprocessing, model training, and model comparison
- `improve_diabetes_model.py` - standalone improved-model script
- `data/diabetes.csv` - local copy of the dataset
- `output.png` - original model comparison chart
- `improved_diabetes_results.png` - improved model comparison chart

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run the Improved Model

```bash
python improve_diabetes_model.py
```

This prints cross-validation and test metrics and creates `improved_diabetes_results.png`.

## Run the Notebook

```bash
jupyter notebook diabetes.ipynb
```

## Dataset Notes

The code treats zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` as missing measurements because they are not physiologically plausible. Median imputation is performed only from training data in the improved pipeline to avoid validation-data leakage.

## Important

This project is for learning and model comparison only. It is not a medical diagnosis tool and must not replace advice from a qualified healthcare professional.
