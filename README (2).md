# Heart Health Predictor

A machine learning project that uses **Logistic Regression** to classify heart disease from 13 medical features. The project demonstrates an end-to-end supervised learning workflow, from exploratory data analysis and model training to performance evaluation and prediction, using Python and Scikit-learn.

## Project highlights

- Binary classification using Logistic Regression.
- Exploratory data analysis with Pandas.
- Stratified 80:20 train-test split with a fixed random seed.
- Training accuracy of **85.12%** and testing accuracy of **81.97%** in the saved notebook.
- Single-record prediction using NumPy input conversion and reshaping.

## Technologies used

| Technology | Purpose |
| --- | --- |
| Python | Programming language |
| NumPy | Input array conversion and reshaping |
| Pandas | Dataset loading and exploratory data analysis |
| Scikit-learn | Data splitting, Logistic Regression and accuracy evaluation |
| Jupyter Notebook | Interactive development and execution |

## Dataset

The included `heart_disease_data.csv` contains 303 records and 14 columns: 13 input features and one binary target. The dataset has no missing values as detected by Pandas.

| Target | Meaning in the notebook | Records |
| --- | --- | ---: |
| 0 | No heart disease class | 138 |
| 1 | Heart disease class | 165 |
| **Total** | | **303** |

### Input features

The features are supplied in the following order:

| Feature | Description |
| --- | --- |
| `age` | Age |
| `sex` | Encoded sex category |
| `cp` | Chest pain type |
| `trestbps` | Resting blood pressure |
| `chol` | Serum cholesterol |
| `fbs` | Fasting blood sugar indicator |
| `restecg` | Resting electrocardiogram result |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina indicator |
| `oldpeak` | Exercise-related ST depression |
| `slope` | Slope of the exercise ST segment |
| `ca` | Major vessel count code |
| `thal` | Encoded thallium test category |

The original repository does not document the dataset's provenance, license or full categorical code definitions. The feature descriptions above follow conventional heart disease dataset terminology; verify the original data dictionary before interpreting category codes or using the data beyond this demonstration.

## Project workflow

```mermaid
flowchart TD
    A[Load CSV dataset] --> B[Explore data and check missing values]
    B --> C[Separate features X and target Y]
    C --> D[Stratified 80:20 train-test split]
    D --> E[Training set: 242 records]
    D --> F[Test set: 61 records]
    E --> G[Train Logistic Regression model]
    G --> H[Evaluate training accuracy]
    E --> H
    G --> I[Evaluate testing accuracy]
    F --> I
    J[Example input: 13 features] --> K[Convert to NumPy array and reshape]
    K --> L[Predict class using trained model]
    G --> L
    L --> M[Class 0 or Class 1]
```

1. **Load the data:** Read the CSV file into a Pandas DataFrame.
2. **Explore the data:** Inspect rows, dimensions, data types, missing values, descriptive statistics and target distribution.
3. **Separate features and labels:** Remove `target` from the feature matrix `X` and store it in `Y`.
4. **Split the dataset:** Use `test_size=0.2`, `stratify=Y` and `random_state=2` to create reproducible training and testing subsets.
5. **Train the model:** Initialize `LogisticRegression()` and call `model.fit(X_train, Y_train)`.
6. **Evaluate performance:** Predict training and testing labels and compare them with the actual labels using `accuracy_score()`.
7. **Make a prediction:** Convert a tuple of 13 feature values to a NumPy array, reshape it to `(1, 13)` and call `model.predict()`.

## Model and results

Logistic Regression estimates the probability of the positive class using a sigmoid function applied to a weighted sum of the input features. The notebook uses Scikit-learn's default model configuration, with no custom scaling or hyperparameter tuning.

| Dataset | Records | Correct predictions | Accuracy |
| --- | ---: | ---: | ---: |
| Training | 242 | 206 | 85.12% |
| Testing | 61 | 50 | 81.97% |

These values are from the original notebook's saved outputs. Results may vary with dependency versions. Accuracy is the only evaluation metric implemented in the existing notebook.

## Repository structure

```text
Heart-Health-Predictor/
├── heart_disease_detector.ipynb   # Complete ML implementation
├── heart_disease_data.csv         # Dataset
└── README.md                     # Project documentation
```

## Installation and usage

### 1. Obtain the project

Download the repository as a ZIP from GitHub and extract it, or use your existing local repository. Open a terminal in the folder containing the notebook and CSV file.

### 2. Install dependencies

Python 3 is required. The original notebook metadata records Python 3.12.3. Specific package versions were not recorded in the repository.

```bash
python -m pip install numpy pandas scikit-learn notebook
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `heart_disease_detector.ipynb`, select the Python kernel and run all cells in order. Keep `heart_disease_data.csv` in the notebook's working directory.

## Example prediction

The original notebook uses the following input and prediction logic:

```python
input_data = (62,0,0,140,268,0,0,160,0,3.6,0,2,2)

input_data_as_numpy_array= np.asarray(input_data)
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

prediction = model.predict(input_data_reshaped)
print(prediction)

if (prediction[0]== 0):
  print('The Person does not have a Heart Disease')
else:
  print('The Person has Heart Disease')
```

Saved output:

```text
[0]
The Person does not have a Heart Disease
```

This is the notebook's original output wording. It represents a predicted class, not a confirmed medical diagnosis. The example demonstrates inference and is not independent evidence of model performance.

## Limitations and known warnings

- The dataset is small, and evaluation uses a single train-test split.
- One duplicate row is present in the CSV; the original notebook does not remove it.
- Feature scaling and additional categorical encoding are not implemented.
- The saved notebook contains an L-BFGS convergence warning because the iteration limit was reached.
- A feature-name warning appears when a NumPy array is supplied to a model trained on a named DataFrame.
- The model has not undergone external or clinical validation.

## Future enhancements

- Use feature scaling and review solver convergence.
- Preserve feature names during inference.
- Investigate duplicate records and categorical encodings.
- Add confusion matrix, precision, recall, F1-score and ROC-AUC.
- Use stratified cross-validation and hyperparameter tuning.
- Compare Logistic Regression against other classification algorithms.
- Explore model serialization and an interactive demonstration interface.

These are proposed enhancements, not features of the existing implementation.

## Disclaimer

This project is intended for educational and machine learning demonstration purposes only. It is not a medical device or diagnostic tool and should not be used to make medical decisions or replace professional medical advice.
