# ML Fundamentals – Linear Regression from Scratch

## Project Overview

This project implements Simple and Multiple Linear Regression from scratch using NumPy. Gradient Descent is used to train the model by minimizing Mean Squared Error (MSE).

The implementation is evaluated using the Red Wine Quality dataset and compared with Scikit-learn's Linear Regression model.

## Dataset

- **Dataset:** Red Wine Quality Dataset
- **Source:** UCI Machine Learning Repository
- **Total samples:** 1599
- **Input features:** 11
- **Target variable:** Wine Quality

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Project Structure

```text
ML-Fundamentals-Linear-Regression/
│
├── dataset/
│   └── winequality-red.csv
│
├── outputs/
│   └── cost_convergence.png
│
├── linear_regression.py
├── main.py
├── requirements.txt
└── README.md
```

## Mathematical Implementation

### 1. Hypothesis Function

The model predicts output using:

h(X) = Xθ

Where:
- X represents input features.
- θ represents model parameters.

### 2. Cost Function

Mean Squared Error is used to calculate prediction error:

J(θ) = (1/m) Σ(hθ(xᵢ) − yᵢ)²

### 3. Gradient Descent

The gradients are calculated using:

∇J(θ) = (2/m) Xᵀ(Xθ − y)

Parameters are updated using:

θ = θ − α∇J(θ)

Where α represents the learning rate.

## Implementation Features

- Linear Regression implemented manually using NumPy.
- Supports single and multiple input features.
- Uses Gradient Descent for optimization.
- Stores cost values during training.
- Visualizes cost convergence.
- Calculates MSE and R² manually.
- Compares results with Scikit-learn.

## Results

| Model | Test MSE | R² Score |
|---|---:|---:|
| Simple Linear Regression | 0.4995 | 0.2356 |
| Multiple Linear Regression | 0.3900 | 0.4032 |
| Scikit-learn Linear Regression | 0.3900 | 0.4032 |

## Cost Convergence

The cost convergence graph is saved at:

`outputs/cost_convergence.png`

## How to Run

1. Clone the repository.
2. Install dependencies:

   `pip install -r requirements.txt`

3. Run the project:

   `python main.py`

## Conclusion

The project successfully implements Linear Regression from scratch using NumPy. Both Simple and Multiple Linear Regression are supported. The multiple-feature model achieves better performance than the single-feature model and produces results matching Scikit-learn's Linear Regression to four decimal places.