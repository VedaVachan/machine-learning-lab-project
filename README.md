# Handwritten Digit Data: Machine Learning Models from Scratch

End semester project for **DA2401 Machine Learning Lab**, IIT Madras.
By **V. VedaVachan Reddy** (DA24B029).

## What this project is

The assignment was to recognise handwritten digits (0 to 9) from the MNIST dataset, without using ready-made machine learning libraries such as scikit-learn or XGBoost.

I wrote four models myself:

| Model | How it works, in simple words |
|---|---|
| Random Forest | Many very small decision trees vote on the answer |
| Boosting (XGBoost-like) | Small trees are added one by one, each fixing earlier mistakes |
| Softmax Regression | Learns a weight for every input and picks the most likely class |
| K-Nearest Neighbours | Looks at the 7 most similar examples and takes the majority |

## Please read first: a known problem

**The results below do not measure digit recognition.**

The code assumes the answer is in the **last** column of the CSV files. In these files the digit is in the **first** column (`label`), and the last column (`even`) only holds 0 or 1. Because of this:

- The models predict the `even` column (two classes), not the digit (ten classes).
- The digit itself is given to the models as one of the inputs, so they can see information they should not have.
- Precision, recall and F1 are averaged over ten classes although only two appear, so they look about five times too small.

The code is kept as it was submitted.

## Results as the code produces them

From running `DA24B029_1.py`:

| Model | Accuracy | F1 score (affected by the problem above) |
|---|---|---|
| Random Forest | 0.74 | 0.15 |
| Boosting | 0.81 | 0.16 |
| Softmax Regression | 0.86 | 0.17 |
| K-Nearest Neighbours | 0.97 | 0.19 |

## Files

| File | What it is |
|---|---|
| `DA24B029_1.py` | All four models and a comparison table |
| `DA24B029.py` | K-Nearest Neighbours only |
| `MNIST_train.csv` | Training data (10,002 images) |
| `MNIST_validation.csv` | Testing data (2,499 images) |
| `20251028-EndSemesterProject.pdf` | The assignment question |
| `DA24B029_ENDSEM.pdf` | My report |

## How to run it

You need Python 3.

```bash
pip install numpy pandas scipy
python DA24B029_1.py
```

Run the command from inside this folder so the code can find the CSV files. It takes a few minutes.
