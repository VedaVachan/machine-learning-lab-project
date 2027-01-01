# Handwritten Digit Recognition: Machine Learning Models from Scratch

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

## Results

Trained on 10,002 images and tested on 2,499 images the models had not seen. From running `DA24B029_1.py`:

| Model | Accuracy | Precision | Recall | F1 score | Training time |
|---|---|---|---|---|---|
| Random Forest | 0.21 | 0.04 | 0.20 | 0.07 | 6 s |
| Boosting | 0.67 | 0.67 | 0.66 | 0.66 | 60 s |
| Softmax Regression | 0.87 | 0.86 | 0.86 | 0.86 | 1 s |
| **K-Nearest Neighbours** | **0.94** | **0.95** | **0.94** | **0.95** | none |

K-Nearest Neighbours is the best model here. It has no training step, but it is slow when predicting because it compares each image with all the training images.

Random Forest does badly because each of its trees asks only one question, so a single tree can only ever choose between two digits. Deeper trees should help.

## Correction made after submission

The version I submitted, and the numbers in my PDF report, had a mistake. The code used the last CSV column (`even`, which is only 0 or 1) as the answer instead of the first column (`label`, the digit), and it also gave the digit to the models as an input.

The code now uses `label` as the answer and only the 784 pixel values as inputs. The results above are from the corrected code, so they do not match the PDF report. The submitted version is still in the commit history.

## Files

| File | What it is |
|---|---|
| `DA24B029_1.py` | All four models and a comparison table |
| `DA24B029.py` | K-Nearest Neighbours only |
| `MNIST_train.csv` | Training data (10,002 images) |
| `MNIST_validation.csv` | Testing data (2,499 images) |
| `20251028-EndSemesterProject.pdf` | The assignment question |
| `DA24B029_ENDSEM.pdf` | My report (written before the correction) |

## How to run it

You need Python 3.

```bash
pip install numpy pandas scipy
python DA24B029_1.py
```

Run the command from inside this folder so the code can find the CSV files. It takes a few minutes.
