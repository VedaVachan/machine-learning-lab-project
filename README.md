# Recognising Handwritten Digits

This is my end semester project for the Machine Learning Lab course (DA2401) at IIT Madras.

The goal is simple: show the computer a picture of a handwritten digit, and it should tell which digit it is, from 0 to 9.

We were not allowed to use ready-made machine learning libraries like scikit-learn, so all the models here are written from scratch in Python.

## The models

- **K-Nearest Neighbours:** finds the 7 most similar pictures and goes with the most common answer.
- **Random Forest:** 60 decision trees each make a guess, and the most votes wins.
- **Softmax Regression:** learns how much each pixel matters for each digit.
- **Boosting:** adds small trees one after another, each fixing some of the earlier mistakes.

## How well they did

I trained them on 10,002 pictures and tested them on 2,499 new ones.

| Model | Correct answers | F1 score |
|---|---|---|
| K-Nearest Neighbours | 94% | 0.95 |
| Random Forest | 94% | 0.94 |
| Softmax Regression | 87% | 0.86 |
| Boosting | 67% | 0.66 |

K-Nearest Neighbours came first, with Random Forest just behind it.

## How to run it

You need Python 3. Open a terminal in this folder and run:

```bash
pip install numpy pandas scipy
python DA24B029_1.py
```

It takes a few minutes and prints the results for every model.

## What is in this folder

- `DA24B029_1.py`: all four models
- `DA24B029.py`: only K-Nearest Neighbours
- `MNIST_train.csv` and `MNIST_validation.csv`: the pictures, stored as numbers
- `20251028-EndSemesterProject.pdf`: the question we were given
- `DA24B029_ENDSEM.pdf`: my original report

## What I changed after submitting

The numbers here are different from my report, because I fixed two things later:

1. My code was reading the wrong column, so it was predicting whether a digit was odd or even instead of the digit itself.
2. The trees in my Random Forest were too small. Making them deeper took it from 21% to 94%.

My original submission is still in the commit history.

---

V. VedaVachan Reddy (DA24B029), IIT Madras
