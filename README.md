# NBA Champion Predictor (1996–2025)

A machine learning project that trains a neural network on historical NBA team and individual statistics (1996–2024) to predict NBA champions.

The model ranks teams by championship probability (sigmoid output) and selects the contenders for a season.

---

## Overview

This project trains a TensorFlow neural network on historical NBA team and player statistics (1996–2024) to estimate each team's probability of winning the championship, simulating real-world forward prediction:

- Training only on past seasons to predict unknown future seasons
- Avoiding time-series data leakage
- Ranking contenders by predicted probability

Rather than enforcing a single winner in a predicted season, the model computes independent probability scores (sigmoid output) for each team and ranks the top candidates.

---

## Model Architecture

- Normalization Layer
- Dense(32, ReLU)
- Dense(16, ReLU)
- Dense(1, Sigmoid)
- Binary Cross Entropy loss
- Adam optimizer
- Early stopping

---

## Example Results

### 2023-24 Season
Predicted Champion: **Boston Celtics**  
Actual Champion: Boston Celtics  
Correct: True

Top 3:
1. Boston Celtics – 0.329691  
2. Denver Nuggets – 0.317010  
3. Los Angeles Lakers – 0.110519  

---

### 2024-25 Season
Predicted Champion: **Boston Celtics**  
Actual Champion: Oklahoma City Thunder  
Correct: False

Top 3:
1. Boston Celtics – 0.430726  
2. Oklahoma City Thunder – 0.414717  
3. Denver Nuggets – 0.372703  

---

### 2025-26 Season
Predicted Champion: **Oklahoma City Thunder**

Top 3:
1. Oklahoma City Thunder – 0.913124  
2. Boston Celtics – 0.309496  
3. San Antonio Spurs – 0.121868  

---

## Interpretation

The 2023-24 prediction correctly identified the Boston Celtics as champions, with Denver ranked closely behind.

In 2024-25, although the model predicted Boston as the most likely champion, Oklahoma City (ranked #2) ultimately won the title. The narrow probability gap between the top two teams suggests the model identified both as legitimate contenders, even if the final ranking order was slightly off.

For the 2025–26 postseason projection, Oklahoma City ranks #1 by a significant margin. This aligns with broader analytical and public expectations following their historic start to the season and continued dominance.
Boston ranking #2 reflects their sustained team performance even amid roster changes and injuries.
Notably, San Antonio appearing at #3 suggests the model detects underlying team strength despite biases towards experience, consistent with their strong results against top teams (4-1 vs Thunder).

Overall, the models demonstrate consistent ability in identifying championship teams, even when the exact ranking order is imperfect.

---

## Tech Stack

- Python
- TensorFlow / Keras
- Pandas
- NumPy

---

## How To Run

### 1. Clone the repository

```bash
git clone https://github.com/KeepItJibreel/nba-predict.git
cd nba-predict
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train a model

Edit `train_model.py` to select range of seasons, then:

```bash
python src/train_model.py
```

### 4. Run predictions

```bash
python src/model_tests.py
```

---

## Key Learnings

- Handling extreme class imbalance (1 champion per ~30 teams)
- Preventing time-series data leakage in supervised learning
- Designing functional ML training pipelines
- Evaluating success through ranking-based predictions instead of raw accuracy
- Interpreting probabilistic model outputs with real-world context

---

### Author

Jibreel Brahimi