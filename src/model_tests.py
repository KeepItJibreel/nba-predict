import pandas as pd
import tensorflow as tf

def predict_season(model, year: int):
    print(f"\nPredicting {year} season...")

    df = pd.read_csv(f"../data/nba_predict_model_dataset_{year}.csv")

    y_true = df["CHAMP"].values if "CHAMP" in df.columns else None

    X = df.drop(columns=["TEAM_ID", "TEAM_NAME", "CHAMP"], errors="ignore").astype("float32").values

    probs = model.predict(X).flatten()
    df["pred_prob"] = probs

    champ_index = df["pred_prob"].idxmax()
    predicted_team = df.loc[champ_index, "TEAM_NAME"]

    print(f"Predicted Champion: {predicted_team}")

    if y_true is not None:
        actual_team = df.loc[df["CHAMP"] == 1, "TEAM_NAME"].values[0]
        correct = predicted_team == actual_team

        print(f"Actual Champion: {actual_team}")
        print(f"Correct: {correct}")

    top3 = df.sort_values("pred_prob", ascending=False).head(3)

    print("\nTop 3:")
    for i, row in enumerate(top3.itertuples(), start=1):
        print(f"{i}. {row.TEAM_NAME} - {row.pred_prob:.3f}")


model1 = tf.keras.models.load_model("../models/champ_predict_model_2022.keras")
model2 = tf.keras.models.load_model("../models/champ_predict_model_2024.keras")

predict_season(model1, 2023)
predict_season(model1, 2024)

predict_season(model2, 2025)