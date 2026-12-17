"""CLI entrypoint to train and save maize market price prediction models."""

from modules.maize_prediction import train_maize_models


def main() -> None:
    models, skipped = train_maize_models()
    print("Maize prediction models trained successfully!")
    for market, details in models.items():
        metrics = details["metrics"]
        r2_text = f", R²: {metrics['r2']:.4f}" if metrics["r2"] is not None else ""
        print(
            f"{market} -> MAE: KSh {metrics['mae']:.2f}, "
            f"RMSE: KSh {metrics['rmse']:.2f}{r2_text} "
            f"(train={details['n_train']}, test={details['n_test']})"
        )
    for market, reason in skipped.items():
        print(f"Skipped {market}: {reason}")
    print("Models saved in models/maize_models.pkl")


if __name__ == "__main__":
    main()
