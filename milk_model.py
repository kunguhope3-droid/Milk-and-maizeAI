"""CLI entrypoint to train and save the milk production prediction model."""

from modules.milk_prediction import train_milk_model


def main() -> None:
    artifact = train_milk_model()
    metrics = artifact["metrics"]
    print("Milk Prediction Model Trained!")
    print(f"Algorithm: {artifact['algorithm']}")
    print(f"Records: {metrics['n_daily_records']} daily ({metrics['n_train']} train / {metrics['n_test']} test)")
    print(f"Mean Absolute Error (MAE): {metrics['mae']:.2f} litres")
    print(f"Root Mean Squared Error (RMSE): {metrics['rmse']:.2f} litres")
    if metrics["r2"] is not None:
        print(f"R² Score: {metrics['r2']:.4f}")
    print("Model saved successfully to models/milk_model.pkl!")


if __name__ == "__main__":
    main()
