from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_raw_data(raw_csv_path: Path) -> pd.DataFrame:
    """Đọc dữ liệu thô (tự động nhận diện dấu phân cách ';' hoặc ',')."""
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu thô: {raw_csv_path}")

    df = pd.read_csv(raw_csv_path, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(raw_csv_path, sep=",")
    return df


def run_eda_and_cleaning(df: pd.DataFrame, processed_dir: Path) -> pd.DataFrame:
    """Bước 1 (EDA & Cleaning): Kiểm tra, loại bỏ trùng lặp/giá trị thiếu và in tóm tắt."""
    print("\n" + "=" * 55)
    print("BƯỚC 1: KHÁM PHÁ & LÀM SẠCH DỮ LIỆU (EDA & CLEANING)")
    print("=" * 55)

    initial_shape = df.shape
    missing_before = int(df.isnull().sum().sum())
    duplicates_before = int(df.duplicated().sum())

    df_cleaned = df.drop_duplicates().dropna().reset_index(drop=True)

    print(f"• Kích thước ban đầu: {initial_shape[0]} dòng x {initial_shape[1]} cột")
    print(f"• Giá trị thiếu ban đầu: {missing_before} | Dòng trùng lặp đã xóa: {duplicates_before}")
    print(f"• Kích thước sau làm sạch: {df_cleaned.shape[0]} dòng x {df_cleaned.shape[1]} cột")

    # Tương quan với biến mục tiêu 'quality'
    if "quality" in df_cleaned.columns and df_cleaned.select_dtypes(include=[np.number]).shape[1] > 1:
        corr_matrix = df_cleaned.corr(numeric_only=True)
        quality_corr = corr_matrix["quality"].sort_values(ascending=False)
        corr_features = [col for col in quality_corr.index.to_list() if col != "quality"]

        if corr_features:
            highest_pos = corr_features[0]
            highest_neg = corr_features[-1]
            print(f"• Tương quan dương mạnh nhất với quality: {highest_pos} ({quality_corr[highest_pos]:.2f})")
            print(f"• Tương quan âm mạnh nhất với quality: {highest_neg} ({quality_corr[highest_neg]:.2f})")

    cleaned_csv_path = processed_dir / "winequality-red-cleaned.csv"
    df_cleaned.to_csv(cleaned_csv_path, index=False)
    print(f"• Đã lưu dữ liệu sạch tại: {cleaned_csv_path}")
    return df_cleaned


def run_preprocessing(df_cleaned: pd.DataFrame, processed_dir: Path):
    """Bước 2 (Preprocessing): Tách X/y, chia train/test phân tầng và chuẩn hóa StandardScaler."""
    print("\n" + "=" * 55)
    print("BƯỚC 2: TIỀN XỬ LÝ & CHIA TẬP DỮ LIỆU (PREPROCESSING)")
    print("=" * 55)

    X = df_cleaned.drop(columns=["quality"])
    y = df_cleaned["quality"]

    # Chia train/test (80/20) với stratify=y để giữ phân phối nhãn chất lượng
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit scaler chỉ trên X_train để tránh rò rỉ dữ liệu (data leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    y_train_arr = y_train.to_numpy()
    y_test_arr = y_test.to_numpy()

    np.save(processed_dir / "X_train.npy", X_train_scaled)
    np.save(processed_dir / "X_test.npy", X_test_scaled)
    np.save(processed_dir / "y_train.npy", y_train_arr)
    np.save(processed_dir / "y_test.npy", y_test_arr)
    joblib.dump(scaler, processed_dir / "scaler.pkl")

    print(f"• Tập Train: {X_train_scaled.shape[0]} mẫu | Tập Test: {X_test_scaled.shape[0]} mẫu")
    print(f"• Đã lưu mảng .npy và scaler vào: {processed_dir}")

    return X_train_scaled, X_test_scaled, y_train_arr, y_test_arr


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Tính các chỉ số đánh giá hồi quy: R2, RMSE, MAE."""
    r2 = r2_score(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"r2": r2, "rmse": rmse, "mae": mae}


def save_prediction_plot(y_test: np.ndarray, y_pred: np.ndarray, model_name: str, output_path: Path):
    """Lưu biểu đồ Actual vs Predicted vào thư mục assets."""
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5, color="purple", edgecolors="k")
    min_val = min(float(y_test.min()), float(y_pred.min()))
    max_val = max(float(y_test.max()), float(y_pred.max()))
    plt.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Ideal Fit")
    plt.xlabel("Điểm Chất Lượng Thực Tế (Actual Quality)")
    plt.ylabel("Điểm Chất Lượng Dự Đoán (Predicted Quality)")
    plt.title(f"{model_name}: Thực tế vs Dự đoán Chất lượng Rượu")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def run_training_and_evaluation(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    models_dir: Path,
    assets_dir: Path,
):
    """Bước 3 (Training & Evaluation): Huấn luyện Linear Regression & Random Forest, lưu model tốt nhất."""
    print("\n" + "=" * 55)
    print("BƯỚC 3: HUẤN LUYỆN & ĐÁNH GIÁ MÔ HÌNH (MODELING)")
    print("=" * 55)

    # 1. Linear Regression (Baseline)
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    lr_metrics = evaluate_regression(y_test, y_pred_lr)

    print("=== KẾT QUẢ LINEAR REGRESSION ===")
    print(f"• R-squared (R²): {lr_metrics['r2']:.4f}")
    print(f"• Root Mean Squared Error (RMSE): {lr_metrics['rmse']:.4f}")
    print(f"• Mean Absolute Error (MAE): {lr_metrics['mae']:.4f}\n")

    # 2. Random Forest Regressor
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    rf_metrics = evaluate_regression(y_test, y_pred_rf)

    print("=== KẾT QUẢ RANDOM FOREST REGRESSOR ===")
    print(f"• R-squared (R²): {rf_metrics['r2']:.4f}")
    print(f"• Root Mean Squared Error (RMSE): {rf_metrics['rmse']:.4f}")
    print(f"• Mean Absolute Error (MAE): {rf_metrics['mae']:.4f}\n")

    # Bảng so sánh tổng hợp
    summary_df = pd.DataFrame(
        [
            {"Model": "Linear Regression", "R2": lr_metrics["r2"], "RMSE": lr_metrics["rmse"], "MAE": lr_metrics["mae"]},
            {"Model": "Random Forest Regressor", "R2": rf_metrics["r2"], "RMSE": rf_metrics["rmse"], "MAE": rf_metrics["mae"]},
        ]
    )
    print("--- BẢNG SO SÁNH MÔ HÌNH ---")
    print(summary_df.to_string(index=False))

    # Chọn mô hình tốt nhất theo R2 cao hơn
    if rf_metrics["r2"] >= lr_metrics["r2"]:
        best_model = rf_model
        best_name = "RandomForest"
        best_pred = y_pred_rf
    else:
        best_model = lr_model
        best_name = "LinearRegression"
        best_pred = y_pred_lr

    model_path = models_dir / "best_wine_quality_model.pkl"
    joblib.dump(best_model, model_path)
    print(f"\n• Đã lưu mô hình tốt nhất ({best_name}) tại: {model_path}")

    plot_path = assets_dir / "06_actual_vs_predicted.png"
    save_prediction_plot(y_test, best_pred, best_name, plot_path)
    print(f"• Đã lưu biểu đồ đánh giá tại: {plot_path}")


def main():
    project_root = Path(__file__).resolve().parent
    raw_csv_path = project_root / "data" / "raw" / "winequality-red.csv"
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    assets_dir = project_root / "assets"

    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_raw_data(raw_csv_path)
    df_cleaned = run_eda_and_cleaning(df_raw, processed_dir)
    X_train, X_test, y_train, y_test = run_preprocessing(df_cleaned, processed_dir)
    run_training_and_evaluation(X_train, X_test, y_train, y_test, models_dir, assets_dir)

    print("\nHoàn tất toàn bộ pipeline từ dữ liệu thô đến đánh giá và lưu mô hình!")


if __name__ == "__main__":
    main()