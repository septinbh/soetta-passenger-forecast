"""
train_model.py
==============
Skrip terpisah untuk membangun/melatih model Random Forest sesuai perhitungan manual
pada sheet 'Perhitungan RF' dan menyimpannya ke file pickle (model_rf.pkl).
"""

import os
from rf_model import (
    ManualRandomForestModel,
    build_features,
    compute_metrics,
    forecast_future,
    get_default_dataframe,
    split_train_test,
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_rf.pkl")


def main():
    # 1. Bangun model sesuai perhitungan manual Excel (TAHAP 4, 5, 6, 7)
    model = ManualRandomForestModel(
        mode="manual_exact",
        n_tree=3,
        max_depth=2,
        mtry=2,
        min_samples_leaf=3,
        seed=42,
    )
    model.save_pickle(MODEL_PATH)
    print(f"[OK] Model berhasil disimpan ke: {MODEL_PATH}")

    # 2. Muat kembali dari pickle & verifikasi hasil terhadap perhitungan manual
    loaded_model = ManualRandomForestModel.load_pickle(MODEL_PATH)
    df_raw = get_default_dataframe()
    df_feat = build_features(df_raw)
    df_train, df_test = split_train_test(df_feat)

    y_pred_test = loaded_model.predict(df_test)
    metrics = compute_metrics(df_test["Jumlah Pengunjung"].values, y_pred_test)

    print(f"Jumlah Data Latih : {len(df_train)} periode (Jan 2022 - Des 2025)")
    print(f"Jumlah Data Uji   : {len(df_test)} periode (Jan 2026 - Agu 2026)")
    print(f"MAE Data Uji      : {metrics['MAE']:,.2f} (Excel: 32,324.73)")
    print(f"RMSE Data Uji     : {metrics['RMSE']:,.2f} (Excel: 40,778.00)")
    print(f"MAPE Data Uji     : {metrics['MAPE']:.2f}% (Excel: 13.34%)")

    df_fc = forecast_future(df_feat, loaded_model, horizon=1)
    row_sep = df_fc.iloc[0]
    print(
        f"Prediksi Sep 2026 : T1={row_sep['Prediksi_T1']:,.2f}, "
        f"T2={row_sep['Prediksi_T2']:,.2f}, T3={row_sep['Prediksi_T3']:,.2f}, "
        f"RF={row_sep['Prediksi_RF']:,.2f} (Excel: 247,904.27)"
    )


if __name__ == "__main__":
    main()
