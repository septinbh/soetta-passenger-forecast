"""
rf_model.py
===========
Modul model Random Forest Regressor (CART - SSE Minimum) yang terpisah dari app.py.
Mendukung:
1. Model Exact sesuai perhitungan manual Excel (3 Pohon CART, 48 data latih Jan 2022 - Des 2025, 8 data uji Jan - Agu 2026).
2. Pelatihan ulang dinamis dengan parameter yang dapat diubah (n_tree, max_depth, mtry, min_samples_leaf, seed).
3. Serialisasi & deserialisasi ke file pickle (.pkl).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BULAN_LIST = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]
BULAN_MAP = {b: i + 1 for i, b in enumerate(BULAN_LIST)}

FEATURE_COLS = ["X1", "X2", "X3"]
FEATURE_LABELS = {
    "X1": "X1 (Lag-1)",
    "X2": "X2 (Lag-2)",
    "X3": "X3 (Bulan ke-)",
}

# Dataset bawaan 80 observasi (Januari 2020 - Agustus 2026) sesuai TAHAP 1 Excel
DEFAULT_DATA: List[Tuple[int, str, int]] = [
    (2020, "Januari", 186793), (2020, "Februari", 132490), (2020, "Maret", 53124),
    (2020, "April", 420), (2020, "Mei", 396), (2020, "Juni", 909),
    (2020, "Juli", 3119), (2020, "Agustus", 4469), (2020, "September", 7468),
    (2020, "Oktober", 9830), (2020, "November", 14309), (2020, "Desember", 21812),
    (2021, "Januari", 1238), (2021, "Februari", 5958), (2021, "Maret", 10188),
    (2021, "April", 15471), (2021, "Mei", 12775), (2021, "Juni", 13448),
    (2021, "Juli", 5466), (2021, "Agustus", 1071), (2021, "September", 4081),
    (2021, "Oktober", 13700), (2021, "November", 18971), (2021, "Desember", 16696),
    (2022, "Januari", 14073), (2022, "Februari", 15406), (2022, "Maret", 23320),
    (2022, "April", 36061), (2022, "Mei", 57844), (2022, "Juni", 85587),
    (2022, "Juli", 119179), (2022, "Agustus", 121427), (2022, "September", 111033),
    (2022, "Oktober", 112527), (2022, "November", 113729), (2022, "Desember", 124475),
    (2023, "Januari", 115101), (2023, "Februari", 124803), (2023, "Maret", 140859),
    (2023, "April", 99289), (2023, "Mei", 158550), (2023, "Juni", 161114),
    (2023, "Juli", 204000), (2023, "Agustus", 218512), (2023, "September", 190058),
    (2023, "Oktober", 181627), (2023, "November", 186695), (2023, "Desember", 172397),
    (2024, "Januari", 157979), (2024, "Februari", 187641), (2024, "Maret", 160917),
    (2024, "April", 157409), (2024, "Mei", 201574), (2024, "Juni", 225985),
    (2024, "Juli", 271680), (2024, "Agustus", 272849), (2024, "September", 250852),
    (2024, "Oktober", 218170), (2024, "November", 212178), (2024, "Desember", 207019),
    (2025, "Januari", 193433), (2025, "Februari", 199306), (2025, "Maret", 146390),
    (2025, "April", 186523), (2025, "Mei", 233751), (2025, "Juni", 236013),
    (2025, "Juli", 290369), (2025, "Agustus", 304970), (2025, "September", 244404),
    (2025, "Oktober", 254968), (2025, "November", 240330), (2025, "Desember", 230381),
    (2026, "Januari", 212826), (2026, "Februari", 205165), (2026, "Maret", 157262),
    (2026, "April", 227830), (2026, "Mei", 235207), (2026, "Juni", 240681),
    (2026, "Juli", 307051), (2026, "Agustus", 323880),
]

# Parameter & aturan exact dari perhitungan manual Excel (TAHAP 4, 5, 6, 7)
DEFAULT_MANUAL_TREE_SPECS: List[dict] = [
    {
        "name": "Pohon 1 (T1)",
        "root_feature": "X2",
        "root_threshold": 135432.5,
        "left_feature": "X1",
        "left_threshold": 60824.0,
        "right_feature": "X1",
        "right_threshold": 222248.5,
        "leaf_LL": 303498.0 / 6.0,      # 50,583.00
        "leaf_LR": 1024926.0 / 8.0,     # 128,115.75
        "leaf_RL": 4152916.0 / 22.0,    # 188,768.91
        "leaf_RR": 3030377.0 / 12.0,    # 252,531.42
    },
    {
        "name": "Pohon 2 (T2)",
        "root_feature": "X2",
        "root_threshold": 135596.5,
        "left_feature": "X1",
        "left_threshold": 60824.0,
        "right_feature": "X2",
        "right_threshold": 200440.0,
        "leaf_LL": 107978.0 / 3.0,      # 35,992.67
        "leaf_LR": 1730938.0 / 14.0,    # 123,638.43
        "leaf_RL": 2518886.0 / 14.0,    # 179,920.43
        "leaf_RR": 4102167.0 / 17.0,    # 241,303.94
    },
    {
        "name": "Pohon 3 (T3)",
        "root_feature": "X2",
        "root_threshold": 132667.0,
        "left_feature": "X1",
        "left_threshold": 46952.5,
        "right_feature": "X1",
        "right_threshold": 222248.5,
        "leaf_LL": 163443.0 / 6.0,      # 27,240.50
        "leaf_LR": 1217948.0 / 10.0,    # 121,794.80
        "leaf_RL": 3714822.0 / 21.0,    # 176,896.29
        "leaf_RR": 2748652.0 / 11.0,    # 249,877.45
    },
]


@dataclass
class CARTNode:
    """Node untuk pohon regresi CART berbasis minimasi SSE."""
    is_leaf: bool = True
    prediction: float = 0.0
    n_samples: int = 0
    sse: float = 0.0
    feature: Optional[str] = None
    threshold: Optional[float] = None
    left: Optional["CARTNode"] = None
    right: Optional["CARTNode"] = None

    def predict_one(self, x: Dict[str, float]) -> Tuple[float, str]:
        if self.is_leaf:
            return float(self.prediction), f"Daun => {self.prediction:,.2f}"
        val = float(x[self.feature])
        if val <= float(self.threshold):
            pred, sub_path = self.left.predict_one(x)
            return pred, f"{self.feature} ({val:,.0f}) <= {self.threshold:,.2f} -> {sub_path}"
        pred, sub_path = self.right.predict_one(x)
        return pred, f"{self.feature} ({val:,.0f}) > {self.threshold:,.2f} -> {sub_path}"


class ManualRandomForestModel:
    """
    Model Random Forest Regressor (CART - SSE Minimum) yang kompatibel penuh
    dengan perhitungan manual Excel maupun pelatihan ulang dinamis.
    """

    def __init__(
        self,
        mode: str = "manual_exact",
        n_tree: int = 3,
        max_depth: int = 2,
        mtry: int = 2,
        min_samples_leaf: int = 3,
        seed: int = 42,
        manual_specs: Optional[List[dict]] = None,
    ):
        self.mode = mode
        self.n_tree = int(n_tree)
        self.max_depth = int(max_depth)
        self.mtry = int(mtry)
        self.min_samples_leaf = int(min_samples_leaf)
        self.seed = int(seed)
        self.manual_specs: List[dict] = (
            [dict(s) for s in manual_specs]
            if manual_specs is not None
            else [dict(s) for s in DEFAULT_MANUAL_TREE_SPECS]
        )
        self.trees: List[CARTNode] = []
        self.metadata: dict = {
            "train_period": "Januari 2022 - Desember 2025 (No 25-72, n=48)",
            "test_period": "Januari 2026 - Agustus 2026 (No 73-80, n=8)",
            "features": FEATURE_COLS,
            "criterion": "SSE minimum (CART regresi)",
        }
        if self.mode == "manual_exact":
            self._build_from_manual_specs()

    def _build_from_manual_specs(self) -> None:
        """Bangun 3 pohon CART depth-2 persis sesuai TAHAP 5, 6, 7 Excel."""
        self.trees = []
        for spec in self.manual_specs:
            ll_node = CARTNode(is_leaf=True, prediction=float(spec["leaf_LL"]))
            lr_node = CARTNode(is_leaf=True, prediction=float(spec["leaf_LR"]))
            rl_node = CARTNode(is_leaf=True, prediction=float(spec["leaf_RL"]))
            rr_node = CARTNode(is_leaf=True, prediction=float(spec["leaf_RR"]))

            left_node = CARTNode(
                is_leaf=False,
                feature=spec["left_feature"],
                threshold=float(spec["left_threshold"]),
                left=ll_node,
                right=lr_node,
            )
            right_node = CARTNode(
                is_leaf=False,
                feature=spec["right_feature"],
                threshold=float(spec["right_threshold"]),
                left=rl_node,
                right=rr_node,
            )
            root_node = CARTNode(
                is_leaf=False,
                feature=spec["root_feature"],
                threshold=float(spec["root_threshold"]),
                left=left_node,
                right=right_node,
            )
            self.trees.append(root_node)

    @staticmethod
    def _calc_sse(y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        return float(np.sum((y - np.mean(y)) ** 2))

    def _fit_cart_node(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        depth: int,
        rng: np.random.Generator,
    ) -> CARTNode:
        n = len(y)
        node_sse = self._calc_sse(y)
        node_pred = float(np.mean(y)) if n > 0 else 0.0

        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or node_sse == 0.0:
            return CARTNode(is_leaf=True, prediction=node_pred, n_samples=n, sse=node_sse)

        avail_feats = list(X.columns)
        k = min(self.mtry, len(avail_feats))
        chosen_feats = list(rng.choice(avail_feats, size=k, replace=False))

        best_sse = np.inf
        best_feat = None
        best_thresh = None
        best_left_mask = None

        for feat in chosen_feats:
            vals = np.sort(np.unique(X[feat].values))
            if len(vals) < 2:
                continue
            thresholds = (vals[:-1] + vals[1:]) / 2.0
            col_vals = X[feat].values
            for thresh in thresholds:
                left_mask = col_vals <= thresh
                n_left = int(np.sum(left_mask))
                n_right = n - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                sse_total = self._calc_sse(y[left_mask]) + self._calc_sse(y[~left_mask])
                if sse_total < best_sse:
                    best_sse = sse_total
                    best_feat = feat
                    best_thresh = float(thresh)
                    best_left_mask = left_mask

        if best_feat is None:
            return CARTNode(is_leaf=True, prediction=node_pred, n_samples=n, sse=node_sse)

        left_child = self._fit_cart_node(X.loc[best_left_mask], y[best_left_mask], depth + 1, rng)
        right_child = self._fit_cart_node(X.loc[~best_left_mask], y[~best_left_mask], depth + 1, rng)
        return CARTNode(
            is_leaf=False,
            prediction=node_pred,
            n_samples=n,
            sse=node_sse,
            feature=best_feat,
            threshold=best_thresh,
            left=left_child,
            right=right_child,
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ManualRandomForestModel":
        """Latih Random Forest dinamis dengan bootstrap + CART SSE minimum."""
        self.mode = "dynamic_cart"
        rng = np.random.default_rng(self.seed)
        n = len(X_train)
        X_reset = X_train[FEATURE_COLS].reset_index(drop=True)
        y_arr = np.asarray(y_train, dtype=float)

        self.trees = []
        for _ in range(self.n_tree):
            idx = rng.integers(0, n, size=n)
            X_boot = X_reset.iloc[idx].reset_index(drop=True)
            y_boot = y_arr[idx]
            tree = self._fit_cart_node(X_boot, y_boot, depth=0, rng=rng)
            self.trees.append(tree)
        return self

    def predict_one_detailed(self, x1: float, x2: float, x3: float) -> Tuple[float, List[float], List[str]]:
        """Kembalikan (prediksi_rf, list_prediksi_pohon, list_decision_path)."""
        x_dict = {"X1": float(x1), "X2": float(x2), "X3": float(x3)}
        tree_preds: List[float] = []
        tree_paths: List[str] = []
        for tree in self.trees:
            p, path = tree.predict_one(x_dict)
            tree_preds.append(p)
            tree_paths.append(path)

        rf_pred = float(np.mean(tree_preds)) if tree_preds else 0.0
        return rf_pred, tree_preds, tree_paths

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = []
        for _, row in X.iterrows():
            rf_pred, _, _ = self.predict_one_detailed(row["X1"], row["X2"], row["X3"])
            preds.append(rf_pred)
        return np.asarray(preds, dtype=float)

    def save_pickle(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load_pickle(cls, path: str) -> "ManualRandomForestModel":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Objek di {path} bukan ManualRandomForestModel.")
        return obj


# =============================================================================
# FUNGSI PERSIAPAN DATA, EVALUASI, DAN FORECASTING
# =============================================================================
def get_default_dataframe() -> pd.DataFrame:
    return pd.DataFrame(DEFAULT_DATA, columns=["Tahun", "Bulan", "Jumlah Pengunjung"])


def build_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Bentuk fitur persis TAHAP 2 Excel: X1 = Lag-1, X2 = Lag-2, X3 = Bulan ke-."""
    df = df_raw.copy().reset_index(drop=True)
    df["No"] = np.arange(1, len(df) + 1)
    df["Tahun"] = df["Tahun"].astype(int)
    df["Bulan"] = df["Bulan"].astype(str).str.strip()
    df["X3"] = df["Bulan"].map(BULAN_MAP).astype(int)
    df["Jumlah Pengunjung"] = pd.to_numeric(df["Jumlah Pengunjung"], errors="coerce")
    df["Tanggal"] = pd.to_datetime(
        df["Tahun"].astype(str) + "-" + df["X3"].astype(str).str.zfill(2) + "-01"
    )
    df["Periode"] = df["Bulan"] + " " + df["Tahun"].astype(str)
    df["X1"] = df["Jumlah Pengunjung"].shift(1)
    df["X2"] = df["Jumlah Pengunjung"].shift(2)
    return df


def split_train_test(
    df_feat: pd.DataFrame,
    train_start_no: int = 25,
    train_end_no: int = 72,
    test_start_no: int = 73,
    test_end_no: int = 80,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Bagi data latih & uji sesuai TAHAP 3 (default: No 25-72 latih, 73-80 uji)."""
    valid = df_feat.dropna(subset=["X1", "X2", "X3", "Jumlah Pengunjung"]).copy()
    df_train = valid[(valid["No"] >= train_start_no) & (valid["No"] <= train_end_no)].copy()
    df_test = valid[(valid["No"] >= test_start_no) & (valid["No"] <= test_end_no)].copy()
    return df_train, df_test


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return {"MAE": np.nan, "MSE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}
    err = y_true - y_pred
    abs_err = np.abs(err)
    sq_err = err ** 2
    ape = np.where(y_true != 0, abs_err / np.abs(y_true), np.nan)
    mae = float(np.mean(abs_err))
    mse = float(np.mean(sq_err))
    rmse = float(np.sqrt(mse))
    mape = float(np.nanmean(ape) * 100.0)
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - (np.sum(sq_err) / ss_tot)) if ss_tot != 0 else np.nan
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE": mape, "R2": r2 * 100.0}


def next_month_year(tahun: int, bulan_ke: int) -> Tuple[int, int]:
    if bulan_ke == 12:
        return tahun + 1, 1
    return tahun, bulan_ke + 1


def forecast_future(
    df_feat: pd.DataFrame,
    model: ManualRandomForestModel,
    horizon: int = 1,
) -> pd.DataFrame:
    """Forecast rekursif ke depan menggunakan X1 (Lag-1), X2 (Lag-2), dan X3 (Bulan ke-)."""
    history_vals = list(df_feat["Jumlah Pengunjung"].astype(float).values)
    cur_tahun = int(df_feat["Tahun"].iloc[-1])
    cur_bulan = int(df_feat["X3"].iloc[-1])

    rows = []
    for step in range(1, horizon + 1):
        cur_tahun, cur_bulan = next_month_year(cur_tahun, cur_bulan)
        x1 = history_vals[-1]
        x2 = history_vals[-2] if len(history_vals) >= 2 else history_vals[-1]
        x3 = cur_bulan

        rf_hat, tree_preds, _ = model.predict_one_detailed(x1, x2, x3)
        history_vals.append(rf_hat)
        bulan_nama = BULAN_LIST[cur_bulan - 1]
        row = {
            "Langkah": f"t+{step}",
            "Tahun": cur_tahun,
            "Bulan": bulan_nama,
            "Periode": f"{bulan_nama} {cur_tahun}",
            "Tanggal": pd.to_datetime(f"{cur_tahun}-{cur_bulan:02d}-01"),
            "X1 (Lag-1)": x1,
            "X2 (Lag-2)": x2,
            "X3 (Bulan ke-)": x3,
            "Prediksi_T1": tree_preds[0] if len(tree_preds) >= 1 else np.nan,
            "Prediksi_T2": tree_preds[1] if len(tree_preds) >= 2 else np.nan,
            "Prediksi_T3": tree_preds[2] if len(tree_preds) >= 3 else np.nan,
            "Prediksi_RF": rf_hat,
        }
        rows.append(row)
    return pd.DataFrame(rows)
