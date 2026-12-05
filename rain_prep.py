"""Modul bantu proyek RainTomorrow (weatherAUS).

Dipakai oleh notebook DAN aplikasi Streamlit, supaya objek pipeline yang
disimpan ke pickle bisa dibuka lagi di luar notebook.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Musim meteorologis Australia (belahan bumi selatan), sama dengan Bagian 6.
SEASON_BY_MONTH = {
    12: "Summer", 1: "Summer", 2: "Summer",
    3: "Autumn", 4: "Autumn", 5: "Autumn",
    6: "Winter", 7: "Winter", 8: "Winter",
    9: "Spring", 10: "Spring", 11: "Spring",
}

# Fitur turunan cuaca (Kurniawan & Al Hakim, JUTIF 7(4), 2026).
WEATHER_FEATURES = ["TempRange", "HumidityDrop", "PressureDrop", "WindSpeedDiff", "TempDrop"]


def month_to_season(month):
    """Ubah nomor bulan (1-12) menjadi label musim."""
    return SEASON_BY_MONTH[int(month)]


def zona_hujan(prob, batas_waspada=0.35, batas_hujan=0.5):
    """Terjemahkan probabilitas hujan menjadi zona dan kalimat ramah untuk aplikasi.

    Prediksi resmi tetap biner: Yes bila prob >= batas_hujan. Zona 'waspada'
    adalah bagian dari prediksi No yang probabilitasnya mendekati batas_hujan.
    """
    persen = f"{prob:.0%}"
    if prob >= batas_hujan:
        return {"zona": "hujan", "prediksi": "Yes",
                "judul": "Besok kemungkinan hujan",
                "saran": f"Peluang hujan {persen}. Jangan lupa bawa payung."}
    if prob >= batas_waspada:
        return {"zona": "waspada", "prediksi": "No",
                "judul": "Besok kemungkinan tidak hujan, tapi tetap waspada",
                "saran": f"Peluang hujan {persen}. Sebaiknya bawa payung untuk jaga-jaga."}
    return {"zona": "aman", "prediksi": "No",
            "judul": "Besok kemungkinan tidak hujan",
            "saran": f"Peluang hujan {persen}. Tidak perlu bawa payung."}


def add_weather_features(X):
    """Tambah lima fitur turunan; dihitung per baris, tanpa statistik dari data lain."""
    X = X.copy()
    X["TempRange"] = X["MaxTemp"] - X["MinTemp"]
    X["HumidityDrop"] = X["Humidity9am"] - X["Humidity3pm"]
    X["PressureDrop"] = X["Pressure9am"] - X["Pressure3pm"]
    X["WindSpeedDiff"] = X["WindSpeed3pm"] - X["WindSpeed9am"]
    X["TempDrop"] = X["Temp9am"] - X["Temp3pm"]
    return X


class WeatherFeatures(BaseEstimator, TransformerMixin):
    """Versi pipeline dari add_weather_features (dipasang setelah imputasi)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return add_weather_features(X)


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Imputasi Location+Season yang anti-leakage.

    Numerik    : median per (Location, Season) -> Location -> Season -> global.
    Kategorikal: modus per (Location, Season) -> Location -> Season -> global.
    Semua statistik dipelajari saat fit() (hanya dari train) dan disimpan di
    stats_, sehingga transform() untuk test/input baru hanya memakai angka train.
    """

    def __init__(self, group_cols=("Location", "Season")):
        self.group_cols = group_cols

    @staticmethod
    def _mode1(sr):
        m = sr.mode()
        return m.iloc[0] if len(m) else np.nan

    def fit(self, X, y=None):
        X = X.copy()
        keys = list(self.group_cols)
        self.num_cols_ = [c for c in X.select_dtypes(include="number").columns if c not in keys]
        self.cat_cols_ = [c for c in X.columns if c not in keys and c not in self.num_cols_]
        self.stats_ = {}
        for col in self.num_cols_ + self.cat_cols_:
            s = X[col]
            by_group = [X[k] for k in keys]
            if col in self.num_cols_:
                g = s.groupby(by_group, observed=True).median()
                f1 = s.groupby(X[keys[0]], observed=True).median()
                f2 = s.groupby(X[keys[1]], observed=True).median()
                glob = s.median()
            else:
                g = s.groupby(by_group, observed=True).agg(self._mode1)
                f1 = s.groupby(X[keys[0]], observed=True).agg(self._mode1)
                f2 = s.groupby(X[keys[1]], observed=True).agg(self._mode1)
                glob = self._mode1(s)
            self.stats_[col] = (g, f1, f2, glob)
        return self

    def transform(self, X):
        X = X.copy()
        keys = list(self.group_cols)
        idx = pd.MultiIndex.from_frame(X[keys].astype(str))
        for col, (g, f1, f2, glob) in self.stats_.items():
            s = X[col]
            if s.isna().any():
                g_ = g.copy()
                g_.index = g_.index.set_levels([lv.astype(str) for lv in g_.index.levels])
                fill1 = pd.Series(g_.reindex(idx).to_numpy(), index=X.index)
                fill2 = pd.Series(f1.rename(index=str).reindex(X[keys[0]].astype(str)).to_numpy(), index=X.index)
                fill3 = pd.Series(f2.rename(index=str).reindex(X[keys[1]].astype(str)).to_numpy(), index=X.index)
                X[col] = s.fillna(fill1).fillna(fill2).fillna(fill3).fillna(glob)
        return X
