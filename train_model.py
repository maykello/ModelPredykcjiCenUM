import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import xgboost as xgb
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             r2_score, root_mean_squared_error)
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler, TargetEncoder

from data_prep import (ALL_FEATURES, CAT_FEATURES, NUM_FEATURES, PRICE_SEGMENTS,
                       TARGET, clean, load_raw, price_segment)

SEED = 42
SKLEARN_VERSION = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHART_DIR = os.path.join(BASE_DIR, "static", "charts")
MODEL_PATH = os.path.join(BASE_DIR, "pipeline_model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")
ALL_MODELS_PATH = os.path.join(BASE_DIR, "all_models.joblib")

BEST_MODEL = "XGBoost (log ceny)"
LOG_TARGET_MODELS = {"XGBoost (log ceny)", "Sieć neuronowa (MLP)"}


def make_target_encoder():
    if SKLEARN_VERSION >= (1, 9):
        cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
        return TargetEncoder(target_type="continuous", smooth="auto", cv=cv)
    return TargetEncoder(target_type="continuous", smooth="auto", random_state=SEED)


def make_xgb():
    return xgb.XGBRegressor(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.85,
                            colsample_bytree=0.85, random_state=SEED, n_jobs=-1)


def save_chart(name):
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, name), dpi=150)
    plt.close()


def prepare_data():
    print("[1/5] Wczytywanie i czyszczenie danych...", flush=True)
    df_raw = load_raw(os.path.join(BASE_DIR, "Car_Prices_Poland_Kaggle.csv"))
    df = clean(df_raw)
    print(f"      Pozostało {len(df):,} z {len(df_raw):,} ogłoszeń po filtracji.", flush=True)
    return df_raw, df


def eda_charts(df_raw, df):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    df_raw["mark"].value_counts().head(10).plot(kind="bar", ax=axes[0], color="#2563eb")
    axes[0].set_title("Top 10 marek w zbiorze")
    axes[0].set_ylabel("Liczba ogłoszeń")
    df_raw["year"].plot(kind="hist", bins=25, ax=axes[1], color="#10b981", edgecolor="black")
    axes[1].set_title("Rozkład roczników aut")
    axes[1].set_xlabel("Rok produkcji")
    df_raw[df_raw["price"] <= 200000]["price"].plot(
        kind="hist", bins=40, ax=axes[2], color="#f59e0b", edgecolor="black")
    axes[2].set_title("Rozkład cen (do 200 000 PLN)")
    axes[2].set_xlabel("Cena [PLN]")
    save_chart("eda_rozklady.png")

    sample = df.sample(n=min(5000, len(df)), random_state=SEED)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1, 1.2]})
    corr = df[["price", "year", "car_age", "mileage", "vol_engine", "mileage_per_year"]].corr()
    sns.heatmap(corr, annot=True, cmap="Blues", fmt=".2f", ax=axes[0])
    axes[0].set_title("Korelacja cech z ceną pojazdu")
    axes[1].scatter(sample["car_age"], sample["price"], alpha=0.2, s=8, color="#2563eb")
    axes[1].set_title("Cena vs wiek auta (car_age) — krzywa utraty wartości")
    axes[1].set_xlabel("Wiek [lata]")
    axes[1].set_ylabel("Cena [PLN]")
    axes[1].set_ylim(0, 300000)
    save_chart("feature_engineering.png")


def train_and_compare(df):
    print("[2/5] Przygotowanie zbiorów treningowych i testowych...", flush=True)
    X = df[ALL_FEATURES]
    y = df[TARGET].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", Pipeline([("te", make_target_encoder()), ("scale", StandardScaler())]), CAT_FEATURES),
    ])

    models = {
        "K-Nearest Neighbors (K=7)": KNeighborsRegressor(n_neighbors=7, n_jobs=-1),
        "Drzewo decyzyjne": DecisionTreeRegressor(
            max_depth=15, min_samples_leaf=10, random_state=SEED),
        "Random Forest": RandomForestRegressor(
            n_estimators=60, max_depth=14, max_samples=0.4, random_state=SEED, n_jobs=-1),
        "Sieć neuronowa (MLP)": MLPRegressor(
            hidden_layer_sizes=(128, 64, 32), early_stopping=True, max_iter=300,
            random_state=SEED),
        "XGBoost (cena w zł)": make_xgb(),
        "XGBoost (log ceny)": make_xgb(),
    }

    rng = np.random.default_rng(SEED)
    results, trained = [], {}

    print("[3/5] Trenowanie i walidacja modeli...", flush=True)
    for name, model in models.items():
        print(f"      -> Uczenie modelu: {name}...", flush=True)
        pipeline = Pipeline(steps=[("preprocessor", clone(preprocessor)), ("regressor", model)])
        if name in LOG_TARGET_MODELS:
            pipeline = TransformedTargetRegressor(regressor=pipeline, func=np.log, inverse_func=np.exp)

        t0 = time.time()
        if "K-Nearest" in name:
            idx = rng.choice(len(X_train), size=min(25000, len(X_train)), replace=False)
            pipeline.fit(X_train.iloc[idx], y_train.iloc[idx])
            t_train = time.time() - t0
            test_idx = rng.choice(len(X_test), size=min(5000, len(X_test)), replace=False)
            y_true = y_test.iloc[test_idx]
            y_pred = pipeline.predict(X_test.iloc[test_idx])
        else:
            pipeline.fit(X_train, y_train)
            t_train = time.time() - t0
            y_true = y_test
            y_pred = pipeline.predict(X_test)

        r2 = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        mape = mean_absolute_percentage_error(y_true, y_pred) * 100
        rmse = root_mean_squared_error(y_true, y_pred)
        results.append({
            "Model": name,
            "R2 Score": round(r2, 4),
            "MAE [PLN]": round(mae, 0),
            "MAPE [%]": round(mape, 1),
            "RMSE [PLN]": round(rmse, 0),
            "Czas treningu [s]": round(t_train, 2),
        })
        trained[name] = (pipeline, y_pred, y_true)
        print(f"         [OK] R2: {r2:.4f} | MAE: {mae:,.0f} PLN | MAPE: {mape:.1f}% | Czas: {t_train:.2f}s",
              flush=True)

    results_df = pd.DataFrame(results)
    print("\n--- PODSUMOWANIE WYNIKÓW MODELI ---", flush=True)
    print(results_df.to_string(index=False), flush=True)

    xgb_pipeline, y_pred_xgb, y_true_xgb = trained[BEST_MODEL]
    r2_train = r2_score(y_train, xgb_pipeline.predict(X_train))
    ape = np.abs(y_true_xgb - y_pred_xgb) / y_true_xgb * 100
    print(f"\n{BEST_MODEL} R2 train: {r2_train:.4f} | R2 test: {r2_score(y_true_xgb, y_pred_xgb):.4f}")
    print(f"{BEST_MODEL} mediana błędu %: {np.median(ape):.1f}% | 75. percentyl: {np.percentile(ape, 75):.1f}%")

    intervals = price_intervals(y_true_xgb.to_numpy(), y_pred_xgb)
    print("\nPrzedziały niepewności (cena rzeczywista / wycena, zbiór testowy):")
    for seg in intervals:
        print(f"      {seg['label']:>16}: 50% w [{seg['q25']:.2f}, {seg['q75']:.2f}], "
              f"80% w [{seg['q10']:.2f}, {seg['q90']:.2f}]  (n={seg['n']})")

    metrics = {
        "models": results,
        "best_model": BEST_MODEL,
        "xgb_r2_train": round(float(r2_train), 4),
        "xgb_ape_median": round(float(np.median(ape)), 1),
        "xgb_ape_p75": round(float(np.percentile(ape, 75)), 1),
        "price_intervals": intervals,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return results_df, trained


def price_intervals(y_true, y_pred):
    ratio = y_true / y_pred
    seg = np.array([price_segment(p) for p in y_pred])
    out = []
    for i, (upper, label) in enumerate(PRICE_SEGMENTS):
        r = ratio[seg == i]
        out.append({
            "label": label,
            "upper": None if np.isinf(upper) else upper,
            "n": int(len(r)),
            **{f"q{q}": round(float(np.quantile(r, q / 100)), 3) for q in (10, 25, 75, 90)},
        })
    return out


def model_charts(results_df, trained):
    print("[4/5] Generowanie wykresów...", flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    sns.barplot(data=results_df, x="Model", y="R2 Score", hue="Model", ax=axes[0],
                palette="Blues_d", legend=False)
    axes[0].set_title("Współczynnik determinacji R²")
    axes[0].set_ylim(0, 1.0)
    for p in axes[0].patches:
        axes[0].annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2., p.get_height() - 0.05),
                         ha="center", va="center", color="white", fontweight="bold")
    sns.barplot(data=results_df, x="Model", y="MAE [PLN]", hue="Model", ax=axes[1],
                palette="Reds_d", legend=False)
    axes[1].set_title("Średni błąd bezwzględny MAE w PLN")
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height():,.0f} zł", (p.get_x() + p.get_width() / 2., p.get_height() / 2),
                         ha="center", va="center", color="white", fontweight="bold")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=9, rotation=20)
        ax.set_xlabel("")
    save_chart("porownanie_modeli.png")

    xgb_pipeline, y_pred, y_true = trained[BEST_MODEL]
    rng = np.random.default_rng(SEED)
    vis = rng.choice(len(y_true), size=min(3000, len(y_true)), replace=False)
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true.iloc[vis], y_pred[vis], alpha=0.3, s=15, color="#1f77b4")
    plt.plot([0, 350000], [0, 350000], "r--", lw=2, label="Idealna predykcja (y=x)")
    plt.title(f"{BEST_MODEL}: wycena przewidziana vs rzeczywista cena [PLN]")
    plt.xlabel("Rzeczywista cena z ogłoszenia [PLN]")
    plt.ylabel("Wycena przewidziana przez model [PLN]")
    plt.xlim(0, 350000)
    plt.ylim(0, 350000)
    plt.legend()
    save_chart("predykcja_vs_rzeczywistosc.png")

    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sns.histplot(residuals, bins=80, binrange=(-50000, 50000), kde=True, ax=axes[0], color="#2563eb")
    axes[0].set_title("Rozkład reszt (y_true - y_pred)")
    axes[0].set_xlabel("Błąd wyceny [PLN]")
    axes[0].set_xlim(-50000, 50000)
    axes[1].scatter(y_pred[vis], residuals.iloc[vis], alpha=0.3, s=12, color="#10b981")
    axes[1].axhline(0, color="red", ls="--", lw=2)
    axes[1].set_title("Reszty vs wycena modelu")
    axes[1].set_xlabel("Wycena przewidziana [PLN]")
    axes[1].set_ylabel("Reszta [PLN]")
    axes[1].set_xlim(0, 350000)
    save_chart("diagnostyka_reszt.png")

    inner = xgb_pipeline.regressor_ if isinstance(xgb_pipeline, TransformedTargetRegressor) else xgb_pipeline
    importances = inner.named_steps["regressor"].feature_importances_
    imp = pd.Series(importances, index=NUM_FEATURES + CAT_FEATURES).sort_values()
    plt.figure(figsize=(9, 5))
    imp.plot(kind="barh", color="#2563eb")
    plt.title(f"{BEST_MODEL}: ważność cech (gain)")
    plt.xlabel("Ważność")
    save_chart("waznosc_cech.png")
    print(f"      -> Wykresy zapisane w {CHART_DIR}", flush=True)


def export_model(trained):
    print("[5/5] Eksport modeli...", flush=True)
    joblib.dump(trained[BEST_MODEL][0], MODEL_PATH)
    print(f"      -> Najlepszy model: {os.path.basename(MODEL_PATH)}", flush=True)
    joblib.dump({name: pipe for name, (pipe, _, _) in trained.items()}, ALL_MODELS_PATH, compress=3)
    size_mb = os.path.getsize(ALL_MODELS_PATH) / 1e6
    print(f"      -> Wszystkie modele: {os.path.basename(ALL_MODELS_PATH)} ({size_mb:.0f} MB)", flush=True)


if __name__ == "__main__":
    os.makedirs(CHART_DIR, exist_ok=True)
    df_raw, df = prepare_data()
    eda_charts(df_raw, df)
    results_df, trained = train_and_compare(df)
    model_charts(results_df, trained)
    export_model(trained)
    print("\n[SUKCES] Cały trening i eksport zakończony sukcesem!", flush=True)
