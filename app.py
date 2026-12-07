import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from data_prep import (UNKNOWN_GENERATION, VALID_PROVINCES, infer_generation,
                       load_clean, make_features, price_segment)

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "Car_Prices_Poland_Kaggle.csv")
MODEL_PATH = os.path.join(BASE_DIR, "pipeline_model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")
ALL_MODELS_PATH = os.path.join(BASE_DIR, "all_models.joblib")

CHARTS = [
    {
        "file": "eda_rozklady.png",
        "title": "1. Eksploracja Danych",
        "badge": "Dane surowe",
        "desc": "",
    },
    {
        "file": "feature_engineering.png",
        "title": "2. Inżynieria Cech",
        "badge": "Nowe cechy",
        "desc": "Macierz korelacji cech numerycznych z ceną oraz krzywa utraty wartości w zależności od wieku auta (car_age).",
    },
    {
        "file": "porownanie_modeli.png",
        "title": "3. Porównanie Modeli",
        "badge": "Benchmark",
        "desc": "Zestawienie współczynnika determinacji R² oraz średniego błędu bezwzględnego MAE [PLN] dla 6 przetestowanych modeli: KNN, drzewa decyzyjnego, Random Forest, sieci neuronowej i XGBoost (na cenie w zł i na log(ceny)).",
    },
    {
        "file": "predykcja_vs_rzeczywistosc.png",
        "title": "4. Predykcja vs Rzeczywistość (XGBoost, log ceny)",
        "badge": "Jakość",
        "desc": "Wykres rozproszenia porównujący ceny z ogłoszeń z wycenami modelu. Im bliżej czerwonej linii y = x, tym dokładniejsza wycena.",
    },
    {
        "file": "diagnostyka_reszt.png",
        "title": "5. Diagnostyka i Rozkład Reszt",
        "badge": "Diagnostyka",
        "desc": "Rozkład reszt (cena rzeczywista minus przewidziana) oraz reszty względem wyceny — błąd bezwzględny rośnie z ceną auta, ale jest wyśrodkowany wokół zera.",
    },
    {
        "file": "waznosc_cech.png",
        "title": "6. Ważność Cech",
        "badge": "Interpretacja",
        "desc": "Ranking cech o największym wpływie na decyzje modelu XGBoost — dominują rocznik/wiek (to ta sama informacja), model auta oraz pojemność silnika.",
    },
]


print("[app] Wczytywanie modelu i danych...", flush=True)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Brak pliku pipeline_model.joblib — uruchom najpierw: python train_model.py"
    )

PIPELINE = joblib.load(MODEL_PATH)
ALL_MODELS = joblib.load(ALL_MODELS_PATH) if os.path.exists(ALL_MODELS_PATH) else {}
DF, RAW_COUNT = load_clean(CSV_PATH)

METRICS = None
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, encoding="utf-8") as f:
        METRICS = json.load(f)

BRAND_MODELS = (
    DF.groupby("mark")["model"]
    .apply(lambda s: sorted(s.unique().tolist()))
    .to_dict()
)
BRANDS = sorted(BRAND_MODELS.keys())
MODEL_GENERATIONS = {
    f"{mark}|{model}": sorted(g for g in gens.unique() if g != UNKNOWN_GENERATION)
    for (mark, model), gens in DF.groupby(["mark", "model"])["generation_name"]
}
FUELS = sorted(DF["fuel"].unique().tolist())

DATASET_STATS = {
    "raw_count": f"{RAW_COUNT:,}".replace(",", " "),
    "clean_count": f"{len(DF):,}".replace(",", " "),
    "removed_count": f"{RAW_COUNT - len(DF):,}".replace(",", " "),
    "brands_count": len(BRANDS),
    "models_count": int(DF["model"].nunique()),
    "year_min": int(DF["year"].min()),
    "year_max": int(DF["year"].max()),
    "median_price": f"{int(DF['price'].median()):,}".replace(",", " "),
    "mean_price": f"{int(DF['price'].mean()):,}".replace(",", " "),
}


@app.template_filter("pln")
def pln_filter(value):
    return f"{value:,.0f}".replace(",", " ")


@app.template_filter("pct")
def pct_filter(value):
    return f"{value * 100:.1f}%"


MODEL_TYPES = {
    "K-Nearest Neighbors (K=7)": "Pamięciowy / Sąsiedztwo (Baseline)",
    "Drzewo decyzyjne": "Pojedyncze drzewo decyzyjne",
    "Random Forest": "Zespół drzew (Bagging)",
    "Sieć neuronowa (MLP)": "Sieć neuronowa 128-64-32, uczona na log(ceny)",
    "XGBoost (cena w zł)": "Zespół drzew (Gradient Boosting)",
    "XGBoost (log ceny)": "Gradient Boosting, uczony na log(ceny)",
}


@app.route("/")
def index():
    available_charts = [
        c
        for c in CHARTS
        if os.path.exists(os.path.join(BASE_DIR, "static", "charts", c["file"]))
    ]
    return render_template(
        "index.html",
        stats=DATASET_STATS,
        charts=available_charts,
        brands=BRANDS,
        brand_models=BRAND_MODELS,
        model_generations=MODEL_GENERATIONS,
        fuels=FUELS,
        provinces=VALID_PROVINCES,
        metrics=METRICS,
        model_types=MODEL_TYPES,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    try:
        mark = str(data.get("mark", "audi")).strip().lower()
        model = str(data.get("model", "a4")).strip().lower()
        year = int(data.get("year", 2017))
        mileage = int(data.get("mileage", 165000))
        fuel = str(data.get("fuel", "Diesel")).strip()
        vol_engine = 0 if fuel == "Electric" else int(data.get("vol_engine", 1968))
        province = str(data.get("province", "Mazowieckie")).strip()
        generation = str(data.get("generation") or "").strip().lower()
    except (ValueError, TypeError) as exc:
        return jsonify({"error": f"Nieprawidłowe parametry wejściowe: {exc}"}), 400

    generation_auto = not generation
    if generation_auto:
        generation = infer_generation(DF, mark, model, year)

    row = make_features(mark, model, year, mileage, vol_engine, fuel, province, generation)
    pred = float(PIPELINE.predict(row)[0])
    pred_round = max(2500, int(round(pred, -2)))

    interval = None
    if METRICS and METRICS.get("price_intervals"):
        seg = METRICS["price_intervals"][price_segment(pred)]
        to_pln = lambda q: max(2500, int(round(pred * seg[q], -2)))
        interval = {
            "segment": seg["label"],
            "p50": [to_pln("q25"), to_pln("q75")],
            "p80": [to_pln("q10"), to_pln("q90")],
        }

    similar = DF[
        (DF["mark"] == mark)
        & (DF["model"] == model)
        & (DF["year"].between(year - 2, year + 2))
    ]
    similar_count = int(len(similar))
    similar_median = int(round(float(similar["price"].median()), -2)) if similar_count > 0 else None

    sanity_mileages = [50000, 150000, 250000]
    sanity_rows = pd.concat(
        [
            make_features(mark, model, year, m, vol_engine, fuel, province, generation)
            for m in sanity_mileages
        ],
        ignore_index=True,
    )
    sanity_preds = [
        {"mileage": m, "price": max(2500, int(round(float(p), -2)))}
        for m, p in zip(sanity_mileages, PIPELINE.predict(sanity_rows))
    ]

    test_metrics = {m["Model"]: m for m in (METRICS or {}).get("models", [])}
    best_name = (METRICS or {}).get("best_model")
    model_preds = []
    for name, model_pipe in ALL_MODELS.items():
        p = max(2500, int(round(float(model_pipe.predict(row)[0]), -2)))
        m = test_metrics.get(name, {})
        model_preds.append({
            "model": name,
            "price": p,
            "diff_pct": round((p / pred_round - 1) * 100, 1),
            "test_mae": m.get("MAE [PLN]"),
            "test_r2": m.get("R2 Score"),
            "is_best": name == best_name,
        })

    return jsonify(
        {
            "price": pred_round,
            "model_predictions": model_preds,
            "interval": interval,
            "similar_count": similar_count,
            "similar_median": similar_median,
            "sanity_mileage": sanity_preds,
            "generation": generation,
            "generation_auto": generation_auto,
        }
    )


@app.route("/api/sample")
def api_sample():
    mark = request.args.get("mark", "").strip().lower()
    fuel = request.args.get("fuel", "").strip()
    sub = DF
    if mark:
        sub = sub[sub["mark"] == mark]
    if fuel:
        sub = sub[sub["fuel"] == fuel]

    total = len(sub)
    if total == 0:
        return jsonify({"total": 0, "rows": []})

    sample_df = sub.sample(n=min(12, total), random_state=None)[
        ["mark", "model", "generation_name", "year", "mileage", "vol_engine", "fuel", "province", "price"]
    ]
    rows = sample_df.to_dict(orient="records")
    return jsonify({"total": total, "rows": rows})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[app] Start serwera: http://127.0.0.1:{port}", flush=True)
    app.run(host="127.0.0.1", port=port, debug=False)
