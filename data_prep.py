import pandas as pd

CSV_PATH = "Car_Prices_Poland_Kaggle.csv"
REFERENCE_YEAR = 2022

VALID_PROVINCES = [
    "Dolnośląskie", "Kujawsko-pomorskie", "Lubelskie", "Lubuskie",
    "Łódzkie", "Małopolskie", "Mazowieckie", "Opolskie",
    "Podkarpackie", "Podlaskie", "Pomorskie", "Śląskie",
    "Świętokrzyskie", "Warmińsko-mazurskie", "Wielkopolskie", "Zachodniopomorskie",
]

NUM_FEATURES = ["year", "mileage", "vol_engine", "car_age", "mileage_per_year"]
CAT_FEATURES = ["mark", "model", "generation_name", "fuel", "province"]
UNKNOWN_GENERATION = "brak"
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "price"

PRICE_SEGMENTS = [
    (20_000, "< 20 tys. zł"),
    (50_000, "20–50 tys. zł"),
    (100_000, "50–100 tys. zł"),
    (200_000, "100–200 tys. zł"),
    (float("inf"), "> 200 tys. zł"),
]


def price_segment(price):
    for i, (upper, _) in enumerate(PRICE_SEGMENTS):
        if price < upper:
            return i
    return len(PRICE_SEGMENTS) - 1


def add_features(df):
    df = df.copy()
    df["car_age"] = REFERENCE_YEAR - df["year"]
    df["mileage_per_year"] = df["mileage"] / (df["car_age"] + 1)
    return df


def clean(df_raw):
    df = df_raw.drop_duplicates(subset=[c for c in df_raw.columns if c != "Unnamed: 0"]).copy()
    df["mark"] = df["mark"].str.strip().str.lower()
    df["model"] = df["model"].str.strip().str.lower()
    df["fuel"] = df["fuel"].str.strip()
    df["province"] = df["province"].str.strip()
    df["generation_name"] = df["generation_name"].fillna(UNKNOWN_GENERATION).str.strip().str.lower()

    df = df[df["province"].isin(VALID_PROVINCES)]
    df = df[(df["price"] >= 2500) & (df["price"] <= 600000)]
    df = df[(df["year"] >= 1995) & (df["year"] <= REFERENCE_YEAR)]
    df = df[(df["mileage"] >= 500) & (df["mileage"] <= 500000)]
    df = df[
        ((df["fuel"] == "Electric") & (df["vol_engine"] == 0))
        | ((df["vol_engine"] >= 600) & (df["vol_engine"] <= 6500))
    ]

    model_counts = df["model"].value_counts()
    df = df[df["model"].isin(model_counts[model_counts >= 5].index)]
    return add_features(df).reset_index(drop=True)


def load_raw(csv_path=CSV_PATH):
    return pd.read_csv(csv_path)


def load_clean(csv_path=CSV_PATH):
    df_raw = load_raw(csv_path)
    return clean(df_raw), len(df_raw)


def infer_generation(df, mark, model, year):
    sub = df[(df["mark"] == mark) & (df["model"] == model)]
    if sub.empty:
        return UNKNOWN_GENERATION
    nearest = sub.loc[(sub["year"] - year).abs() == (sub["year"] - year).abs().min()]
    return nearest["generation_name"].mode().iloc[0]


def make_features(mark, model, year, mileage, vol_engine, fuel, province,
                  generation=UNKNOWN_GENERATION):
    row = pd.DataFrame([{
        "year": year,
        "mileage": mileage,
        "vol_engine": vol_engine,
        "mark": mark.strip().lower(),
        "model": model.strip().lower(),
        "generation_name": (generation or UNKNOWN_GENERATION).strip().lower(),
        "fuel": fuel.strip(),
        "province": province.strip(),
    }])
    return add_features(row)[ALL_FEATURES]
