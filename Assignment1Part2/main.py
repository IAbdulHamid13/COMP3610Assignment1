import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder

pd.set_option("display.float_format", lambda x: "%.2f" % x)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)


def load_dataset_csv(file):
    df = pd.read_csv(file)
    return df


# Data Ingestion and Overview
## Load the dataset
df = load_dataset_csv("top_hollywood_grossing_movies.csv")
## Provide an overview that includes data types, missing value counts,and basic statistical summaries.
print("Column data types: ")
print(df.dtypes, "\n")  # Column data types
print("Missing Value count: ")
print(df.isnull().sum(), "\n")  # Missing Value count
print("Statistical Summaries: ")
print(df.describe(), "\n")  # Basic statistical summaries

# Data Preprocessing, Manipulation, and Imputation

cleaned_df = df.dropna(how="all").fillna(
    {"License": "Unknown", "Release Date": "Unknown"}
)
# print("Cleaned Dataset Statistical summaries: \n", cleaned_df.describe())


# Convert Run Time to minutes.
def convert_runtime(runtime_str):
    parts = runtime_str.split()
    hours = 0
    mins = 0
    for i in range(len(parts)):
        if parts[i] == "hr":
            hours = int(parts[i - 1])
        elif parts[i] == "min":
            mins = int(parts[i - 1])
    return hours * 60 + mins


cleaned_df["Run Time (min)"] = cleaned_df["Movie Runtime"].apply(convert_runtime)
cleaned_df = cleaned_df.drop(columns=["Movie Runtime"])

## One-hot encode the Genre field.
exploded_genres = df.explode("Genre")
encoder = OneHotEncoder(dtype=int, sparse_output=False)
encoded_genres = encoder.fit_transform(cleaned_df[["Genre"]])
genre_columns = encoder.get_feature_names_out(["Genre"])
encoded_df = pd.DataFrame(encoded_genres, columns=genre_columns, index=cleaned_df.index)
cleaned_df = pd.concat([cleaned_df.drop(columns=["Genre"]), encoded_df], axis=1)

## Provide a concise explanation of your preprocessing and imputation choices.


# Data Visualizations
def plot_domestic_vs_international():
    total_domestic = cleaned_df["Domestic Sales (in $)"].sum()
    total_international = cleaned_df["International Sales (in $)"].sum()
    plt.bar(["Domestic", "International"], [total_domestic, total_international])
    plt.title("Total Domestic vs International Sales")
    plt.ylabel("Total Sales (in $)")
    plt.show()


def plot_top_genres_by_count():
    genre_counts = cleaned_df[genre_columns].sum().sort_values(ascending=False).head(10)
    plt.bar(genre_counts.index, genre_counts.values)
    plt.title("Top 10 Genres by Movie Count")
    plt.ylabel("Number of Movies")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_sales_by_license():
    license_sales = cleaned_df.groupby("License")["World Sales (in $)"].sum()
    plt.pie(license_sales, labels=license_sales.index, autopct="%1.1f%%")
    plt.title("Sales Distribution by License Rating")
    plt.show()


def plot_runtime_distribution():
    plt.hist(cleaned_df["Run Time (min)"], bins=20)
    plt.title("Runtime Distribution")
    plt.xlabel("Runtime (minutes)")
    plt.ylabel("Number of Movies")
    plt.show()


def plot_sales_correlation():
    plt.scatter(
        cleaned_df["Domestic Sales (in $)"],
        cleaned_df["International Sales (in $)"],
        alpha=0.6,
    )
    plt.title("Domestic vs International Sales")
    plt.xlabel("Domestic Sales (in $)")
    plt.ylabel("International Sales (in $)")
    plt.show()


def plot_top_domestic_genres():
    genre_domestic = (
        cleaned_df[genre_columns]
        .multiply(cleaned_df["Domestic Sales (in $)"], axis=0)
        .sum()
    )
    top_genres = genre_domestic.sort_values(ascending=False).head(10)
    plt.bar(top_genres.index, top_genres.values)
    plt.title("Top Genres by Domestic Sales")
    plt.ylabel("Total Sales (in $)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_top_international_genres():
    genre_international = (
        cleaned_df[genre_columns]
        .multiply(cleaned_df["International Sales (in $)"], axis=0)
        .sum()
    )
    top_genres = genre_international.sort_values(ascending=False).head(10)
    plt.bar(top_genres.index, top_genres.values)
    plt.title("Top Genres by International Sales")
    plt.ylabel("Total Sales (in $)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_sales_boxplot():
    cleaned_df["Total Sales"] = (
        cleaned_df["Domestic Sales (in $)"] + cleaned_df["International Sales (in $)"]
    )
    plt.figure(figsize=(10, 6))
    sns.boxplot(x="License", y="Total Sales", data=cleaned_df)
    plt.yscale("log")
    plt.title("Sales Distribution by License Rating")
    plt.ylabel("Total Sales (log scale)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_top_world_genres():
    genre_world = (
        cleaned_df[genre_columns]
        .multiply(cleaned_df["World Sales (in $)"], axis=0)
        .sum()
    )
    top_genres = genre_world.sort_values(ascending=False).head(10)
    plt.bar(top_genres.index, top_genres.values)
    plt.title("Top Genres by World Sales")
    plt.ylabel("Total Sales (in $)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# Generate all plots
# plot_domestic_vs_international()
# plot_top_genres_by_count()
# plot_sales_by_license()
# plot_runtime_distribution()
# plot_sales_correlation()
plot_top_domestic_genres()
# plot_top_international_genres()
# plot_top_world_genres()



