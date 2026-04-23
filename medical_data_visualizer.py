import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import data
df = pd.read_csv("medical_examination.csv")

# Add BMI
df['bmi'] = df["weight"] / ((df["height"] / 100) ** 2)

# Add overweight column
df["overweight"] = (df["bmi"] > 25).astype(int)

# Normalize data (0 = good, 1 = bad)
df["cholesterol"] = (df["cholesterol"] > 1).astype(int)
df["gluc"] = (df["gluc"] > 1).astype(int)


# ----------------------------------------
# DRAW CAT PLOT
# ----------------------------------------
def draw_cat_plot():
    # Melt data into long format
    df_cat = pd.melt(
        df,
        id_vars=["cardio"],
        value_vars=["cholesterol", "gluc", "smoke", "alco", "active", "overweight"]
    )

    # Group and count
    df_cat = df_cat.groupby(["cardio", "variable", "value"]).size().reset_index(name="total")

    # Create categorical plot
    fig = sns.catplot(
        data=df_cat,
        x="variable",
        y="total",
        hue="value",
        col="cardio",
        kind="bar"
    )

    # Labels
    fig.set_axis_labels("variable", "total")
    fig.set_titles("cardio = {col_name}")

    return fig.fig  # IMPORTANT for FCC


# ----------------------------------------
# DRAW HEAT MAP
# ----------------------------------------
def draw_heat_map():
    # Clean data using correct conditions
    mask = (
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    )

    df_heat = df[mask]

    # Drop bmi (not part of FCC heatmap)
    df_heat = df_heat.drop(columns=["bmi"])

    # Correlation matrix
    corr = df_heat.corr()

    # Generate mask for upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # Plot heatmap
    fig, ax = plt.subplots(figsize=(12, 10))

    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".1f",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.5},
        ax=ax
    )

    return fig