
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocessar_df(df, features_usadas):
    df = df.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    z = np.abs((df[features_usadas] - df[features_usadas].mean()) / df[features_usadas].std())
    df = df[(z < 4).all(axis=1)]

    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df
