


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# step 1 loading dataset

df = pd.read_csv('dataset copy.csv', index_col=0)

# step 2 cleaning dataset

# rows with missing popularity scores are being removed
df = df.dropna(subset=['popularity'])

# removing duplicate audio tracks
df = df.drop_duplicates(subset=['track_id'])

# step 3 selecting the features and target (popularity)

X = df.drop(columns=[
    'popularity', 'track_id', 'track_name',
    'artists', 'album_name', 'track_genre'
])

y = df['popularity']

# step 4 making sure there are no empty values

print("\nMissing values in each feature:")

print(X.isnull().sum())

print("\nTotal missing values:")

print(X.isnull().sum().sum())

# checking the data types of the features
print("\nFeature data types:")

print(X.dtypes)

# dataset size
print("\nDataset shape:")

print(X.shape)

# looking for non-numerical columns

print("\nNon-numerical columns:")

print(X.select_dtypes(include=['object', 'category']).columns.tolist())


# step 5 splitting the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# step 6 training ML models

# first model - linear regression

model = LinearRegression()

model.fit(X_train, y_train)

# second model - random forest regression

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

print("\nBoth models have been trained successfully!")

# step 7 model evaluation

# predictions of linear regression

y_linear_pred = model.predict(X_test)

linear_mae = mean_absolute_error(y_test, y_linear_pred)

linear_mse = mean_squared_error(y_test, y_linear_pred)

linear_rmse = mean_squared_error(y_test, y_linear_pred) ** 0.5

linear_r2 = r2_score(y_test, y_linear_pred)

# predictions of random forest

y_rf_pred = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, y_rf_pred)

rf_mse = mean_squared_error(y_test, y_rf_pred)

rf_rmse = mean_squared_error(y_test, y_rf_pred) ** 0.5

rf_r2 = r2_score(y_test, y_rf_pred)

# linear regression results

print("\nLINEAR REGRESSION RESULTS")

print("MAE:", linear_mae)

print("MSE:", linear_mse)

print("RMSE:", linear_rmse)

print("R2:", linear_r2)

# random forest results

print("\nRANDOM FOREST RESULTS")

print("MAE:", rf_mae)

print("MSE:", rf_mse)

print("RMSE:", rf_rmse)

print("R2:", rf_r2)

# scatter plots

# linear regression scatter plot

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_linear_pred, alpha=0.3)

plt.plot([0, 100], [0, 100], color='red', linestyle='--')

plt.title('Linear Regression: Actual vs Predicted Popularity')

plt.xlabel('Actual Popularity')

plt.ylabel('Predicted Popularity')

plt.show()

# random forest scatter plot

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_rf_pred, alpha=0.3)

plt.plot([0, 100], [0, 100], color='red', linestyle='--')

plt.title('Random Forest: Actual vs Predicted Popularity')

plt.xlabel('Actual Popularity')

plt.ylabel('Predicted Popularity')

plt.show()


# step 8 exploratory data analysis

# Popularity statistics
print("\nPopularity statistics:")

print(df['popularity'].describe())

print("Skewness:", round(df['popularity'].skew(), 2))

# the correlation with popularity
numeric_df = df.select_dtypes(include='number')

correlations = numeric_df.corr()['popularity'].sort_values(
    ascending=False
)

print("\nCorrelations with popularity:")
print(correlations)

# compare popularity for low and high energy tracks
low_energy = df[df['energy'] < 0.5]['popularity'].mean()

high_energy = df[df['energy'] >= 0.5]['popularity'].mean()

print("\nAverage popularity of low energy tracks:", low_energy)

print("Average popularity of high energy tracks:", high_energy)

# step 9 making visualisations

# popularity histogram
plt.figure(figsize=(8, 5))

sns.histplot(df['popularity'], bins=30, kde=True)

plt.title('Distribution of Spotify Track Popularity')

plt.xlabel('Popularity')

plt.ylabel('Number of Tracks')

plt.show()

# correlation heatmap
plt.figure(figsize=(12, 8))

sns.heatmap(numeric_df.corr(), cmap='coolwarm', annot=True, fmt='.2f')

plt.title('Correlation Heatmap of Numerical Features')

plt.show()

# energy vs popularity scatterplot
plt.figure(figsize=(8, 5))

sns.scatterplot(data=df, x='energy', y='popularity', alpha=0.3)

plt.title('Energy vs Spotify Track Popularity')

plt.xlabel('Energy')

plt.ylabel('Popularity')

plt.show()
