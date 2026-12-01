cd import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

df = pd.read_csv('ml_proj (2).csv')

df_clean = df.copy()
df_clean['Vehicle'] = df_clean['Vehicle'].str.strip().str.title()
df_clean['Weather'] = df_clean['Weather'].str.strip().str.title()
df_clean['Location'] = df_clean['Location'].str.strip()
df_clean['Zone'] = df_clean['Zone'].str.strip()
df_clean['Speed_kmh'] = df_clean['Distance in km'] / (df_clean['Timetaken in km'] / 60.0)

df_clean.to_csv('ml_proj_cleaned.csv', index=False)

print("Shape:", df_clean.shape)
print("\nMissing Values:\n", df_clean.isnull().sum())
print("\nOverall Summary Statistics:\n", df_clean[['Distance in km', 'Timetaken in km', 'Speed_kmh']].describe().round(2))
print("\nSummary by Vehicle:\n", df_clean.groupby('Vehicle')[['Distance in km', 'Timetaken in km', 'Speed_kmh']].agg(['count', 'mean', 'median', 'std']).round(2))
print("\nSummary by Zone:\n", df_clean.groupby('Zone')[['Distance in km', 'Timetaken in km', 'Speed_kmh']].agg(['count', 'mean', 'median', 'std']).round(2))
print("\nSummary by Weather:\n", df_clean.groupby('Weather')[['Distance in km', 'Timetaken in km', 'Speed_kmh']].agg(['count', 'mean', 'median', 'std']).round(2))
print("\nCorrelation (Distance vs. Time Taken):", round(df_clean[['Distance in km', 'Timetaken in km']].corr().iloc[0, 1], 4))

sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.bbox'] = 'tight'

vehicle_order = ['Bike', 'Car', 'Van', 'Bicycle']
palette = {'Bike': '#1f77b4', 'Car': '#ff7f0e', 'Van': '#2ca02c', 'Bicycle': '#d62728'}
zone_order = ['Mainland', 'Island', 'Outskirt']
weather_order = ['Clear', 'Cloudy', 'Hazy', 'Rainy', 'Stormy']

fig, ax = plt.subplots(figsize=(10, 6))
for v in vehicle_order:
    sub = df_clean[df_clean['Vehicle'] == v]
    sns.regplot(
        data=sub,
        x='Distance in km',
        y='Timetaken in km',
        ax=ax,
        label=f"{v} (n={len(sub)})",
        color=palette[v],
        scatter_kws={'alpha': 0.55, 's': 35},
        line_kws={'linewidth': 2}
    )
ax.set_title('Trip Distance vs. Time Taken by Vehicle Type (r = 0.86)', fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('Distance (km)', fontsize=11, fontweight='bold')
ax.set_ylabel('Time Taken (minutes)', fontsize=11, fontweight='bold')
ax.legend(title='Vehicle Type', frameon=True)
plt.tight_layout()
plt.savefig('chart1_regression.png')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
sns.boxplot(
    data=df_clean,
    x='Vehicle',
    y='Timetaken in km',
    order=vehicle_order,
    palette=palette,
    ax=axes[0],
    width=0.55
)
axes[0].set_title('Duration Distribution by Vehicle Type', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Vehicle Type', fontsize=10, fontweight='bold')
axes[0].set_ylabel('Time Taken (minutes)', fontsize=10, fontweight='bold')

sns.violinplot(
    data=df_clean,
    x='Zone',
    y='Timetaken in km',
    order=zone_order,
    palette='muted',
    inner='box',
    ax=axes[1]
)
axes[1].set_title('Duration Distribution by Lagos Zone', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Zone', fontsize=10, fontweight='bold')
axes[1].set_ylabel('Time Taken (minutes)', fontsize=10, fontweight='bold')

plt.suptitle('Trip Duration Breakdown Across Vehicles and Geographic Zones', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('chart2_distributions.png')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
sns.countplot(data=df_clean, x='Weather', order=weather_order, palette='Blues_d', ax=axes[0])
for c in axes[0].containers:
    axes[0].bar_label(c, padding=3, fontsize=9, fontweight='bold')
axes[0].set_title('Trip Volume by Weather Condition', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Weather Condition', fontsize=10, fontweight='bold')
axes[0].set_ylabel('Number of Trips', fontsize=10, fontweight='bold')
axes[0].set_ylim(0, 290)

sns.barplot(
    data=df_clean,
    x='Weather',
    y='Speed_kmh',
    order=weather_order,
    palette='YlOrRd',
    errorbar='sd',
    capsize=0.1,
    ax=axes[1]
)
axes[1].set_title('Mean Effective Speed (km/h) by Weather (±1 SD)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Weather Condition', fontsize=10, fontweight='bold')
axes[1].set_ylabel('Effective Speed (km/h)', fontsize=10, fontweight='bold')

plt.suptitle('Weather Impact on Trip Volume and Travel Speed', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('chart3_weather.png')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
top_locs = df_clean['Location'].value_counts().head(10)
sns.barplot(x=top_locs.values, y=top_locs.index, palette='viridis', ax=axes[0])
for c in axes[0].containers:
    axes[0].bar_label(c, padding=3, fontsize=9)
axes[0].set_title('Top 10 Most Frequent Locations', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Number of Trips', fontsize=10, fontweight='bold')
axes[0].set_ylabel('Location', fontsize=10, fontweight='bold')
axes[0].set_xlim(0, 45)

pivot_speed = (
    df_clean.pivot_table(index='Zone', columns='Vehicle', values='Speed_kmh', aggfunc='mean')
    .reindex(zone_order)[vehicle_order]
)
sns.heatmap(
    pivot_speed,
    annot=True,
    fmt='.1f',
    cmap='YlGnBu',
    cbar_kws={'label': 'Mean Speed (km/h)'},
    ax=axes[1]
)
axes[1].set_title('Mean Speed (km/h): Zone vs. Vehicle', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Vehicle Type', fontsize=10, fontweight='bold')
axes[1].set_ylabel('Zone', fontsize=10, fontweight='bold')

plt.suptitle('Spatial Hotspots and Zone-Vehicle Speed Matrix', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('chart4_spatial_heatmap.png')
plt.show()

X = df_clean[['Vehicle', 'Weather', 'Location', 'Zone', 'Distance in km']]
y = df_clean['Timetaken in km']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

numerical_cols = ['Distance in km']
categorical_cols = ['Vehicle', 'Weather', 'Location', 'Zone']

num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, numerical_cols),
        ('cat', cat_transformer, categorical_cols)
    ]
)

X_train_prepared = preprocessor.fit_transform(X_train)
X_test_prepared = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()
X_train_df = pd.DataFrame(X_train_prepared, columns=feature_names, index=X_train.index)
X_test_df = pd.DataFrame(X_test_prepared, columns=feature_names, index=X_test.index)

models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Random Forest': RandomForestRegressor(n_estimators=200, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
}

results = []
for name, regressor in models.items():
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', regressor)
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    results.append({
        'Model': name,
        'MAE (min)': round(mean_absolute_error(y_test, y_pred), 2),
        'RMSE (min)': round(root_mean_squared_error(y_test, y_pred), 2),
        'R2 Score': round(r2_score(y_test, y_pred), 4)
    })

results_df = pd.DataFrame(results).sort_values(by='R2 Score', ascending=False)
print("\nModel Evaluation Results:\n", results_df.to_string(index=False))