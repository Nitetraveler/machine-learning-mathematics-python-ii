"""Explore telemetry and verify standardisation."""
import numpy as np
from sklearn.preprocessing import StandardScaler as SkScaler

from common import load, Standardizer, FEATURES

tr, va = load("train"), load("val")

print("train shape:", tr.shape)
print(tr["category_name"].value_counts().to_string())

print("\nDescriptive statistics:")
print(
    tr[FEATURES].describe().T[
        ["mean", "std", "min", "max"]
    ].round(2).to_string()
)

print("\nCorrelation (normal rows only):")
print(
    tr.loc[tr.category == 0, FEATURES]
    .corr().round(2).to_string()
)

Xtr = tr[FEATURES].to_numpy(float)
Xva = va[FEATURES].to_numpy(float)

sc = Standardizer().fit(Xtr)

Ztr = sc.transform(Xtr)
Zva = sc.transform(Xva)

ref = SkScaler().fit(Xtr).transform(Xtr)
diff = np.abs(Ztr - ref).max()

print(f"\nmax |ours - sklearn|: {diff:.2e}")
print("train z mean:", np.round(Ztr.mean(0), 6))
print("train z std:", np.round(Ztr.std(0), 6))
print("val z mean:", np.round(Zva.mean(0), 3))

assert diff < 1e-14
assert np.allclose(Ztr.mean(0), 0.0, atol=1e-12)
assert np.allclose(Ztr.std(0), 1.0)
assert np.allclose(sc.mean_, Xtr.mean(0))

print("PASS: Standardiser matches scikit-learn")
print("PASS: Standardiser fitted on training data only")
