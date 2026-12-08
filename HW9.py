# IA7060 - HW9 - Principal components analysis
# Data: breast_cancer.csv (569 patients, 30 cell measurements, malignant / benign), same file as HW3
# Same split as HW3 (70% training, 30% validation, seed 1): PCA is fitted on the 398 training patients.
# Research question: can the 30 cell measurements be summed up by a few principal components,
# do the components stay the same inside each population (malignant, benign), and does the
# direction of largest variance separate the two groups as well as the discriminant analysis of HW3?
# Course method: eigenvalues / eigenvectors of S, or of R when the units differ;
# share of variance = lambda_i / sum of lambda; keep the components with eigenvalue >= 1;
# with known groups, PCA on the X of each population.
# Comparison: discriminant analysis of HW3 (k = S^-1 d, score t = k'x, SSTR / SSE, cutoff tc).

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

np.set_printoptions(suppress=True, precision=4)
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 20)

FILE = "breast_cancer.csv"
VALID_SHARE = 0.30
SEED = 1                     # same as HW3: same training and validation patients
MIN_EIGEN = 1.0              # keep a component if its eigenvalue >= 1
HW3_VARS = ["worst_perimeter", "worst_concave_points", "worst_texture"]   # chosen in HW3 (forward selection)

C_MALIG = "#eb6834"
C_BENIGN = "#2a78d6"
C_DARK = "#0f4c5c"
C_GREY = "#b8c4cc"

# the 10 features grouped by the kind of information they carry (for the colours of the plots)
FAMILY = {"radius": "size", "perimeter": "size", "area": "size",
          "compactness": "shape", "concavity": "shape", "concave_points": "shape",
          "texture": "texture", "smoothness": "smoothness", "symmetry": "symmetry",
          "fractal_dimension": "fractal dimension"}
FAMILY_COLOR = {"size": "#0f4c5c", "shape": "#eb6834", "texture": "#2a78d6", "smoothness": "#7a9a3a",
                "symmetry": "#8e5ea2", "fractal dimension": "#c9a227"}


def save(name):
    plt.tight_layout()
    plt.savefig(name, dpi=200)
    plt.show()
    plt.close()


def pca_by_hand(X):
    # standardize, R = correlation matrix, eigenvalues / eigenvectors of R, largest first
    R = np.corrcoef(X, rowvar=False)
    lam, vec = np.linalg.eigh(R)                         # eigh: for a symmetric matrix, real values
    order = np.argsort(lam)[::-1]
    lam, vec = lam[order], vec[:, order]
    vec = vec * np.where(vec.sum(axis=0) >= 0, 1, -1)    # sign is free: weights add up to a positive number
    return lam, vec, R


# ---------------- Step 1: data and split (same as HW3) ----------------
print("\n----- STEP 1: DATA -----")

names = ["radius", "texture", "perimeter", "area", "smoothness",
         "compactness", "concavity", "concave_points", "symmetry",
         "fractal_dimension"]
predictors = [f"mean_{n}" for n in names] + [f"se_{n}" for n in names] + [f"worst_{n}" for n in names]
family = [FAMILY[c.split("_", 1)[1]] for c in predictors]
short = [c.replace("concave_points", "conc.pts").replace("fractal_dimension", "fractal") for c in predictors]

# first row of the file is not data (569, 30, malignant, benign)
df = pd.read_csv(FILE, skiprows=1, header=None, names=predictors + ["target"])
df["group"] = np.where(df["target"] == 0, 1, 2)          # group 1 = malignant, group 2 = benign
print("Shape:", df.shape, " missing values:", df.isna().sum().sum())

rng = np.random.default_rng(SEED)
train_idx, valid_idx = [], []
for g in [1, 2]:
    idx = rng.permutation(np.where(df["group"] == g)[0])
    n_train = int(round((1 - VALID_SHARE) * len(idx)))
    train_idx += list(idx[:n_train])
    valid_idx += list(idx[n_train:])
train = df.iloc[sorted(train_idx)].reset_index(drop=True)
valid = df.iloc[sorted(valid_idx)].reset_index(drop=True)

for name, part in [("All", df), ("Training", train), ("Validation", valid)]:
    m = (part["group"] == 1).sum()
    print(f"{name:10s}: {len(part)} patients, {m} malignant, {len(part) - m} benign")

y_tr = train["group"].values
y_va = valid["group"].values
X_tr = train[predictors].values
X_va = valid[predictors].values
p = len(predictors)


# ---------------- Step 2: descriptive statistics (training) ----------------
print("\n----- STEP 2: DESCRIPTIVE STATISTICS (training) -----")

g1 = train[train["group"] == 1]
g2 = train[train["group"] == 2]
rows = []
for v in predictors:
    t_stat, p_val = stats.ttest_ind(g1[v], g2[v], equal_var=False)     # Welch t-test, as in HW3
    rows.append([v, train[v].mean(), train[v].std(), train[v].min(), train[v].max(),
                 g1[v].mean(), g2[v].mean(), t_stat, p_val])
desc = pd.DataFrame(rows, columns=["variable", "mean", "sd", "min", "max",
                                   "mean_malignant", "mean_benign", "t", "p_value"])
print(desc.round(4).to_string(index=False))
print("significant at 5%:", (desc["p_value"] < 0.05).sum(), "of", p)
print("largest / smallest SD:", round(desc["sd"].max(), 4), "/", round(desc["sd"].min(), 6),
      "ratio", round(desc["sd"].max() / desc["sd"].min()))

# the units are very different: SD of each measurement on a log scale
fig, ax = plt.subplots(figsize=(10, 7.5))
yy = np.arange(p)[::-1]
ax.barh(yy, desc["sd"], color=[FAMILY_COLOR[f] for f in family])
ax.set_xscale("log")
ax.set_yticks(yy, short, fontsize=8)
ax.set_xlabel("standard deviation (log scale)")
ax.set_title("Standard deviation of the 30 measurements: from 0.003 to 570")
ax.legend(handles=[Patch(color=c, label=f) for f, c in FAMILY_COLOR.items()], fontsize=8, loc="lower right")
save("step2_scales.png")

# the 10 mean measurements by group, standardized so that they fit on one axis
mean_vars = [f"mean_{n}" for n in names]
z = (train[mean_vars] - train[mean_vars].mean()) / train[mean_vars].std()
fig, ax = plt.subplots(figsize=(13, 5.5))
pos = np.arange(len(mean_vars))
b2 = ax.boxplot([z[v][y_tr == 2] for v in mean_vars], positions=pos - 0.2, widths=0.35, patch_artist=True,
                showfliers=False, medianprops=dict(color="black"))
b1 = ax.boxplot([z[v][y_tr == 1] for v in mean_vars], positions=pos + 0.2, widths=0.35, patch_artist=True,
                showfliers=False, medianprops=dict(color="black"))
for box in b2["boxes"]:
    box.set_facecolor(C_BENIGN)
for box in b1["boxes"]:
    box.set_facecolor(C_MALIG)
ax.set_xticks(pos, [n.replace("_", "\n") for n in names])
ax.axhline(0, color="grey", lw=0.8)
ax.set_ylabel("standardized value (z)")
ax.legend([b2["boxes"][0], b1["boxes"][0]], ["benign", "malignant"])
ax.set_title("The 10 mean measurements in each group (training)")
save("step2_boxplots.png")


# ---------------- Step 3: the 30 measurements overlap (training) ----------------
print("\n----- STEP 3: CORRELATIONS (training) -----")

R = np.corrcoef(X_tr, rowvar=False)
upper = np.abs(R[np.triu_indices(p, k=1)])
print(f"pairs of variables: {len(upper)}; |r| > 0.9: {(upper > 0.9).sum()}, |r| > 0.7: {(upper > 0.7).sum()}")
print(train[["worst_radius", "worst_perimeter", "worst_area"]].corr().round(3))

plt.figure(figsize=(9, 7.5))
plt.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
plt.colorbar(label="correlation r")
plt.xticks(range(p), short, rotation=90, fontsize=7)
plt.yticks(range(p), short, fontsize=7)
plt.title("Correlation matrix R of the 30 measurements (training)")
save("step3_correlation.png")


# ---------------- Step 4: covariance S or correlation R? ----------------
print("\n----- STEP 4: S vs R -----")

lam_S, vec_S = np.linalg.eigh(np.cov(X_tr, rowvar=False))
order = np.argsort(lam_S)[::-1]
lam_S, vec_S = lam_S[order], vec_S[:, order]
share_S = lam_S / lam_S.sum()
top_S = np.argsort(-np.abs(vec_S[:, 0]))[:3]
print("with S: PC1 explains", f"{share_S[0]:.1%}", "; largest weights:",
      {predictors[i]: round(float(abs(vec_S[i, 0])), 3) for i in top_S})

lam, vec, _ = pca_by_hand(X_tr)
share = lam / lam.sum()
cum = np.cumsum(share)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].bar(np.arange(1, 7) - 0.2, share_S[:6] * 100, 0.4, color=C_GREY, label="S (raw units)")
axes[0].bar(np.arange(1, 7) + 0.2, share[:6] * 100, 0.4, color=C_DARK, label="R (standardized)")
axes[0].set_xlabel("principal component")
axes[0].set_ylabel("% of the variance")
axes[0].set_title("Share of the variance of each component")
axes[0].legend()
w_S = np.abs(vec_S[:, 0])
axes[1].barh(np.arange(p)[::-1], w_S, color=[FAMILY_COLOR[f] for f in family])
axes[1].set_yticks(np.arange(p)[::-1], short, fontsize=7)
axes[1].set_xlabel("weight in PC1 of S")
axes[1].set_title("PC1 of S: almost only the 'area' variables")
save("step4_s_vs_r.png")


# ---------------- Step 5: eigenvalues of R (training, all patients) ----------------
print("\n----- STEP 5: EIGENVALUES OF R -----")

q = int((lam >= MIN_EIGEN).sum())
eig_table = pd.DataFrame({"PC": [f"PC{i + 1}" for i in range(p)], "eigenvalue": lam, "share": share,
                          "cumulative": cum})
print(eig_table.head(10).round(4).to_string(index=False))
print(f"sum of eigenvalues = {lam.sum():.2f} (= number of variables)")
print(f"components with eigenvalue >= {MIN_EIGEN}: {q}, together {cum[q - 1]:.1%} of the variance")
print(f"(90% of the variance would need {int(np.argmax(cum >= 0.90) + 1)} components)")

# check with scikit-learn (same eigenvalues, same directions up to the sign)
mean_tr = X_tr.mean(axis=0)
sd_tr = X_tr.std(axis=0, ddof=1)
Z_tr = (X_tr - mean_tr) / sd_tr
sk = PCA().fit(Z_tr)
print("eigenvalues equal to scikit-learn:", np.allclose(lam, sk.explained_variance_))
print("directions equal to scikit-learn:", np.allclose(np.abs(np.sum(vec * sk.components_.T, axis=0)), 1))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].bar(range(1, 16), lam[:15], color=[C_DARK if v >= MIN_EIGEN else C_GREY for v in lam[:15]])
axes[0].axhline(MIN_EIGEN, color=C_MALIG, ls="--", lw=1.5)
axes[0].text(15.4, MIN_EIGEN + 0.2, "eigenvalue = 1", color=C_MALIG, ha="right")
for i in range(q):
    axes[0].text(i + 1, lam[i] + 0.2, f"{share[i]:.0%}", ha="center")
axes[0].set_xticks(range(1, 16))
axes[0].set_xlabel("principal component")
axes[0].set_ylabel("eigenvalue")
axes[0].set_title("Eigenvalues (scree plot)")
axes[1].plot(range(1, 16), cum[:15] * 100, marker="o", color=C_DARK)
axes[1].axhline(90, color=C_GREY, ls=":", lw=1.5)
axes[1].axvline(q, color=C_MALIG, ls="--", lw=1.5)
axes[1].text(q + 0.2, 55, f"{q} components\n{cum[q - 1]:.1%}", color=C_MALIG)
axes[1].set_xticks(range(1, 16))
axes[1].set_xlabel("number of components")
axes[1].set_ylabel("cumulative % of the variance")
axes[1].set_title("Cumulative share of the variance")
save("step5_eigenvalues.png")


# ---------------- Step 6: what each component means (eigenvectors) ----------------
print("\n----- STEP 6: EIGENVECTORS -----")

load = pd.DataFrame(vec[:, :q], index=predictors, columns=[f"PC{i + 1}" for i in range(q)])
for j in range(q):
    top = load.iloc[:, j].abs().sort_values(ascending=False).index[:5]
    print(f"PC{j + 1} ({share[j]:.1%}):", {v: round(float(load.loc[v].iloc[j]), 3) for v in top})
print("PC1 weights: from", round(load["PC1"].min(), 3), "to", round(load["PC1"].max(), 3))

fig, ax = plt.subplots(figsize=(7.5, 10))
im = ax.imshow(load.values, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
plt.colorbar(im, label="weight in the component")
ax.set_xticks(range(q), [f"PC{i + 1}\n{share[i]:.0%}" for i in range(q)])
ax.set_yticks(range(p), short, fontsize=8)
ax.set_title("Eigenvectors: weight of each measurement")
save("step6_loadings.png")

fig, axes = plt.subplots(1, 2, figsize=(13, 8), sharey=True)
for j, ax in enumerate(axes):
    ax.barh(np.arange(p)[::-1], vec[:, j], color=[FAMILY_COLOR[f] for f in family])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_title(f"PC{j + 1} ({share[j]:.0%} of the variance)")
    ax.set_xlabel("weight")
axes[0].set_yticks(np.arange(p)[::-1], short, fontsize=8)
axes[1].legend(handles=[Patch(color=c, label=f) for f, c in FAMILY_COLOR.items()], fontsize=8, loc="lower right")
save("step6_pc1_pc2_weights.png")


# ---------------- Step 7: scores of the patients ----------------
# validation patients: standardized with the TRAINING means and SDs, then the TRAINING eigenvectors
print("\n----- STEP 7: SCORES -----")

Z_va = (X_va - mean_tr) / sd_tr
pc_tr = Z_tr @ vec[:, :q]
pc_va = Z_va @ vec[:, :q]
print("variance of the training scores = eigenvalues:", np.round(pc_tr.var(axis=0, ddof=1), 3))
print("correlation between PC1 and PC2 scores:", round(float(np.corrcoef(pc_tr[:, 0], pc_tr[:, 1])[0, 1]), 4))
print("first validation patient: PC scores", np.round(pc_va[0], 3))
corr_diag = [np.corrcoef(pc_tr[:, j], (y_tr == 1).astype(float))[0, 1] for j in range(q)]
print("correlation of each PC score with 'malignant':", np.round(corr_diag, 3))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)
for ax, sc, yv, title in [(axes[0], pc_tr, y_tr, "training"), (axes[1], pc_va, y_va, "validation")]:
    ax.scatter(sc[yv == 2, 0], sc[yv == 2, 1], s=18, color=C_BENIGN, alpha=0.6, label="benign")
    ax.scatter(sc[yv == 1, 0], sc[yv == 1, 1], s=18, color=C_MALIG, alpha=0.6, label="malignant")
    ax.set_xlabel(f"PC1 ({share[0]:.0%} of the variance)")
    ax.set_title(f"{title} patients")
axes[0].set_ylabel(f"PC2 ({share[1]:.0%} of the variance)")
axes[0].legend()
fig.suptitle("Patients on the first two principal components (colours were not used by PCA)")
save("step7_pc1_pc2.png")

# correlation of each measurement with PC1 and PC2 = weight x sqrt(eigenvalue)
circle = vec[:, :2] * np.sqrt(lam[:2])
fig, ax = plt.subplots(figsize=(7.5, 7.5))
ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="grey"))
for i in range(p):
    ax.annotate("", xy=(circle[i, 0], circle[i, 1]), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=FAMILY_COLOR[family[i]], lw=1.2))
ax.axhline(0, color="grey", lw=0.6)
ax.axvline(0, color="grey", lw=0.6)
ax.set_xlim(-1.1, 1.1)
ax.set_ylim(-1.1, 1.1)
ax.set_aspect("equal")
ax.set_xlabel(f"correlation with PC1 ({share[0]:.0%})")
ax.set_ylabel(f"correlation with PC2 ({share[1]:.0%})")
ax.legend(handles=[Patch(color=c, label=f) for f, c in FAMILY_COLOR.items()], fontsize=8, loc="lower left")
ax.set_title("Correlation circle: each arrow = one measurement")
save("step7_correlation_circle.png")


# ---------------- Step 8: PCA inside each population ----------------
# with two known groups, the PCA of all patients mixes the gap between the groups into the components;
# so PCA is also done on the X of each population (its own means, SDs and R)
print("\n----- STEP 8: PCA INSIDE EACH POPULATION -----")

print(f"PC1 of all patients: {corr_diag[0] ** 2:.0%} of its variance is the gap between the groups (r^2)")
groups = {"all patients": X_tr, "malignant": X_tr[y_tr == 1], "benign": X_tr[y_tr == 2]}
res = {}
for gname, Xg in groups.items():
    lam_g, vec_g, R_g = pca_by_hand(Xg)
    q_g = int((lam_g >= MIN_EIGEN).sum())
    up_g = np.abs(R_g[np.triu_indices(p, k=1)])
    res[gname] = (lam_g, vec_g)
    print(f"{gname:13s} n = {len(Xg)}, pairs |r| > 0.9: {(up_g > 0.9).sum()}, eigenvalues {np.round(lam_g[:7], 2)}")
    print(f"{'':13s} components >= 1: {q_g}, together {lam_g[:q_g].sum() / p:.1%};"
          f" PC1 {lam_g[0] / p:.1%}, PC2 {lam_g[1] / p:.1%}")
    for j in range(2):
        top = np.argsort(-np.abs(vec_g[:, j]))[:5]
        print(f"{'':13s} PC{j + 1}:", {predictors[i]: round(float(vec_g[i, j]), 2) for i in top})

# how similar are the directions? |a'b| = cosine of the angle between two eigenvectors (1 = same direction)
for a, b in [("all patients", "malignant"), ("all patients", "benign"), ("malignant", "benign")]:
    c1 = abs(res[a][1][:, 0] @ res[b][1][:, 0])
    c2 = abs(res[a][1][:, 1] @ res[b][1][:, 1])
    print(f"{a} vs {b}: PC1 {c1:.2f} ({np.degrees(np.arccos(min(c1, 1))):.0f} deg), "
          f"PC2 {c2:.2f} ({np.degrees(np.arccos(min(c2, 1))):.0f} deg)")

# share of size and shape in PC1 and PC2 of each group (sum of squared weights = 1)
size_rows = [i for i, f in enumerate(family) if f == "size"]
shape_rows = [i for i, f in enumerate(family) if f == "shape"]
for gname, (lam_g, vec_g) in res.items():
    for j in range(2):
        print(f"{gname:13s} PC{j + 1}: size {np.sum(vec_g[size_rows, j] ** 2):.0%}, "
              f"shape {np.sum(vec_g[shape_rows, j] ** 2):.0%} of the squared weights")

fig, ax = plt.subplots(figsize=(10, 5))
xs = np.arange(1, 11)
for (gname, (lam_g, _)), col, off in zip(res.items(), [C_DARK, C_MALIG, C_BENIGN], [-0.27, 0, 0.27]):
    ax.bar(xs + off, lam_g[:10], 0.27, color=col, label=gname)
ax.axhline(MIN_EIGEN, color="grey", ls="--", lw=1.2)
ax.set_xticks(xs)
ax.set_xlabel("principal component")
ax.set_ylabel("eigenvalue")
ax.set_title("Eigenvalues: all patients vs inside each population (training)")
ax.legend()
save("step8_eigen_groups.png")

heat = np.column_stack([res[g][1][:, j] for g in res for j in range(2)])
labels = [f"{g}\nPC{j + 1}" for g in ["all", "malignant", "benign"] for j in range(2)]
fig, ax = plt.subplots(figsize=(8.5, 10))
im = ax.imshow(heat, cmap="RdBu_r", vmin=-0.45, vmax=0.45, aspect="auto")
plt.colorbar(im, label="weight in the component")
ax.set_xticks(range(6), labels, fontsize=9)
ax.set_yticks(range(p), short, fontsize=8)
for x in [1.5, 3.5]:
    ax.axvline(x, color="black", lw=1.5)
ax.set_title("PC1 and PC2: all patients vs each population")
save("step8_weights_groups.png")


# ---------------- Step 9: PCA direction vs discriminant direction ----------------
# three scores, each one = a linear combination of the measurements:
#   A. PC1: largest variance, built WITHOUT the diagnosis
#   B. discriminant score of HW3: k = S^-1 d on the 3 variables of the forward selection
#   C. discriminant analysis on the q principal components (PCA first, then k = S^-1 d)
print("\n----- STEP 9: PCA vs DISCRIMINANT ANALYSIS -----")


def lda_weights(X, y):
    # HW3: W = within SS matrix, S = W / (n1 + n2 - 2), k = S^-1 d
    X1, X2 = X[y == 1], X[y == 2]
    d = X1.mean(axis=0) - X2.mean(axis=0)
    W = (X1 - X1.mean(axis=0)).T @ (X1 - X1.mean(axis=0)) + (X2 - X2.mean(axis=0)).T @ (X2 - X2.mean(axis=0))
    return np.linalg.inv(W / (len(X1) + len(X2) - 2)) @ d


def between_within(t, y):
    # SSTR / SSE of a score: gap between the groups compared with the spread inside them
    t1, t2 = t[y == 1], t[y == 2]
    sstr = len(t1) * (t1.mean() - t.mean()) ** 2 + len(t2) * (t2.mean() - t.mean()) ** 2
    sse = ((t1 - t1.mean()) ** 2).sum() + ((t2 - t2.mean()) ** 2).sum()
    return sstr / sse


k_hw3 = lda_weights(train[HW3_VARS].values, y_tr)
k_pcs = lda_weights(pc_tr, y_tr)
print("B. HW3 weights k:", np.round(k_hw3, 4))
print(f"C. weights on PC1..PC{q}:", np.round(k_pcs, 4))

scores = {
    "A. PC1 (no diagnosis)": (pc_tr[:, 0], pc_va[:, 0], 1),
    "B. Discriminant, 3 variables (HW3)": (train[HW3_VARS].values @ k_hw3, valid[HW3_VARS].values @ k_hw3, 3),
    f"C. Discriminant on {q} PCs": (pc_tr @ k_pcs, pc_va @ k_pcs, q),
}
for name, (s_tr, s_va, nvar) in scores.items():
    print(f"{name:38s} SSTR/SSE training {between_within(s_tr, y_tr):.3f}, validation {between_within(s_va, y_va):.3f}")
for v in HW3_VARS:
    print(f"   {v:34s} SSTR/SSE training {between_within(train[v].values, y_tr):.3f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, (name, (s_tr, s_va, nvar)) in zip(axes, scores.items()):
    bins = np.linspace(s_va.min(), s_va.max(), 28)
    ax.hist(s_va[y_va == 2], bins=bins, color=C_BENIGN, alpha=0.55, label="benign")
    ax.hist(s_va[y_va == 1], bins=bins, color=C_MALIG, alpha=0.55, label="malignant")
    ax.axvline(s_va[y_va == 2].mean(), color=C_BENIGN, lw=2, ls="--")
    ax.axvline(s_va[y_va == 1].mean(), color=C_MALIG, lw=2, ls="--")
    ax.set_title(f"{name}\nSSTR/SSE (validation) = {between_within(s_va, y_va):.2f}", fontsize=10)
    ax.set_xlabel("score")
axes[0].set_ylabel("number of validation patients")
axes[0].legend()
save("step9_three_scores.png")


# ---------------- Step 10: classification of the validation patients ----------------
# same rule as HW3 for each score: t >= tc -> malignant; every validation score tried as tc;
# tc = no missed cancer with the fewest false alarms (and, for comparison, the fewest errors)
print("\n----- STEP 10: CLASSIFICATION (validation) -----")


def errors_at(s, y, tc):
    pred = np.where(s >= tc, 1, 2)
    missed = int(((y == 1) & (pred == 2)).sum())
    false_alarm = int(((y == 2) & (pred == 1)).sum())
    return missed, false_alarm


rows = []
for name, (s_tr, s_va, nvar) in scores.items():
    table = pd.DataFrame([(tc, *errors_at(s_va, y_va, tc)) for tc in np.sort(s_va)],
                         columns=["tc", "missed", "false_alarm"])
    table["errors"] = table["missed"] + table["false_alarm"]
    fewest = table.loc[table["errors"].idxmin()]
    no_miss = table[table["missed"] == 0].sort_values("false_alarm").iloc[0]
    n = len(y_va)
    rows.append([name, nvar, int(fewest["errors"]), int(fewest["missed"]), int(no_miss["false_alarm"]),
                 1 - no_miss["false_alarm"] / n, 1 - no_miss["false_alarm"] / (y_va == 2).sum()])
result = pd.DataFrame(rows, columns=["score", "variables", "fewest errors", "missed at fewest",
                                     "false alarms, no cancer missed", "accuracy, no cancer missed",
                                     "specificity, no cancer missed"])
print(result.round(3).to_string(index=False))
print(f"baseline (always benign): {(y_va == 2).mean():.3f}")

desc.to_csv("descriptives_HW9.csv", index=False)
eig_table.to_csv("eigenvalues_HW9.csv", index=False)
load.to_csv("loadings_HW9.csv")
result.to_csv("comparison_HW9.csv", index=False)
print("saved: figures and 4 csv files")
