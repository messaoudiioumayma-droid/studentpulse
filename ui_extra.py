"""Pages Streamlit supplémentaires : prétraitement (TP1), régression (TP2), clustering (TP3/4), règles (TP5/6)."""
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data import NUMERIC_FEATURES, LABELS_FR
from src import preprocessing as pp, regression as rg, clustering as cl, association as asso

COLORS = ["#0E7C7B", "#E09F1F", "#7B4B94", "#D1495B", "#3A6EA5", "#6B8F71", "#8D99AE", "#B5838D"]
GREY = "#B0B7C3"


def _scatter(Z, labels, title, extra=None, names=None):
    fig = go.Figure()
    for lab in sorted(set(labels)):
        m = labels == lab
        nm = "Bruit" if lab == -1 else f"Groupe {lab+1}"
        fig.add_trace(go.Scatter(x=Z[m, 0], y=Z[m, 1], mode="markers", name=nm,
                                 marker=dict(size=7, opacity=0.75, color=GREY if lab == -1 else COLORS[lab % len(COLORS)])))
    if extra is not None:
        fig.add_trace(go.Scatter(x=extra[:, 0], y=extra[:, 1], mode="markers", name=names or "Centres",
                                 marker=dict(symbol="x", size=13, color="#14213D", line=dict(width=2))))
    fig.update_layout(title=title, height=420, plot_bgcolor="white", margin=dict(l=10, r=10, t=45, b=10),
                      xaxis_title="Composante 1", yaxis_title="Composante 2", legend=dict(orientation="h", y=-0.2))
    return fig


def _fail_table(labels, y):
    rows = [{"Groupe": "Bruit" if c == -1 else f"Groupe {c+1}", "Élèves": v["n"], "Taux d'échec": v["taux_echec"]}
            for c, v in cl.failure_by_cluster(labels, y.values).items()]
    st.dataframe(pd.DataFrame(rows).style.format({"Taux d'échec": "{:.0%}"}), hide_index=True, width="stretch")


# ============================================================================ PRÉTRAITEMENT (TP1)
def page_preprocessing(df, X, y):
    st.title("Prétraitement des données")
    st.caption("TP 1 : valeurs manquantes, corrélation, chi², bruit et lissage, normalisation, discrétisation, PCA.")
    t = st.tabs(["Valeurs manquantes", "Corrélation", "Test du chi²", "Bruit et lissage", "Normalisation", "Discrétisation", "PCA"])

    with t[0]:
        st.write(f"Le jeu de données contient **{int(df.isna().sum().sum())} valeur manquante**. Pour tester le remplissage "
                 "quand même, on **masque 5 % des valeurs** de quelques colonnes, on les remplit par la **médiane**, "
                 "et on mesure l'erreur réelle (on connaît les vraies valeurs).")
        st.dataframe(pp.imputation_experiment(df, ["G1", "absences", "age", "studytime"]).style.format(
            {"MAE imputation (médiane)": "{:.2f}"}), hide_index=True, width="stretch")
        st.caption("MAE = erreur absolue moyenne entre la valeur remplie et la vraie valeur. L'imputation par la médiane est "
                   "simple : elle est correcte pour l'âge, mauvaise pour des variables très dispersées comme les absences.")

    with t[1]:
        cols = ["age", "studytime", "failures", "absences", "goout", "Dalc", "Walc", "Medu", "G1", "G2", "G3"]
        C = pp.pearson_matrix(df, cols)
        fig = px.imshow(C.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(height=560, title="Matrice de corrélation de Pearson")
        st.plotly_chart(fig, width="stretch")
        st.caption("G1, G2 et G3 sont très corrélées entre elles ; les variables de comportement le sont faiblement avec G3.")

    with t[2]:
        cat = {"Veut des études sup. (higher)": df["higher"], "Soutien scolaire (schoolsup)": df["schoolsup"],
               "Internet (internet)": df["internet"], "En couple (romantic)": df["romantic"],
               "Échec passé (failures > 0)": df["failures"].gt(0).map({True: "oui", False: "non"}),
               "Résultat (échec / réussite)": y.map({1: "échec", 0: "réussite"})}
        c1, c2 = st.columns(2)
        a = c1.selectbox("Attribut 1", list(cat), index=0)
        b = c2.selectbox("Attribut 2", list(cat), index=5)
        if a == b:
            st.warning("Choisissez deux attributs différents.")
        else:
            r = pp.chi2_test(cat[a], cat[b])
            st.dataframe(r["table"], width="stretch")
            k1, k2, k3 = st.columns(3)
            k1.metric("χ²", f"{r['chi2']:.2f}"); k2.metric("Degrés de liberté", r["dof"]); k3.metric("p-value", f"{r['p_value']:.4f}")
            st.write("**Dépendance significative** (p < 0,05)." if r["p_value"] < 0.05 else "Pas de dépendance significative (p ≥ 0,05).")

    with t[3]:
        c1, c2 = st.columns(2)
        sigma = c1.slider("Écart-type du bruit gaussien", 0.5, 5.0, 2.0, 0.5)
        k = c2.slider("Nombre d'intervalles (binning)", 3, 20, 10)
        noisy = pp.add_gaussian_noise(df["G3"].astype(float), sigma)
        smooth = pp.bin_smooth(noisy, k)
        d = pd.DataFrame({"G3 originale": df["G3"], "G3 bruitée": noisy, "G3 lissée": smooth, "Écart lissée - originale": smooth - df["G3"]})
        st.dataframe(d.head(10).round(2), width="stretch")
        st.metric("Écart-type (lissée − originale)", f"{(smooth - df['G3']).std():.3f}")
        fig = go.Figure()
        for col, colr in [("G3 originale", "#0E7C7B"), ("G3 bruitée", GREY), ("G3 lissée", "#D1495B")]:
            fig.add_trace(go.Histogram(x=d[col], name=col, opacity=0.6, marker_color=colr, nbinsx=25))
        fig.update_layout(barmode="overlay", plot_bgcolor="white", height=360, title="Distribution de G3 : originale, bruitée, lissée")
        st.plotly_chart(fig, width="stretch")

    with t[4]:
        n = pp.normalize(df["age"])
        st.dataframe(n.head(10).round(3), width="stretch")
        st.caption(f"MinMax : valeurs dans [0, 1] (min={n['age_minmax'].min():.0f}, max={n['age_minmax'].max():.0f}). "
                   f"Standard : moyenne {n['age_standard'].mean():.2f}, écart-type {n['age_standard'].std(ddof=0):.2f}.")

    with t[5]:
        var = st.selectbox("Variable à discrétiser en 4 catégories", ["G3", "G1", "age", "absences"])
        q = pp.discretize(df[var])
        st.dataframe(pd.DataFrame({"Effectif": q.value_counts().sort_index(),
                                   "Min": df[var].groupby(q, observed=True).min(), "Max": df[var].groupby(q, observed=True).max()}),
                     width="stretch")

    with t[6]:
        ratio, Z = pp.pca_variance(X)
        fig = go.Figure()
        fig.add_bar(x=[f"PC{i+1}" for i in range(len(ratio))], y=ratio, name="Variance expliquée", marker_color="#3A6EA5")
        fig.add_scatter(x=[f"PC{i+1}" for i in range(len(ratio))], y=np.cumsum(ratio), name="Cumulée", line=dict(color="#D1495B"))
        fig.update_layout(plot_bgcolor="white", height=360, yaxis_tickformat=".0%", title="Variance expliquée par composante")
        st.plotly_chart(fig, width="stretch")
        fig = px.scatter(x=Z[:, 0], y=Z[:, 1], color=y.map({0: "Réussite", 1: "Échec"}),
                         color_discrete_map={"Réussite": "#0E7C7B", "Échec": "#D1495B"}, labels={"x": "PC1", "y": "PC2", "color": ""})
        fig.update_layout(plot_bgcolor="white", height=400, title="Deux premières composantes")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Les 3 premières composantes expliquent {ratio[:3].sum():.0%} de la variance : l'information est répartie sur "
                   "beaucoup de dimensions.")


# ============================================================================ RÉGRESSION (TP2)
def page_regression(df, X, y):
    st.title("Régression")
    st.caption("TP 2 : régression linéaire simple et multiple (cible : note finale G3), bruit et binning, régression logistique (échec).")
    t = st.tabs(["Linéaire simple", "Linéaire multiple", "Bruit et binning", "Logistique"])
    num = ["G1", "G2", "studytime", "failures", "absences", "age", "goout", "Medu"]

    with t[0]:
        f = st.selectbox("Variable explicative", num, format_func=lambda k: LABELS_FR.get(k, k), key="lin_s")
        r = rg.fit_linear(df[[f]], df["G3"])
        a, b, c = st.columns(3)
        a.metric("Pente", f"{r['coef'][f]:.3f}"); b.metric("MSE (test)", f"{r['mse']:.2f}"); c.metric("R² (test)", f"{r['r2']:.2f}")
        xs = np.linspace(df[f].min(), df[f].max(), 50)
        fig = px.scatter(df, x=f, y="G3", opacity=0.5, labels={f: LABELS_FR.get(f, f), "G3": "Note finale G3"})
        fig.add_scatter(x=xs, y=r["model"].predict(pd.DataFrame({f: xs})), name="Droite de régression", line=dict(color="#D1495B", width=3))
        fig.update_layout(plot_bgcolor="white", height=400)
        st.plotly_chart(fig, width="stretch")

    with t[1]:
        feats = st.multiselect("Variables explicatives", num, default=["G1", "G2"], format_func=lambda k: LABELS_FR.get(k, k))
        if not feats:
            st.info("Choisissez au moins une variable.")
        else:
            r = rg.fit_linear(df[feats], df["G3"])
            a, b, c = st.columns(3)
            a.metric("Intercept", f"{r['intercept']:.2f}"); b.metric("MSE (test)", f"{r['mse']:.2f}"); c.metric("R² (test)", f"{r['r2']:.2f}")
            st.dataframe(pd.DataFrame({"Variable": feats, "Coefficient": [r["coef"][k] for k in feats]}).style.format({"Coefficient": "{:.3f}"}),
                         hide_index=True, width="stretch")
            fig = px.scatter(x=r["y_test"], y=r["pred"], labels={"x": "G3 réelle", "y": "G3 prédite"}, opacity=0.6)
            fig.add_scatter(x=[0, 20], y=[0, 20], name="Prédiction parfaite", line=dict(dash="dash", color="#D1495B"))
            fig.update_layout(plot_bgcolor="white", height=400)
            st.plotly_chart(fig, width="stretch")

    with t[2]:
        st.write("Comme dans le TP : on ajoute un **bruit gaussien** et **10 % d'outliers** à G3, on lisse par **binning (k=10)**, "
                 "puis on entraîne sur chaque cible et on mesure l'erreur contre la **vraie** G3.")
        sigma = st.slider("Écart-type du bruit", 0.5, 5.0, 2.0, 0.5, key="sig_reg")
        feats = ["G1", "G2"]
        out, noisy, smooth = rg.noise_binning_experiment(df[feats], df["G3"].astype(float), sigma=sigma)
        st.dataframe(pd.DataFrame([{"Cible d'entraînement": k, "MSE vs vraie G3": v["mse_vs_vraie_cible"],
                                    **{f"coef {n}": v["coef"][n] for n in feats}} for k, v in out.items()]).style.format(
            {"MSE vs vraie G3": "{:.2f}", "coef G1": "{:.3f}", "coef G2": "{:.3f}"}), hide_index=True, width="stretch")
        st.caption("Le bruit et les outliers sont symétriques : la régression par moindres carrés reste presque non biaisée et le "
                   "binning n'apporte pas de gain ici. Le nettoyage serait plus utile avec des outliers asymétriques.")

    with t[3]:
        withg1 = st.checkbox("Inclure la note G1", value=False)
        A = pd.concat([X, df[["G1"]]], axis=1) if withg1 else X
        r = rg.fit_logistic(A, y)
        a, b = st.columns(2)
        a.metric("Accuracy (test)", f"{r['accuracy']:.3f}"); b.metric("F1 (test)", f"{r['f1']:.3f}")
        cm = np.array(r["confusion_matrix"])
        fig = px.imshow(cm, text_auto=True, x=["Prédit réussite", "Prédit échec"], y=["Réel réussite", "Réel échec"],
                        color_continuous_scale=["#FFFFFF", "#0E7C7B"])
        fig.update_layout(height=320, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
        # frontière de décision en 2D : logistique entraînée sur les 2 premières composantes PCA
        _, Z = pp.pca_variance(A, 2)
        clf = LogisticRegression(class_weight="balanced").fit(Z, y)
        gx, gy = np.meshgrid(np.linspace(Z[:, 0].min(), Z[:, 0].max(), 150), np.linspace(Z[:, 1].min(), Z[:, 1].max(), 150))
        p = clf.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
        fig = go.Figure(go.Contour(x=gx[0], y=gy[:, 0], z=p, colorscale=["#CFE8E7", "#FFFFFF", "#F4C7CE"], showscale=False,
                                   contours=dict(start=0.5, end=0.5, size=1, coloring="fill"), opacity=0.8))
        fig.add_trace(go.Contour(x=gx[0], y=gy[:, 0], z=p, contours=dict(start=0.5, end=0.5, size=1, coloring="lines"),
                                 line=dict(color="#14213D", width=3), showscale=False, hoverinfo="skip"))
        for val, nm, col in [(0, "Réussite", "#0E7C7B"), (1, "Échec", "#D1495B")]:
            m = (y == val).values
            fig.add_scatter(x=Z[m, 0], y=Z[m, 1], mode="markers", name=nm, marker=dict(color=col, size=6, opacity=0.7))
        fig.update_layout(plot_bgcolor="white", height=440, title="Frontière de décision (régression logistique sur 2 composantes PCA)",
                          xaxis_title="PC1", yaxis_title="PC2")
        st.plotly_chart(fig, width="stretch")


# ============================================================================ CLUSTERING (TP3/4)
def page_clustering(df, X, y, Z):
    st.title("Clustering comparé")
    st.caption("TP 3 et 4 : K-Means, K-Medoids, DBSCAN, hiérarchique (+ Fuzzy C-Means dans les pages dédiées). "
               "Toutes les méthodes travaillent sur les mêmes 3 composantes PCA des variables comportementales.")
    t = st.tabs(["K-Means", "K-Medoids", "DBSCAN", "Hiérarchique", "Synthèse"])

    with t[0]:
        curve = pd.DataFrame(cl.kmeans_curve(Z, range(1, 11)))
        fig = px.line(curve, x="k", y="inertia", markers=True, labels={"inertia": "Inertie"}, title="Méthode du coude")
        fig.update_layout(plot_bgcolor="white", height=330)
        st.plotly_chart(fig, width="stretch")
        k = st.slider("K", 2, 8, 3, key="km_k")
        labels, centers = cl.run_kmeans(Z, k)
        st.plotly_chart(_scatter(Z, labels, f"K-Means, K={k}", centers), width="stretch")
        st.caption(f"Silhouette : {cl.safe_silhouette(Z, labels):.3f}")
        _fail_table(labels, y)

    with t[1]:
        k = st.slider("K", 2, 8, 3, key="kmed_k")
        km = cl.KMedoids(k).fit(Z)
        st.plotly_chart(_scatter(Z, km.labels_, f"K-Medoids, K={k}", Z[km.medoid_indices_], "Médoïdes"), width="stretch")
        st.caption(f"Silhouette : {cl.safe_silhouette(Z, km.labels_):.3f}. Les médoïdes sont de **vrais étudiants** (centres du groupe).")
        med = df.iloc[km.medoid_indices_][["age", "studytime", "failures", "absences", "goout", "Walc", "G3"]].copy()
        med.insert(0, "Groupe", [f"Groupe {i+1}" for i in range(k)])
        st.dataframe(med, hide_index=True, width="stretch")
        _fail_table(km.labels_, y)

    with t[2]:
        c1, c2 = st.columns(2)
        eps = c1.slider("ε (eps)", 0.2, 1.5, 0.7, 0.1)
        mp = c2.slider("MinPts", 2, 12, 4)
        labels, n_cl, n_noise = cl.run_dbscan(Z, eps, mp)
        a, b = st.columns(2)
        a.metric("Clusters trouvés", n_cl); b.metric("Points de bruit", n_noise)
        st.plotly_chart(_scatter(Z, labels, f"DBSCAN, ε={eps}, MinPts={mp}"), width="stretch")
        st.caption("Avec un ε petit, presque tout devient du bruit ; avec un ε grand, tout fusionne en un seul groupe. "
                   "La silhouette est calculée sans le bruit : à interpréter avec prudence quand le bruit est important.")
        _fail_table(labels, y)

    with t[3]:
        c1, c2 = st.columns(2)
        method = c1.selectbox("Lien", ["average", "complete", "ward"])
        k = c2.slider("Nombre de clusters (coupe)", 2, 8, 3, key="hc_k")
        L, labels = cl.hierarchical(Z, method, k)
        fig, ax = plt.subplots(figsize=(10, 3.6))
        dendrogram(L, truncate_mode="lastp", p=30, ax=ax, color_threshold=L[-(k - 1), 2], no_labels=False)
        ax.set_title(f"Dendrogramme (lien {method}, 30 dernières fusions)")
        ax.set_ylabel("Distance")
        st.pyplot(fig)
        plt.close(fig)
        sil = [{"k": kk, "silhouette": cl.safe_silhouette(Z, cl.hierarchical(Z, method, kk)[1])} for kk in range(2, 9)]
        st.plotly_chart(px.line(pd.DataFrame(sil), x="k", y="silhouette", markers=True, title="Silhouette selon k").update_layout(
            plot_bgcolor="white", height=300), width="stretch")
        _fail_table(labels, y)

    with t[4]:
        k = 3
        rows = []
        lab, _ = cl.run_kmeans(Z, k); rows.append(("K-Means", lab))
        rows.append(("K-Medoids", cl.KMedoids(k).fit(Z).labels_))
        rows.append(("Hiérarchique (average)", cl.hierarchical(Z, "average", k)[1]))
        rows.append(("Hiérarchique (complete)", cl.hierarchical(Z, "complete", k)[1]))
        rows.append(("Hiérarchique (ward)", cl.hierarchical(Z, "ward", k)[1]))
        table = []
        for name, lab in rows:
            sizes = sorted(np.bincount(lab).tolist(), reverse=True)
            table.append({"Méthode": name, "Silhouette": cl.safe_silhouette(Z, lab), "Taille des groupes": str(sizes)})
        dl, ncl, nz = cl.run_dbscan(Z, 0.7, 4)
        table.append({"Méthode": f"DBSCAN (ε=0.7, {ncl} clusters, {nz} bruit)", "Silhouette": cl.safe_silhouette(Z, dl),
                      "Taille des groupes": str(sorted(np.bincount(dl[dl >= 0]).tolist(), reverse=True))})
        st.write("Comparaison à **k = 3 groupes** (même espace de données) :")
        st.dataframe(pd.DataFrame(table).style.format({"Silhouette": "{:.3f}"}), hide_index=True, width="stretch")
        st.caption("Attention : une silhouette élevée n'est pas toujours meilleure. Le lien « average » obtient souvent un score "
                   "élevé en isolant un petit groupe de points atypiques (voir « Taille des groupes »). Les résultats de Fuzzy C-Means "
                   "(silhouette 0,275 pour c=3) sont dans la page « Évaluation ».")


# ============================================================================ RÈGLES D'ASSOCIATION (TP5/6)
@st.cache_data
def _transactions(df):
    return asso.build_transactions(df)


@st.cache_data
def _curves(T):
    sup = [0.1, 0.15, 0.2, 0.25, 0.3]
    conf = [0.4, 0.5, 0.6, 0.7, 0.8]
    a = [{"minsup": s, "Règles": len(r), "Règles intéressantes": len(asso.interesting(r))}
         for s in sup for r in [asso.mine(T, "apriori", s, 0.6)[0]]]
    b = [{"minconf": c, "Règles": len(r), "Règles intéressantes": len(asso.interesting(r))}
         for c in conf for r in [asso.mine(T, "apriori", 0.2, c)[0]]]
    return pd.DataFrame(a), pd.DataFrame(b)


def page_association(df):
    st.title("Règles d'association")
    st.caption("TP 5/6 : chaque étudiant est une transaction, chaque modalité (« studytime=faible », « failures=oui »...) est un item. "
               f"Une règle est *intéressante* si son lift est supérieur à {asso.LIFT_MIN}. Itemsets limités à {asso.MAX_LEN} items.")
    T = _transactions(df)
    with st.expander(f"Transactions : {T.shape[0]} étudiants × {T.shape[1]} items"):
        st.dataframe(T.astype(int).head(15), width="stretch")
    cs, cc = _curves(T)
    t = st.tabs(["Impact de minsup", "Impact de minconf", "Apriori vs FP-Growth"])

    with t[0]:
        fig = px.line(cs, x="minsup", y="Règles intéressantes", markers=True, title="Règles intéressantes selon minsup (minconf = 0,6)")
        fig.update_layout(plot_bgcolor="white", height=340)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(cs, hide_index=True, width="stretch")
        for s in (0.1, 0.3):
            st.write(f"**3 règles intéressantes à minsup = {s}**")
            st.dataframe(asso.top_rules(asso.mine(T, "apriori", s, 0.6)[0], 3).style.format(
                {"Support": "{:.3f}", "Confiance": "{:.3f}", "Lift": "{:.2f}", "Leverage": "{:.3f}"}), hide_index=True, width="stretch")

    with t[1]:
        fig = px.line(cc, x="minconf", y="Règles intéressantes", markers=True, title="Règles intéressantes selon minconf (minsup = 0,2)")
        fig.update_layout(plot_bgcolor="white", height=340)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(cc, hide_index=True, width="stretch")
        for c in (0.4, 0.8):
            st.write(f"**3 règles intéressantes à minconf = {c}**")
            st.dataframe(asso.top_rules(asso.mine(T, "apriori", 0.2, c)[0], 3).style.format(
                {"Support": "{:.3f}", "Confiance": "{:.3f}", "Lift": "{:.2f}", "Leverage": "{:.3f}"}), hide_index=True, width="stretch")

    with t[2]:
        c1, c2, c3 = st.columns(3)
        minsup = c1.slider("minsup", 0.05, 0.4, 0.15, 0.05)
        minconf = c2.slider("minconf", 0.3, 0.9, 0.6, 0.05)
        focus = c3.selectbox("Règles qui prédisent", ["Toutes", "Échec", "Réussite"])
        res, times = {}, {}
        for algo in ("apriori", "fpgrowth"):
            runs = []
            for _ in range(5):
                rules, n_items, el = asso.mine(T, algo, minsup, minconf)
                runs.append(el)
            res[algo] = (rules, n_items); times[algo] = float(np.median(runs))
        same = len(res["apriori"][0]) == len(res["fpgrowth"][0])
        st.dataframe(pd.DataFrame([{"Algorithme": "Apriori", "Itemsets fréquents": res["apriori"][1], "Règles": len(res["apriori"][0]),
                                    "Temps médian (s)": times["apriori"]},
                                   {"Algorithme": "FP-Growth", "Itemsets fréquents": res["fpgrowth"][1], "Règles": len(res["fpgrowth"][0]),
                                    "Temps médian (s)": times["fpgrowth"]}]).style.format({"Temps médian (s)": "{:.4f}"}),
                     hide_index=True, width="stretch")
        st.caption(("Les deux algorithmes trouvent exactement le même nombre de règles. " if same else "Attention : nombres de règles différents. ")
                   + "Temps = médiane de 5 exécutions. Sur un petit jeu de données, la différence de temps dépend surtout de l'implémentation.")
        outcome = None if focus == "Toutes" else focus
        top = asso.top_rules(res["apriori"][0], 5, outcome)
        st.write("**5 règles les plus intéressantes** (triées par lift puis confiance)")
        if top.empty:
            st.info("Aucune règle ne passe ces seuils : baissez minsup ou minconf.")
        else:
            st.dataframe(top.style.format({"Support": "{:.3f}", "Confiance": "{:.3f}", "Lift": "{:.2f}", "Leverage": "{:.3f}"}),
                         hide_index=True, width="stretch")
        st.caption("Support : fréquence de la règle. Confiance : P(conséquence | antécédent). Lift > 1 : corrélation positive. "
                   "Leverage : écart entre le support observé et celui attendu si indépendance.")
