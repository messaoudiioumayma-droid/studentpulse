"""StudentPulse : profils flous d'étudiants (Fuzzy C-Means) et alerte de risque d'échec."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import (FEATURES, NUMERIC_FEATURES, BINARY_FEATURES, LABELS_FR,
                      build_features, build_target, load_raw)
from src.profiles import ProfileModel
from src.risk import make_classifier
import ui_extra

st.set_page_config(page_title="StudentPulse", page_icon="🎓", layout="wide")
COLORS = ["#0E7C7B", "#E09F1F", "#7B4B94", "#D1495B", "#3A6EA5", "#6B8F71"]
ROOT = Path(__file__).parent
st.markdown("""<style>
.block-container{padding-top:2rem;max-width:1250px}
h1,h2,h3{letter-spacing:-0.01em}
[data-testid="stMetric"]{background:#fff;border-left:4px solid #0E7C7B;padding:.7rem 1rem;border-radius:4px}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- données & modèles
@st.cache_data
def get_data():
    df = load_raw()
    return df, build_features(df), build_target(df)


@st.cache_resource
def get_profile_model(c: int, m: float):
    _, X, _ = get_data()
    return ProfileModel(c, m=m).fit(X)


@st.cache_resource
def get_classifier(with_g1: bool):
    df, X, y = get_data()
    A = pd.concat([X, df[["G1"]]], axis=1) if with_g1 else X
    return make_classifier().fit(A, y)


def load_metrics():
    p = ROOT / "outputs" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def profile_text(pm, X):
    """Description automatique de chaque profil à partir des écarts à la moyenne."""
    out = []
    for dev in pm.describe(X, top=3):
        parts = [f"{'↑' if v > 0 else '↓'} {LABELS_FR[k]}" for k, v in dev.items()]
        out.append(", ".join(parts))
    return out


def color_for(i):
    return COLORS[i % len(COLORS)]


def scatter_memberships(Z, U, centers=None, title=""):
    dom = U.argmax(axis=1)
    deg = U.max(axis=1)
    fig = go.Figure()
    for i in range(U.shape[1]):
        mask = dom == i
        fig.add_trace(go.Scatter(
            x=Z[mask, 0], y=Z[mask, 1], mode="markers", name=f"Profil {i+1}",
            marker=dict(color=color_for(i), size=5 + 16 * (deg[mask] - 1 / U.shape[1]) / (1 - 1 / U.shape[1]),
                        opacity=0.7, line=dict(width=0.5, color="white")),
            customdata=deg[mask], hovertemplate="PC1 %{x:.2f}<br>PC2 %{y:.2f}<br>appartenance %{customdata:.0%}<extra></extra>"))
    if centers is not None:
        fig.add_trace(go.Scatter(x=centers[:, 0], y=centers[:, 1], mode="markers", name="Centres",
                                 marker=dict(symbol="x", size=13, color="#14213D", line=dict(width=2))))
    fig.update_layout(title=title, height=430, margin=dict(l=10, r=10, t=45, b=10), plot_bgcolor="white",
                      xaxis_title="Composante 1", yaxis_title="Composante 2", legend=dict(orientation="h", y=-0.2))
    return fig


# ----------------------------------------------------------------------------- navigation
df, X, y = get_data()
st.sidebar.title("🎓 StudentPulse")
st.sidebar.caption("Profils flous d'étudiants et alerte de risque d'échec en mathématiques.")
page = st.sidebar.radio("Navigation", ["Tableau de bord", "Prétraitement", "Régression", "Clustering comparé",
                                       "Profils flous", "Algorithme pas à pas", "Règles d'association",
                                       "Évaluation", "Tester un étudiant"])
st.sidebar.divider()
st.sidebar.caption("Données : UCI Student Performance (maths), 395 élèves, 2 écoles portugaises. "
                   "Échec = note finale G3 < 10/20.")

# ----------------------------------------------------------------------------- 1. dashboard
if page == "Tableau de bord":
    st.title("Tableau de bord")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Élèves", len(df))
    c2.metric("En échec (G3 < 10)", f"{y.mean():.0%}")
    c3.metric("Note finale moyenne", f"{df.G3.mean():.1f} / 20")
    c4.metric("Absences moyennes", f"{df.absences.mean():.1f}")

    a, b = st.columns(2)
    fig = px.histogram(df, x="G3", nbins=21, color=y.map({0: "Réussite", 1: "Échec"}),
                       color_discrete_map={"Réussite": "#0E7C7B", "Échec": "#D1495B"},
                       labels={"G3": "Note finale", "color": ""}, title="Distribution des notes finales")
    fig.update_layout(plot_bgcolor="white", height=380, bargap=0.05)
    a.plotly_chart(fig, width="stretch")

    var = b.selectbox("Taux d'échec selon…", [f for f in NUMERIC_FEATURES if f != "absences"],
                      format_func=lambda k: LABELS_FR[k], index=NUMERIC_FEATURES.index("failures"))
    rate = y.groupby(df[var]).agg(["mean", "size"]).reset_index()
    fig = px.bar(rate, x=var, y="mean", text=rate["size"].map(lambda n: f"n={n}"),
                 labels={var: LABELS_FR[var], "mean": "Taux d'échec"}, color_discrete_sequence=["#3A6EA5"])
    fig.update_layout(plot_bgcolor="white", height=380, yaxis_tickformat=".0%", title=f"Taux d'échec par « {LABELS_FR[var]} »")
    b.plotly_chart(fig, width="stretch")

    corr = pd.concat([X, y], axis=1).corr()["at_risk"].drop("at_risk").sort_values()
    fig = px.bar(x=corr.values, y=[LABELS_FR[k] for k in corr.index], orientation="h",
                 labels={"x": "Corrélation avec l'échec", "y": ""}, color=corr.values,
                 color_continuous_scale=["#0E7C7B", "#EEEEEE", "#D1495B"], range_color=[-0.4, 0.4])
    fig.update_layout(height=520, plot_bgcolor="white", coloraxis_showscale=False,
                      title="Quelles variables sont liées à l'échec ? (corrélation de Pearson)")
    st.plotly_chart(fig, width="stretch")
    with st.expander("Voir les données brutes"):
        st.dataframe(df, width="stretch", height=300)

# ----------------------------------------------------------------------------- pages TP (ui_extra.py)
elif page == "Prétraitement":
    ui_extra.page_preprocessing(df, X, y)
elif page == "Régression":
    ui_extra.page_regression(df, X, y)
elif page == "Clustering comparé":
    ui_extra.page_clustering(df, X, y, get_profile_model(3, 2.0).transform(X))
elif page == "Règles d'association":
    ui_extra.page_association(df)

# ----------------------------------------------------------------------------- 2. profils flous
elif page == "Profils flous":
    st.title("Profils flous d'étudiants")
    st.write("Un étudiant n'appartient pas à un seul groupe : Fuzzy C-Means donne un **degré d'appartenance** "
             "à chaque profil. Le clustering utilise uniquement le comportement et le contexte, **jamais les notes**.")
    cc, mm = st.columns(2)
    c = cc.slider("Nombre de profils (c)", 2, 6, 3)
    m = mm.slider("Coefficient de flou (m)", 1.2, 3.0, 2.0, 0.1,
                  help="m proche de 1 : groupes presque nets. m grand : groupes très flous.")
    pm = get_profile_model(c, m)
    Z, U = pm.transform(X), pm.memberships(X)
    k1, k2, k3 = st.columns(3)
    k1.metric("Coefficient de partition", f"{pm.fcm_.partition_coefficient:.3f}",
              help=f"1 = partition nette ; {1/c:.2f} = totalement floue pour c={c}.")
    k2.metric("Indice de Xie-Beni", f"{pm.fcm_.xie_beni(Z):.3f}", help="Plus petit = clusters compacts et séparés.")
    k3.metric("Itérations jusqu'à convergence", pm.fcm_.n_iter_)
    st.plotly_chart(scatter_memberships(Z, U, pm.fcm_.centers_,
                    "Étudiants projetés sur les 2 premières composantes (taille = appartenance au profil dominant)"),
                    width="stretch")
    st.caption(f"Le clustering est fait dans l'espace des {pm.n_components} premières composantes de la PCA "
               f"({pm.pca_.explained_variance_ratio_.sum():.0%} de la variance).")

    st.subheader("Qui sont ces profils ?")
    dom = U.argmax(axis=1)
    texts = profile_text(pm, X)
    rows = []
    for i in range(c):
        w = U[:, i] / U[:, i].sum()
        rows.append({"Profil": f"Profil {i+1}", "Élèves (dominant)": int((dom == i).sum()),
                     "Taux d'échec (pondéré)": float(w @ y.values), "Particularités": texts[i]})
    st.dataframe(pd.DataFrame(rows).style.format({"Taux d'échec (pondéré)": "{:.0%}"}),
                 hide_index=True, width="stretch")
    st.caption(f"Taux d'échec global : {y.mean():.0%}. « ↑ » = au-dessus de la moyenne, « ↓ » = en dessous.")
    ambiguous = (U.max(axis=1) < 0.5).sum()
    st.info(f"**{ambiguous} étudiants** ({ambiguous/len(U):.0%}) ont moins de 50 % d'appartenance à leur profil dominant : "
            "un clustering « dur » les aurait forcés dans une case.")

# ----------------------------------------------------------------------------- 3. pas à pas
elif page == "Algorithme pas à pas":
    st.title("Fuzzy C-Means pas à pas")
    st.write("Chaque itération alterne : (1) recalcul des **centres** pondérés par u^m, "
             "(2) recalcul des **appartenances** selon la distance aux centres. On s'arrête quand elles ne bougent plus.")
    c = st.slider("Nombre de profils (c)", 2, 6, 3, key="c_steps")
    pm = get_profile_model(c, 2.0)
    Z, hist = pm.transform(X), pm.fcm_.history_
    mid = len(hist) // 2
    stages = [("Initialisation", hist[0]), (f"Itération intermédiaire ({hist[mid]['iter']})", hist[mid]),
              (f"Convergence (itération {hist[-1]['iter']})", hist[-1])]
    cols = st.columns(3)
    for col, (name, h) in zip(cols, stages):
        fig = scatter_memberships(Z, h["U"], h["centers"], name)
        fig.update_layout(height=380, showlegend=False)
        col.plotly_chart(fig, width="stretch")
    it = st.select_slider("Explorer une itération précise", options=[h["iter"] for h in hist], value=hist[-1]["iter"])
    st.plotly_chart(scatter_memberships(Z, hist[it]["U"], hist[it]["centers"], f"Itération {it}"), width="stretch")
    deltas = pd.DataFrame({"Itération": [h["iter"] for h in hist[1:]], "Variation max des appartenances": [h["delta"] for h in hist[1:]]})
    fig = px.line(deltas, x="Itération", y="Variation max des appartenances", log_y=True,
                  title="Convergence : variation maximale des appartenances (échelle log)")
    fig.add_hline(y=1e-5, line_dash="dot", annotation_text="seuil d'arrêt 1e-5")
    fig.update_layout(plot_bgcolor="white", height=340)
    st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------- 4. évaluation
elif page == "Évaluation":
    st.title("Évaluation")
    M = load_metrics()
    if M is None:
        st.error("Fichier outputs/metrics.json introuvable. Lancez : python scripts/run_pipeline.py")
        st.stop()
    st.subheader("1. Choix du nombre de profils")
    S = pd.DataFrame(M["c_selection"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=S.c, y=S.partition_coefficient, name="Coefficient de partition (↑)", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=S.c, y=S.silhouette, name="Silhouette (↑)", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=S.c, y=S.xie_beni, name="Xie-Beni (↓)", mode="lines+markers", yaxis="y2"))
    fig.update_layout(plot_bgcolor="white", height=380, xaxis_title="c", yaxis=dict(title="PC / silhouette"),
                      yaxis2=dict(title="Xie-Beni", overlaying="y", side="right"), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")
    st.caption("Le coefficient de partition décroît naturellement avec c : il ne suffit pas seul. c=3 donne la meilleure silhouette "
               "et un minimum local de Xie-Beni ; c=5 a un Xie-Beni un peu plus bas ; nous retenons c=3 par défaut (meilleure silhouette, trois profils faciles à interpréter), et le curseur de la page « Profils flous » permet d'explorer les autres valeurs.")
    st.dataframe(S.style.format({"partition_coefficient": "{:.3f}", "partition_entropy": "{:.3f}",
                                 "xie_beni": "{:.3f}", "silhouette": "{:.3f}"}), hide_index=True, width="stretch")

    st.subheader("2. Prédiction du risque d'échec (régression logistique)")
    names = {"A_comportement_seul": "A. Comportement seul",
             "B_comportement+profils_flous": "B. Comportement + profils flous",
             "C_comportement+G1": "C. Comportement + note G1",
             "D_comportement+G1+profils_flous": "D. Comportement + G1 + profils flous"}
    rows = []
    for k, v in M["risk"].items():
        rows.append({"Scénario": names[k], "Accuracy (CV)": v["cv_mean"]["accuracy"], "F1 (CV)": v["cv_mean"]["f1"],
                     "AUC (CV)": v["cv_mean"]["roc_auc"], "± AUC": v["cv_std"]["roc_auc"], "Accuracy (test)": v["holdout"]["accuracy"]})
    T = pd.DataFrame(rows)
    st.dataframe(T.style.format({c: "{:.3f}" for c in T.columns if c != "Scénario"}), hide_index=True, width="stretch")
    st.caption(f"Référence : prédire « réussite » pour tous donne {M['majority_baseline_accuracy']:.1%} d'accuracy. "
               "Validation croisée 5 plis ; scaler, PCA et clustering sont ajustés sur le train uniquement.")
    sc = st.selectbox("Matrice de confusion (jeu de test 25 %)", list(names), format_func=names.get, index=2)
    cm = np.array(M["risk"][sc]["holdout"]["confusion_matrix"])
    fig = px.imshow(cm, text_auto=True, x=["Prédit réussite", "Prédit échec"], y=["Réel réussite", "Réel échec"],
                    color_continuous_scale=["#FFFFFF", "#0E7C7B"])
    fig.update_layout(height=340, coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")

    A, B = M["risk"]["A_comportement_seul"]["cv_mean"]["roc_auc"], M["risk"]["B_comportement+profils_flous"]["cv_mean"]["roc_auc"]
    Cc = M["risk"]["C_comportement+G1"]["cv_mean"]["roc_auc"]
    st.warning(f"**Lecture honnête des résultats.** Les profils flous n'améliorent pas la prédiction (AUC {A:.3f} → {B:.3f}) : "
               f"ils servent à *comprendre* les étudiants, pas à prédire. En revanche, connaître la note du premier trimestre (G1) "
               f"fait passer l'AUC à {Cc:.3f}. Le comportement seul reste un signal d'alerte précoce modeste.")

# ----------------------------------------------------------------------------- 5. test étudiant
else:
    st.title("Tester sur de nouvelles données")
    pm = get_profile_model(3, 2.0)
    tab1, tab2 = st.tabs(["Un étudiant", "Fichier CSV"])

    def analyse(raw: pd.DataFrame, g1=None):
        Xn = build_features(raw)
        U = pm.memberships(Xn)
        A = pd.concat([Xn, g1], axis=1) if g1 is not None else Xn
        p = get_classifier(g1 is not None).predict_proba(A)[:, 1]
        return U, p

    with tab1:
        st.caption("Les valeurs par défaut sont les médianes du jeu de données.")
        vals, cols = {}, st.columns(3)
        for i, f in enumerate(NUMERIC_FEATURES):
            lo, hi = int(df[f].min()), int(df[f].max())
            vals[f] = cols[i % 3].slider(LABELS_FR[f], lo, hi, int(df[f].median()))
        for i, f in enumerate(BINARY_FEATURES):
            default = df[f].mode()[0] == "yes"
            vals[f] = "yes" if cols[i % 3].checkbox(LABELS_FR[f], value=default) else "no"
        use_g1 = st.checkbox("Ajouter la note du 1er trimestre (G1) pour affiner le risque")
        g1v = st.slider("Note G1 (/20)", 0, 20, 10) if use_g1 else None
        if st.button("Analyser cet étudiant", type="primary"):
            raw = pd.DataFrame([vals])
            U, p = analyse(raw, pd.DataFrame({"G1": [g1v]}) if use_g1 else None)
            a, b = st.columns([3, 2])
            fig = go.Figure(go.Bar(x=[f"Profil {i+1}" for i in range(U.shape[1])], y=U[0],
                                   marker_color=[color_for(i) for i in range(U.shape[1])],
                                   text=[f"{v:.0%}" for v in U[0]], textposition="outside"))
            fig.update_layout(title="Degrés d'appartenance aux profils", yaxis_range=[0, 1.1], yaxis_tickformat=".0%",
                              plot_bgcolor="white", height=360)
            a.plotly_chart(fig, width="stretch")
            level = "élevé" if p[0] >= 0.6 else "modéré" if p[0] >= 0.4 else "faible"
            b.metric("Probabilité d'échec estimée", f"{p[0]:.0%}", help="Sortie de la régression logistique")
            b.write(f"Risque **{level}**. " + ("Modèle avec G1." if use_g1 else "Modèle sans notes (alerte précoce)."))
            b.caption("Estimation statistique issue de 395 élèves : un outil d'aide, pas un verdict.")

    with tab2:
        st.write("Chargez un CSV (séparateur `;`) avec les colonnes du jeu de données. "
                 "Un exemple est fourni : `data/sample_students.csv`.")
        sample = (ROOT / "data" / "sample_students.csv")
        if sample.exists():
            st.download_button("Télécharger l'exemple", sample.read_bytes(), "sample_students.csv", "text/csv")
        up = st.file_uploader("Fichier CSV", type="csv")
        if up is not None:
            try:
                new = pd.read_csv(up, sep=None, engine="python")
                missing = [c for c in FEATURES if c not in new.columns]
                if missing:
                    st.error(f"Colonnes manquantes : {', '.join(missing)}")
                elif new[FEATURES].isna().any().any():
                    st.error("Le fichier contient des valeurs vides dans les colonnes utilisées.")
                else:
                    g1 = new[["G1"]] if "G1" in new.columns and new["G1"].notna().all() else None
                    U, p = analyse(new, g1)
                    res = pd.DataFrame(U, columns=[f"Profil {i+1}" for i in range(U.shape[1])])
                    res.insert(0, "Profil dominant", ["Profil %d" % (k + 1) for k in U.argmax(axis=1)])
                    res["Probabilité d'échec"] = p
                    st.success(f"{len(new)} étudiants analysés" + (" (modèle avec G1)." if g1 is not None else " (modèle sans notes)."))
                    st.dataframe(res.style.format({c: "{:.0%}" for c in res.columns if c != "Profil dominant"}),
                                 width="stretch")
                    st.download_button("Télécharger les résultats", res.to_csv(index=False).encode(), "resultats.csv", "text/csv")
            except Exception as e:  # fichier illisible
                st.error(f"Impossible de lire le fichier : {e}")
