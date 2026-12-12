"""Smoke tests de l'interface : chaque page se charge sans exception."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["Tableau de bord", "Prétraitement", "Régression", "Clustering comparé", "Profils flous",
         "Algorithme pas à pas", "Règles d'association", "Évaluation", "Tester un étudiant"]


def test_every_page_renders_without_exception():
    for page in PAGES:
        at = AppTest.from_file(APP, default_timeout=60).run()
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"{page}: {at.exception}"


def test_single_student_analysis_button_works():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Tester un étudiant").run()
    next(b for b in at.button if b.label == "Analyser cet étudiant").click().run()
    assert not at.exception
    assert any("Probabilité d'échec" in m.label for m in at.metric)
