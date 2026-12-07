"""Generate a concise French PDF report after analysis.py and train.py finish."""
from __future__ import annotations

import json
import os
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak,
)

ROOT = Path(__file__).resolve().parent
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", ROOT / "artifacts")).resolve()


def _format(value, digits=3):
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def generate_report() -> Path:
    metrics_path = ARTIFACTS / "metrics.json"
    summary_path = ARTIFACTS / "eda_summary.json"
    if not metrics_path.exists() or not summary_path.exists():
        raise FileNotFoundError("Run `python analysis.py` and `python train.py` before generating the report.")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    output = ARTIFACTS / "rapport_final.pdf"

    navy = colors.HexColor("#182238")
    blue = colors.HexColor("#3467db")
    pale = colors.HexColor("#eef2f9")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ProjectTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22, leading=28, textColor=navy, alignment=TA_CENTER, spaceAfter=8))
    styles.add(ParagraphStyle(name="SubTitle", parent=styles["Normal"], fontSize=10, leading=15, textColor=colors.HexColor("#6d7890"), alignment=TA_CENTER, spaceAfter=22))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading1"], fontSize=15, leading=20, textColor=blue, spaceBefore=13, spaceAfter=7))
    styles.add(ParagraphStyle(name="BodyTextCustom", parent=styles["BodyText"], fontSize=9, leading=14, textColor=navy, spaceAfter=7))
    styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#68758b"), spaceAfter=7))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#dfe5ef"))
        canvas.line(18 * mm, 15 * mm, 192 * mm, 15 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#7e899c"))
        canvas.drawString(18 * mm, 10 * mm, "Mini-projet Machine Learning · Régression KNN")
        canvas.drawRightString(192 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(output), pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm, topMargin=17 * mm, bottomMargin=22 * mm, title="Prédiction des performances SGEMM par KNN")
    story = [
        Spacer(1, 14 * mm),
        Paragraph("PRÉDICTION DES PERFORMANCES<br/>DES KERNELS SGEMM GPU", styles["ProjectTitle"]),
        Paragraph("Mini-projet Machine Learning · Régression K-Nearest Neighbors", styles["SubTitle"]),
        Paragraph("1. Introduction et objectif", styles["Section"]),
        Paragraph("Ce projet construit une chaîne complète de Machine Learning pour estimer le temps d’exécution d’une configuration de noyau SGEMM GPU. L’objectif est de fournir une prédiction du temps moyen (en millisecondes) à partir de paramètres de configuration, puis de rendre le modèle accessible dans une API Flask et une application web.", styles["BodyTextCustom"]),
        Paragraph("Le seul modèle prédictif utilisé est K-Nearest Neighbors pour la régression (KNeighborsRegressor). La régression est adaptée car la cible est une durée continue; une valeur plus faible indique une exécution plus rapide.", styles["BodyTextCustom"]),
        Paragraph("2. Jeu de données et préparation", styles["Section"]),
        Paragraph("Le jeu de données SGEMM GPU kernel performance provient du dépôt UCI Machine Learning (jeu de données 440). La table source contient 14 variables de configuration et quatre mesures répétées de temps d’exécution. La cible retenue est la moyenne arithmétique de Run1 à Run4. Les colonnes de mesure ne sont pas utilisées comme variables d’entrée afin d’éviter une fuite de la cible.", styles["BodyTextCustom"]),
        Paragraph(f"La préparation a conservé {summary.get('valid_rows', 'n/a'):,} lignes valides sur {summary.get('source_rows', 'n/a'):,} lignes sources, avec {summary.get('feature_count', 14)} variables d’entrée. Les lignes non numériques, non finies ou avec une durée non positive sont écartées.", styles["BodyTextCustom"]),
    ]

    stats = summary.get("descriptive_statistics", {}).get("runtime_ms", {})
    table_data = [["Statistique", "Runtime moyen (ms)"], ["Moyenne", _format(stats.get("mean"))], ["Écart-type", _format(stats.get("std"))], ["Minimum", _format(stats.get("min"))], ["Médiane", _format(stats.get("50%"))], ["Maximum", _format(stats.get("max"))]]
    table = Table(table_data, colWidths=[65 * mm, 60 * mm], hAlign="LEFT")
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), navy), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9), ("BACKGROUND", (0, 1), (-1, -1), pale), ("GRID", (0, 0), (-1, -1), .4, colors.white), ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story += [table, Spacer(1, 4 * mm)]
    heatmap = ARTIFACTS / "plots" / "correlation_heatmap.png"
    distribution = ARTIFACTS / "plots" / "runtime_distribution.png"
    if distribution.exists():
        story += [Image(str(distribution), width=155 * mm, height=96 * mm), Paragraph("Figure 1 — Distribution de la cible, moyenne des quatre mesures en ms.", styles["SmallNote"])]
    if heatmap.exists():
        story += [Image(str(heatmap), width=165 * mm, height=124 * mm), Paragraph("Figure 2 — Corrélations de Pearson entre les variables de configuration et la cible. Une corrélation décrit une association, pas nécessairement un lien causal.", styles["SmallNote"])]

    story += [PageBreak(), Paragraph("3. Modélisation", styles["Section"]),
        Paragraph("Les données valides sont séparées en ensembles d’apprentissage (80 %) et de test (20 %) avec une graine fixe. Le développement du modèle est limité à un échantillon déterministe de 50 000 lignes au maximum afin de rendre les recherches de voisins réalisables sur une machine standard. Les statistiques exploratoires utilisent toutes les lignes valides.", styles["BodyTextCustom"]),
        Paragraph("Les variables sont standardisées au sein d’un pipeline scikit-learn pour éviter que les variables de grande amplitude dominent la distance. Une recherche par validation croisée à trois plis choisit le nombre de voisins, la pondération uniforme ou par distance, et la distance de Manhattan ou euclidienne en minimisant l’erreur absolue moyenne. Le meilleur pipeline KNN est ensuite réentraîné sur tout l’ensemble d’apprentissage.", styles["BodyTextCustom"]),
        Paragraph("KNN est un modèle basé sur les exemples et ne fournit pas de coefficients linéaires. Son comportement dépend des exemples conservés, de la métrique et de la pondération des voisins.", styles["BodyTextCustom"]),
        Paragraph("4. Évaluation", styles["Section"]),
        Paragraph(f"Sur {metrics.get('evaluated_test_rows', 'n/a'):,} observations de test évaluées (tirage déterministe du jeu de test), la MAE est de {_format(metrics.get('mae_ms'))} ms, la MSE de {_format(metrics.get('mse_ms2'), 4)} ms², la RMSE de {_format(metrics.get('rmse_ms'))} ms, et le coefficient R² de {_format(metrics.get('r2'), 4)}. Les paramètres retenus sont : {metrics.get('best_params', {})}.", styles["BodyTextCustom"]),
        Paragraph("La MAE et la RMSE mesurent l’amplitude typique des erreurs dans l’unité de la cible (ms), la MSE pénalise davantage les grandes erreurs, et R² décrit la part de variance expliquée sur l’échantillon évalué. Les valeurs obtenues sont propres à ce split et à cette version de l’expérience.", styles["BodyTextCustom"]),
    ]
    for filename, caption in [("actual_vs_predicted.png", "Figure 3 — Valeurs réelles et prédites; la diagonale représente une prédiction parfaite."), ("residuals.png", "Figure 4 — Résidus (réel moins prédit) en fonction de la prédiction; un nuage sans motif marqué et centré sur zéro est souhaitable.")]:
        path = ARTIFACTS / "plots" / filename
        if path.exists():
            story += [Image(str(path), width=130 * mm, height=95 * mm), Paragraph(caption, styles["SmallNote"])]

    story += [PageBreak(), Paragraph("5. Déploiement : API et application web", styles["Section"]),
        Paragraph("Le pipeline entraîné est sérialisé au format Joblib. Le serveur Flask expose GET /api/health et POST /api/predict. Le POST reçoit un objet JSON contenant les 14 champs de configuration et renvoie prediction_ms, une durée estimée en millisecondes. Les champs manquants, supplémentaires, non numériques ou non finis sont rejetés avec un code HTTP 400. L’interface web sert un formulaire et appelle l’API sur la même origine.", styles["BodyTextCustom"]),
        Paragraph("Exemple d’appel :", styles["BodyTextCustom"]),
        Paragraph('{"MWG":64,"NWG":64,"KWG":16,"MDIMC":8,"NDIMC":8,"MDIMA":8,"NDIMB":8,"KWI":2,"VWM":1,"VWN":1,"STRM":1,"STRN":1,"SA":1,"SB":1}', styles["Code"]),
        Paragraph("6. Conclusion et limites", styles["Section"]),
        Paragraph("Le projet couvre le chargement des données, l’exploration, la préparation, la sélection et l’évaluation du modèle, sa sauvegarde, une API et une interface web. KNN fournit une approche non paramétrique simple pour ce problème de régression. Les performances restent dépendantes de la distribution des configurations, de la qualité des mesures et de l’échantillon utilisé.", styles["BodyTextCustom"]),
        Paragraph("Une estimation n’est pas une garantie de performance sur un autre GPU ou environnement logiciel. La recherche de voisins peut devenir coûteuse lorsque le référentiel augmente; les données de développement sont donc plafonnées. Comme pistes d’amélioration : tester une validation croisée répétée, mesurer l’incertitude, comparer avec des mesures locales et documenter l’environnement matériel. Ces pistes ne changent pas le fait que ce projet n’entraîne et ne sert qu’un modèle KNN.", styles["BodyTextCustom"]),
        Paragraph("Référence : UCI Machine Learning Repository, SGEMM GPU kernel performance (dataset 440), https://archive.ics.uci.edu/dataset/440/sgemm+gpu+kernel+performance.", styles["SmallNote"]),
    ]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"PDF report saved to {output}")
    return output


if __name__ == "__main__":
    generate_report()
