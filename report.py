"""Generate an academic-style French report for the SGEMM KNN project.

The report is built from the same JSON summaries and plots produced by
``analysis.py`` and ``train.py``. If those artifacts are not present, the
script still produces a clearly labelled methodology draft; it never fabricates
statistics or model scores.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from sgemm import FEATURES, RUN_COLUMNS, TARGET, get_artifacts_dir, sha256_file

ARTIFACTS = get_artifacts_dir()
DEFAULT_OUTPUT = ARTIFACTS / "rapport_final.pdf"
REPORT_DATE = "Décembre 2026"
PAGE_WIDTH, PAGE_HEIGHT = A4
CONTENT_WIDTH = 174 * mm

NAVY = colors.HexColor("#202020")
INK = colors.HexColor("#222222")
MID_GREY = colors.HexColor("#666666")
LIGHT_GREY = colors.HexColor("#e6e6e6")
PALE_GREY = colors.HexColor("#f5f5f5")
WHITE = colors.white

FEATURE_INFO = {
    "MWG": "Paramètre de tuilage associé à la dimension M.",
    "NWG": "Paramètre de tuilage associé à la dimension N.",
    "KWG": "Paramètre de tuilage associé à la dimension K.",
    "MDIMC": "Dimension locale du workgroup pour le calcul de C.",
    "NDIMC": "Dimension locale du workgroup pour le calcul de C.",
    "MDIMA": "Paramètre de forme de la mémoire locale pour A.",
    "NDIMB": "Paramètre de forme de la mémoire locale pour B.",
    "KWI": "Facteur de déroulage de la boucle du kernel.",
    "VWM": "Largeur de vectorisation associée à M.",
    "VWN": "Largeur de vectorisation associée à N.",
    "STRM": "Indicateur de stride pour l'accès mémoire selon M.",
    "STRN": "Indicateur de stride pour l'accès mémoire selon N.",
    "SA": "Indicateur de mise en cache locale de la matrice A.",
    "SB": "Indicateur de mise en cache locale de la matrice B.",
}


def _register_report_fonts() -> dict[str, str]:
    """Use an installed serif font when possible, retaining a built-in fallback."""
    font_sets = [
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation2"),
        Path("/usr/share/fonts/truetype/liberation"),
    ]
    candidates = [
        ("DejaVuSerif", "DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf",
         "DejaVuSerif-Italic.ttf", "DejaVuSerif-BoldItalic.ttf"),
        ("LiberationSerif", "LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf",
         "LiberationSerif-Italic.ttf", "LiberationSerif-BoldItalic.ttf"),
    ]
    for directory in font_sets:
        for family, regular_file, bold_file, italic_file, bold_italic_file in candidates:
            paths = [directory / name for name in
                     (regular_file, bold_file, italic_file, bold_italic_file)]
            if not all(path.is_file() for path in paths):
                continue
            names = [f"Project{family}{suffix}" for suffix in
                     ("Regular", "Bold", "Italic", "BoldItalic")]
            for name, path in zip(names, paths):
                if name not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(name, str(path)))
            pdfmetrics.registerFontFamily(
                "ProjectSerif", normal=names[0], bold=names[1],
                italic=names[2], boldItalic=names[3],
            )
            return {
                "regular": names[0], "bold": names[1],
                "italic": names[2], "bold_italic": names[3],
                "mono": "Courier",
            }

    pdfmetrics.registerFontFamily(
        "ProjectSerif", normal="Times-Roman", bold="Times-Bold",
        italic="Times-Italic", boldItalic="Times-BoldItalic",
    )
    return {
        "regular": "Times-Roman", "bold": "Times-Bold",
        "italic": "Times-Italic", "bold_italic": "Times-BoldItalic",
        "mono": "Courier",
    }


FONTS = _register_report_fonts()


def _make_styles():
    base = getSampleStyleSheet()
    styles = {}
    styles["Masthead"] = ParagraphStyle(
        "ReportMasthead", parent=base["Normal"], fontName=FONTS["regular"],
        fontSize=8, leading=10, alignment=TA_CENTER, textColor=MID_GREY,
        spaceAfter=8,
    )
    styles["Title"] = ParagraphStyle(
        "ReportTitle", parent=base["Title"], fontName=FONTS["bold"],
        fontSize=19, leading=24, alignment=TA_CENTER, textColor=INK,
        spaceAfter=5,
    )
    styles["Subtitle"] = ParagraphStyle(
        "ReportSubtitle", parent=base["Normal"], fontName=FONTS["bold"],
        fontSize=12, leading=16, alignment=TA_CENTER, textColor=INK,
        spaceAfter=12,
    )
    styles["Authors"] = ParagraphStyle(
        "ReportAuthors", parent=base["Normal"], fontName=FONTS["regular"],
        fontSize=10, leading=14, alignment=TA_CENTER, textColor=INK,
        spaceAfter=4,
    )
    styles["Meta"] = ParagraphStyle(
        "ReportMeta", parent=base["Normal"], fontName=FONTS["italic"],
        fontSize=8.3, leading=11, alignment=TA_CENTER, textColor=MID_GREY,
        spaceAfter=4,
    )
    styles["Abstract"] = ParagraphStyle(
        "ReportAbstract", parent=base["BodyText"], fontName=FONTS["regular"],
        fontSize=9, leading=12.2, alignment=TA_JUSTIFY, textColor=INK,
        spaceAfter=5,
    )
    styles["Body"] = ParagraphStyle(
        "ReportBody", parent=base["BodyText"], fontName=FONTS["regular"],
        fontSize=9.1, leading=13.2, alignment=TA_JUSTIFY, textColor=INK,
        firstLineIndent=10, spaceAfter=6,
        allowWidows=0, allowOrphans=0,
    )
    styles["BodyNoIndent"] = ParagraphStyle(
        "ReportBodyNoIndent", parent=styles["Body"], firstLineIndent=0,
    )
    styles["Section"] = ParagraphStyle(
        "ReportSection", parent=base["Heading1"], fontName=FONTS["bold"],
        fontSize=13, leading=16, textColor=INK, spaceBefore=5,
        spaceAfter=7, keepWithNext=True,
    )
    styles["Subsection"] = ParagraphStyle(
        "ReportSubsection", parent=base["Heading2"], fontName=FONTS["bold"],
        fontSize=10.3, leading=13, textColor=INK, spaceBefore=5,
        spaceAfter=4, keepWithNext=True,
    )
    styles["Caption"] = ParagraphStyle(
        "ReportCaption", parent=base["Normal"], fontName=FONTS["regular"],
        fontSize=7.8, leading=10, alignment=TA_JUSTIFY, textColor=MID_GREY,
        spaceBefore=3, spaceAfter=7,
    )
    styles["Small"] = ParagraphStyle(
        "ReportSmall", parent=base["Normal"], fontName=FONTS["regular"],
        fontSize=7.8, leading=10, alignment=TA_LEFT, textColor=MID_GREY,
        spaceAfter=4,
    )
    styles["TableCell"] = ParagraphStyle(
        "ReportTableCell", parent=base["Normal"], fontName=FONTS["regular"],
        fontSize=7.8, leading=9.6, alignment=TA_LEFT, textColor=INK,
    )
    styles["TableCellSmall"] = ParagraphStyle(
        "ReportTableCellSmall", parent=styles["TableCell"],
        fontSize=7.2, leading=8.7,
    )
    styles["TableHead"] = ParagraphStyle(
        "ReportTableHead", parent=styles["TableCell"],
        fontName=FONTS["bold"], fontSize=7.8, leading=9.4,
    )
    styles["Code"] = ParagraphStyle(
        "ReportCode", parent=base["Code"], fontName=FONTS["mono"],
        fontSize=7, leading=9.2, alignment=TA_LEFT, textColor=INK,
        leftIndent=4, rightIndent=4, spaceBefore=4, spaceAfter=7,
        backColor=PALE_GREY, borderColor=LIGHT_GREY, borderWidth=0.4,
        borderPadding=5,
    )
    styles["Callout"] = ParagraphStyle(
        "ReportCallout", parent=base["BodyText"],
        fontName=FONTS["regular"], fontSize=8.6, leading=12,
        alignment=TA_JUSTIFY, textColor=INK, backColor=PALE_GREY,
        borderColor=LIGHT_GREY, borderWidth=0.5, borderPadding=7,
        spaceBefore=4, spaceAfter=7,
    )
    return styles


def _paragraph(text: str, style, *, plain: bool = False) -> Paragraph:
    return Paragraph(escape(str(text)) if plain else text, style)


def _number(value, digits: int = 3) -> str:
    try:
        number = float(value)
        if not math.isfinite(number):
            return "—"
        formatted = f"{number:,.{digits}f}"
        return formatted.replace(",", "\u202f").replace(".", ",")
    except (TypeError, ValueError, OverflowError):
        return "—"


def _integer(value) -> str:
    try:
        return f"{int(value):,}".replace(",", "\u202f")
    except (TypeError, ValueError, OverflowError):
        return "—"


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        content = json.load(handle)
    return content if isinstance(content, dict) else None


def _table(rows, widths, styles, *, small=False, header=True, repeat_rows=None):
    """Build a restrained, print-friendly table with repeatable headings."""
    cell_style = styles["TableCellSmall" if small else "TableCell"]
    head_style = styles["TableHead"]
    cooked = []
    for row_index, row in enumerate(rows):
        cooked_row = []
        for value in row:
            if isinstance(value, (Paragraph, Drawing, Image)):
                cooked_row.append(value)
            else:
                style = head_style if header and row_index == 0 else cell_style
                cooked_row.append(_paragraph(str(value), style, plain=True))
        cooked.append(cooked_row)

    table = Table(
        cooked, colWidths=widths, hAlign="LEFT",
        repeatRows=(1 if header else 0) if repeat_rows is None else repeat_rows,
        splitByRow=1,
    )
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LINEABOVE", (0, 0), (-1, 0), 0.75, NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, NAVY),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, LIGHT_GREY),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, NAVY),
        ("BACKGROUND", (0, 0), (-1, 0), PALE_GREY),
    ]))
    return table


def _workflow_figure():
    """A code-derived workflow diagram, explicitly not an empirical result."""
    drawing = Drawing(500, 91)
    labels = [
        (5, "CSV UCI", "18 colonnes attendues"),
        (105, "Préparation", "validation + cible"),
        (205, "Analyse", "statistiques + figures"),
        (305, "Pipeline KNN", "échelle + voisins"),
        (405, "Évaluation / API", "métriques + Flask"),
    ]
    box_width, box_height, y = 88, 46, 25
    for index, (x, title, subtitle) in enumerate(labels):
        drawing.add(Rect(
            x, y, box_width, box_height, rx=2, ry=2,
            strokeColor=MID_GREY, strokeWidth=0.8,
            fillColor=colors.white,
        ))
        drawing.add(String(
            x + box_width / 2, y + 27, title,
            fontName=FONTS["bold"], fontSize=7.6,
            textAnchor="middle", fillColor=INK,
        ))
        drawing.add(String(
            x + box_width / 2, y + 13, subtitle,
            fontName=FONTS["regular"], fontSize=6.4,
            textAnchor="middle", fillColor=MID_GREY,
        ))
        if index < len(labels) - 1:
            x1 = x + box_width + 3
            x2 = x + box_width + 12
            cy = y + box_height / 2
            drawing.add(Line(x1, cy, x2 + 5, cy, strokeColor=MID_GREY, strokeWidth=0.8))
            drawing.add(Polygon(
                [x2 + 5, cy, x2, cy + 3, x2, cy - 3],
                strokeColor=MID_GREY, fillColor=MID_GREY,
            ))
    return drawing


def _image_flowable(path: Path, max_width=158 * mm, max_height=85 * mm):
    try:
        image_width, image_height = ImageReader(str(path)).getSize()
    except Exception:
        return None
    if not image_width or not image_height:
        return None
    scale = min(max_width / image_width, max_height / image_height)
    return Image(str(path), width=image_width * scale, height=image_height * scale)


def _best_params_text(metrics: dict | None) -> str:
    if not metrics:
        return "À calculer"
    params = metrics.get("best_params")
    if not isinstance(params, dict) or not params:
        return "Non consigné dans artifacts/metrics.json"
    neighbors = params.get("n_neighbors", params.get("knn__n_neighbors", "—"))
    weights = params.get("weights", params.get("knn__weights", "—"))
    p = params.get("p", params.get("knn__p"))
    distance = {1: "Manhattan (p = 1)", 2: "Euclidienne (p = 2)"}.get(p, f"p = {p}")
    return f"k = {neighbors} ; pondération = {weights} ; distance = {distance}"


def _source_provenance(summary: dict | None, metrics: dict | None) -> dict | None:
    """Return the recorded source fingerprint, flagging mixed-data artifacts."""
    summary_hash = summary.get("source_sha256") if summary else None
    metrics_hash = metrics.get("source_sha256") if metrics else None
    if summary is not None and metrics is not None and (not summary_hash or not metrics_hash):
        raise ValueError("EDA and training artifacts must both contain source_sha256; regenerate both files.")
    if summary_hash and metrics_hash and summary_hash != metrics_hash:
        raise ValueError(
            "EDA and training artifacts were generated from different CSV files "
            "(source_sha256 mismatch). Rerun analysis.py and train.py on the same dataset."
        )
    digest = metrics_hash or summary_hash
    if not digest:
        return None
    return {
        "file": (metrics or {}).get("source_file") or (summary or {}).get("source_file") or "CSV local",
        "sha256": digest,
    }


def _verified_plots(summary: dict | None, metrics: dict | None) -> tuple[set[str], list[str]]:
    """Only use plots matching the digest in their corresponding result file."""
    verified, rejected = set(), []
    for data, names in (
        (summary, ("runtime_distribution.png", "correlation_heatmap.png")),
        (metrics, ("actual_vs_predicted.png", "residuals.png")),
    ):
        manifest = (data or {}).get("plot_sha256", {})
        if not isinstance(manifest, dict):
            manifest = {}
        for name in names:
            path = ARTIFACTS / "plots" / name
            if path.is_file():
                if manifest.get(name) and sha256_file(path) == manifest[name]:
                    verified.add(name)
                else:
                    rejected.append(name)
    return verified, rejected


def _metric_status(metrics: dict | None, summary: dict | None) -> str:
    if metrics is not None and summary is not None:
        return (
            "Les résultats ci-dessous sont repris des fichiers générés par les scripts du projet. "
            "Ils décrivent le protocole de cette expérience; ils ne constituent pas une garantie "
            "de transfert vers un autre GPU ou environnement logiciel."
        )
    if metrics is not None:
        return (
            "Les scores ci-dessous proviennent de artifacts/metrics.json. Le résumé EDA "
            "artifacts/eda_summary.json est absent; les métriques de modèle restent donc lisibles, "
            "mais l'analyse descriptive est incomplète dans cet exemplaire."
        )
    if summary is not None:
        return (
            "Les statistiques descriptives sont disponibles, mais artifacts/metrics.json est absent. "
            "Aucun score de test n'est calculé ou estimé dans cet exemplaire; exécuter train.py pour "
            "produire le bilan du modèle."
        )
    return (
        "Version préparatoire : artifacts/eda_summary.json et artifacts/metrics.json sont absents. "
        "Les valeurs empiriques sont donc indiquées comme non calculées; aucun score n'est estimé, "
        "extrapolé ou remplacé par une valeur de démonstration. Exécuter analysis.py et train.py "
        "avec le CSV du projet pour produire les résultats."
    )


def _build_story(metrics: dict | None, summary: dict | None, source_info: dict | None, styles, verified_plots: set[str], rejected_plots: list[str]) -> list:
    story = []
    all_results_ready = metrics is not None and summary is not None
    body = styles["Body"]
    plain_body = styles["BodyNoIndent"]
    section = styles["Section"]
    subsection = styles["Subsection"]
    caption = styles["Caption"]
    small = styles["Small"]

    # Première page : titre, résumé et introduction, sur le modèle du mémoire joint.
    story.extend([
        Spacer(1, 2 * mm),
        _paragraph("MÉMOIRE DE PROJET · APPRENTISSAGE SUPERVISÉ", styles["Masthead"]),
        _paragraph(
            "Peut-on prédire le temps d'exécution<br/>d'un kernel SGEMM sur GPU ?",
            styles["Title"],
        ),
        _paragraph(
            "Régression K-Nearest Neighbors sur le benchmark UCI",
            styles["Subtitle"],
        ),
        _paragraph("Dhia Eddin Mouelhi · Youssef Karoud", styles["Authors"]),
        _paragraph("Projet de Machine Learning · " + REPORT_DATE, styles["Meta"]),
        _paragraph(
            "Corpus : SGEMM GPU kernel performance, UCI Machine Learning Repository, identifiant 440",
            styles["Meta"],
        ),
        Spacer(1, 4 * mm),
    ])

    if rejected_plots:
        story.append(_paragraph(
            "Figures exclues : empreinte absente ou incorrecte pour " + escape(", ".join(rejected_plots))
            + ". Régénérer les résultats et figures ensemble.", styles["Callout"],
        ))

    abstract = (
        "<b>Résumé.</b> Ce travail étudie la prédiction du temps d'exécution moyen d'une configuration "
        "de noyau SGEMM GPU à partir de quatorze paramètres de configuration. La cible est construite "
        "comme la moyenne arithmétique de quatre mesures répétées (Run1 à Run4), lesquelles sont exclues "
        "des variables d'entrée pour prévenir la fuite de cible. Le dépôt met en œuvre une chaîne "
        "reproductible : validation du schéma, analyse exploratoire, standardisation intégrée au pipeline, "
        "recherche de paramètres par validation croisée, évaluation sur une réserve et exposition du modèle "
        "par une API Flask. Le seul estimateur entraîné est KNeighborsRegressor. "
    )
    if metrics is not None:
        abstract += (
            f"Sur l'échantillon de test consigné, la MAE vaut {_number(metrics.get('mae_ms'))} ms, "
            f"la RMSE {_number(metrics.get('rmse_ms'))} ms et R² {_number(metrics.get('r2'))}. "
            "Ces valeurs sont propres au split et au protocole documentés."
        )
    else:
        abstract += (
            "Les artefacts d'entraînement ne sont pas présents dans le dépôt courant; le présent "
            "exemplaire décrit donc la méthode sans inventer de résultats numériques."
        )
    story.append(_paragraph(abstract, styles["Abstract"]))
    story.append(_paragraph(
        "<b>Mots-clés.</b> SGEMM ; GPU ; régression ; KNN ; validation croisée ; "
        "fuite de données ; temps d'exécution.",
        styles["Abstract"],
    ))
    story.extend([HRFlowable(width="100%", thickness=0.65, color=LIGHT_GREY), Spacer(1, 3 * mm)])
    story.append(_paragraph("1. Introduction", section))
    story.extend([
        _paragraph(
            "La multiplication générale de matrices en simple précision (SGEMM) constitue une "
            "opération centrale du calcul scientifique et de nombreux pipelines d'apprentissage. Sur "
            "GPU, son temps dépend non seulement de la taille de la tâche, mais aussi de paramètres "
            "d'ordonnancement, de tuilage, de vectorisation et d'accès à la mémoire. Évaluer une "
            "configuration suppose habituellement de compiler puis de mesurer le kernel; la recherche "
            "par essais exhaustifs peut ainsi devenir coûteuse.", body,
        ),
        _paragraph(
            "Le projet pose une question plus circonscrite que l'optimisation du kernel lui-même : "
            "dans quelle mesure les paramètres de configuration disponibles suffisent-ils à estimer "
            "le runtime moyen mesuré dans le benchmark UCI ? La sortie est une durée continue, en "
            "millisecondes; une valeur prédite plus faible correspond à une exécution estimée plus rapide. "
            "Le modèle n'exécute pas le kernel et ne garantit pas le temps observé sur une autre carte, "
            "un autre pilote ou une autre pile logicielle.", body,
        ),
        _paragraph(
            "L'étude suit trois objectifs. Premièrement, définir sans ambiguïté la cible et les quatorze "
            "entrées, en séparant les mesures de runtime des variables prédictives. Deuxièmement, rendre "
            "la sélection de KNN reproductible et limiter les fuites entre apprentissage, validation et "
            "test. Troisièmement, empaqueter le même pipeline de prétraitement et de prédiction dans un "
            "service Flask et une interface web. Le rapport décrit le protocole réellement codé; les "
            "résultats chiffrés ne sont présentés que si les scripts les ont produits.", body,
        ),
    ])

    # 2. Corpus, cible et contrôles de qualité.
    story.append(PageBreak())
    story.append(_paragraph("2. Corpus et préparation des données", section))
    story.append(_paragraph("2.1 Source et unité d'observation", subsection))
    story.extend([
        _paragraph(
            "La source déclarée est le jeu <i>SGEMM GPU kernel performance</i> du UCI Machine "
            "Learning Repository (identifiant 440) [1]. Une ligne représente une configuration de "
            "kernel et contient quatorze colonnes de paramètres ainsi que quatre mesures de runtime. "
            "Le code de chargement attend le format CSV officiel, vérifie la présence des dix-huit "
            "colonnes requises et préserve leurs noms; le fichier de données n'est pas distribué dans "
            "le dépôt Git.", body,
        ),
        _paragraph(
            "Le tableau 1 distingue les dimensions définies par le schéma de celles mesurées à "
            "l'exécution. Les effectifs sont renseignés à partir de l'analyse générée, et non déduits "
            "du nombre théorique de lignes annoncé par une source secondaire.", body,
        ),
    ])
    if source_info:
        story.append(_paragraph(
            "<b>Empreinte du CSV utilisé pour cette exécution.</b> "
            f"{escape(str(source_info['file']))}; SHA-256 : {escape(str(source_info['sha256']))}. "
            "Cette empreinte permet de vérifier l'identité du fichier local utilisé par l'analyse et l'entraînement.",
            styles["Small"],
        ))
    valid_rows = None if summary is None else summary.get("valid_rows")
    source_rows = None if summary is None else summary.get("source_rows")
    dropped_rows = None
    if summary is not None and source_rows is not None and valid_rows is not None:
        try:
            dropped_rows = int(source_rows) - int(valid_rows)
        except (TypeError, ValueError):
            dropped_rows = None
    story.append(_table([
        ["Élément", "Valeur / définition"],
        ["Lignes sources", _integer(source_rows) if source_rows is not None else "À mesurer dans le CSV"],
        ["Lignes valides", _integer(valid_rows) if valid_rows is not None else "À calculer par prepare_data()"],
        ["Lignes rejetées", _integer(dropped_rows) if dropped_rows is not None else "À calculer par prepare_data()"],
        ["Variables d'entrée", f"{len(FEATURES)} paramètres de configuration numérique"],
        ["Mesures répétées", f"{len(RUN_COLUMNS)} runtimes (Run1–Run4), en millisecondes"],
        ["Cible de régression", "Moyenne arithmétique des quatre mesures, en ms"],
    ], [48 * mm, 126 * mm], styles))
    story.append(_paragraph(
        "Tableau 1. Composition du tableau utilisé par le pipeline. « À mesurer » signale l'absence "
        "d'un artefact, non une valeur nulle.", caption,
    ))

    story.append(_paragraph("2.2 Construction de la cible et règles de validation", subsection))
    story.extend([
        _paragraph(
            "Pour une ligne i, la cible est la moyenne des quatre temps observés : "
            "runtime_ms(i) = [Run1(i) + Run2(i) + Run3(i) + Run4(i)] / 4. Les colonnes Run1 à "
            "Run4 sont ensuite absentes de la matrice X; seul runtime_ms est utilisé comme y. Cette "
            "séparation est essentielle : si les mesures qui composent y étaient aussi fournies comme "
            "entrées, l'évaluation mesurerait une fuite de la réponse plutôt que la capacité à prédire "
            "à partir de la configuration.", body,
        ),
        _paragraph(
            "La préparation convertit les dix-huit champs attendus en valeurs numériques. Toute ligne "
            "contenant une valeur non numérique, manquante après conversion ou non finie est rejetée; "
            "les quatre mesures de runtime doivent en outre être strictement positives, les dimensions "
            "positives et entières, et les indicateurs égaux à 0 ou 1. Le code ne "
            "remplace pas les valeurs manquantes, ne supprime pas les doublons et ne winsorise pas les "
            "valeurs extrêmes. Ces opérations ne sont donc pas revendiquées comme ayant été réalisées.", body,
        ),
        _paragraph(
            "Le flux de traitement résumé à la figure 1 est celui qui est implémenté par les scripts. "
            "Il ne représente pas une mesure de performance; les seules observations empiriques sont "
            "celles produites par l'analyse et l'entraînement sur le CSV.", body,
        ),
        _workflow_figure(),
        _paragraph(
            "Figure 1. Chaîne de calcul du dépôt, de la lecture du CSV au service de prédiction; "
            "schéma de processus, sans données ni scores simulés.", caption,
        ),
    ])

    # 3. Schéma des variables.
    story.append(PageBreak())
    story.append(_paragraph("3. Variables et exploration descriptive", section))
    story.append(_paragraph("3.1 Dictionnaire des entrées", subsection))
    story.append(_paragraph(
        "Les noms et l'ordre des variables sont définis une seule fois dans sgemm.py puis réutilisés "
        "par la préparation, l'entraînement et l'API. Le tableau 2 donne une lecture fonctionnelle "
        "des champs selon la documentation du projet; il ne constitue pas une interprétation matérielle "
        "plus détaillée que celle fournie par le schéma.", body,
    ))
    feature_rows = [["Champ", "Rôle documenté dans le projet"]]
    for feature in FEATURES:
        feature_rows.append([feature, FEATURE_INFO.get(feature, "Paramètre de configuration SGEMM." )])
    story.append(_table(feature_rows, [29 * mm, 145 * mm], styles, small=True))
    story.append(_paragraph(
        "Tableau 2. Dictionnaire des quatorze entrées, dans leur ordre d'apparition dans le contrat "
        "de données et dans l'API.", caption,
    ))
    story.append(_paragraph("3.2 Analyses implémentées", subsection))
    story.extend([
        _paragraph(
            "analysis.py calcule ses statistiques sur l'ensemble des lignes valides, sans le plafond "
            "d'échantillonnage réservé au développement du modèle. Il écrit les dimensions, les "
            "comptages de valeurs manquantes, le résumé descriptif de chaque variable et les "
            "corrélations de Pearson entre les entrées et runtime_ms. La distribution de la cible, la "
            "matrice de corrélation et des nuages de points de MWG, NWG et KWG sont exportés dans "
            "artifacts/plots/.", body,
        ),
        _paragraph(
            "Les corrélations servent à décrire une association linéaire, pas à établir une relation "
            "causale. La dispersion des runtimes peut être influencée par les interactions entre "
            "paramètres; une corrélation marginale faible n'exclut donc pas une structure locale que "
            "KNN pourrait exploiter. Les distributions et liens observés doivent être commentés à partir "
            "des figures calculées, jamais à partir du seul nom d'une variable.", body,
        ),
    ])

    if summary is not None:
        stats = summary.get("descriptive_statistics", {}).get(TARGET, {})
        statistic_rows = [["Statistique", "Runtime moyen (ms)"],
                          ["Moyenne", _number(stats.get("mean"))],
                          ["Écart-type", _number(stats.get("std"))],
                          ["Minimum", _number(stats.get("min"))],
                          ["Médiane", _number(stats.get("50%"))],
                          ["Maximum", _number(stats.get("max"))]]
        story.append(_table(statistic_rows, [58 * mm, 58 * mm], styles))
        story.append(_paragraph("Tableau 3. Statistiques descriptives de la cible, issues d'eda_summary.json.", caption))

        mean_value = stats.get("mean")
        median_value = stats.get("50%")
        maximum_value = stats.get("max")
        try:
            mean_number = float(mean_value)
            median_number = float(median_value)
            maximum_number = float(maximum_value)
        except (TypeError, ValueError, OverflowError):
            mean_number = median_number = maximum_number = math.nan
        if all(math.isfinite(value) for value in (mean_number, median_number, maximum_number)) and median_number > 0 and mean_number > median_number:
            story.append(_paragraph(
                f"Dans ce corpus, la moyenne ({_number(mean_number)} ms) représente "
                f"{_number(mean_number / median_number, 2)} fois la médiane ({_number(median_number)} ms), "
                f"et le maximum atteint {_number(maximum_number)} ms. L'histogramme indique une queue "
                "vers les runtimes élevés; il est donc utile de lire conjointement MAE et RMSE, cette "
                "dernière étant plus sensible aux grandes erreurs.", plain_body,
            ))

        missingness = summary.get("missing_values_by_source_column", {})
        if isinstance(missingness, dict) and missingness:
            positive_missing = []
            for name, count in missingness.items():
                try:
                    count_value = int(count)
                except (TypeError, ValueError, OverflowError):
                    continue
                if count_value > 0:
                    positive_missing.append((str(name), count_value))
            if positive_missing:
                positive_missing.sort(key=lambda pair: (-pair[1], pair[0]))
                detail = "; ".join(
                    f"{escape(name)} : {_integer(count)}"
                    for name, count in positive_missing[:8]
                )
                story.append(_paragraph(
                    f"<b>Audit des valeurs absentes.</b> Comptages NaN les plus élevés : {detail}.",
                    styles["Callout"],
                ))
            else:
                story.append(_paragraph(
                    "<b>Audit des valeurs absentes.</b> Aucun NaN n'est recensé dans les "
                    "quatorze variables d'entrée et les quatre mesures de runtime.",
                    styles["Callout"],
                ))

        correlations = summary.get("feature_target_pearson_correlation", {})
        correlation_rows = [["Variable", "Corrélation de Pearson avec runtime_ms"]]
        ranked_correlations = []
        if isinstance(correlations, dict):
            for name, value in correlations.items():
                if name == TARGET:
                    continue
                try:
                    value_number = float(value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(value_number):
                    ranked_correlations.append((str(name), value_number))
        ranked_correlations.sort(key=lambda pair: abs(pair[1]), reverse=True)
        if ranked_correlations:
            correlation_rows.extend([
                [name, _number(value, 3)] for name, value in ranked_correlations[:5]
            ])
            correlation_caption = (
                "Tableau 4. Cinq associations linéaires les plus fortes en valeur absolue; "
                "le signe indique le sens de l'association, sans établir de causalité."
            )
        else:
            correlation_rows.extend([
                ["À calculer", "Corrélations de Pearson sur toutes les lignes valides"],
                ["À calculer", "Valeurs non disponibles dans eda_summary.json"],
            ])
            correlation_caption = "Tableau 4. Résumé des corrélations à produire par analysis.py."
        story.append(KeepTogether([
            _table(correlation_rows, [56 * mm, 118 * mm], styles, small=True),
            _paragraph(correlation_caption, caption),
        ]))
    else:
        story.append(_paragraph(
            "Aucun fichier artifacts/eda_summary.json n'est présent. Les effectifs, statistiques et "
            "corrélations restent non renseignés dans cette version; ils seront insérés automatiquement "
            "lors de la prochaine génération après python analysis.py.", styles["Callout"],
        ))
        story.append(_table([
            ["Sortie EDA", "Contenu calculé par analysis.py"],
            ["runtime_distribution.png", "Histogramme de la cible sur toutes les lignes valides."],
            ["correlation_heatmap.png", "Corrélations des entrées et de runtime_ms."],
            ["MWG/NWG/KWG vs runtime", "Nuages de points sur un échantillon graphique déterministe."],
        ], [55 * mm, 119 * mm], styles, small=True))
        story.append(_paragraph("Tableau 4. Sorties descriptives attendues; aucune valeur n'est simulée.", caption))

    for filename, caption_text, max_width, max_height in [
        ("runtime_distribution.png",
         "Figure 2. Distribution observée de la cible, calculée sur toutes les lignes valides.",
         142 * mm, 67 * mm),
        ("correlation_heatmap.png",
         "Figure 3. Matrice de corrélation de Pearson entre les variables et runtime_ms.",
         142 * mm, 94 * mm),
    ]:
        image_path = ARTIFACTS / "plots" / filename
        if filename in verified_plots:
            image = _image_flowable(image_path, max_width=max_width, max_height=max_height)
            if image is not None:
                story.extend([image, _paragraph(caption_text, caption)])
    if "runtime_distribution.png" not in verified_plots:
        story.append(_paragraph(
            "Les figures 2 et 3 apparaîtront ici quand analysis.py aura produit les artefacts graphiques. "
            "Le présent exemplaire ne remplace pas des distributions mesurées par une illustration "
            "générique.", small,
        ))

    # 4. Protocole expérimental.
    story.append(PageBreak())
    story.append(_paragraph("4. Protocole expérimental", section))
    story.append(_paragraph("4.1 Échantillonnage, partition et sélection", subsection))
    story.extend([
        _paragraph(
            "L'exploration descriptive conserve toutes les lignes valides. Pour limiter le coût de la "
            "recherche de voisins, train.py tire au plus 50 000 lignes valides avec random_state=42. "
            "Cet échantillon est ensuite séparé une seule fois en 80 % pour l'entraînement et 20 % pour "
            "le test, avec la même graine. Il n'y a ni stratification ni validation répétée : la cible "
            "est continue et le protocole de référence est une partition déterministe unique.", body,
        ),
        _paragraph(
            "Une recherche GridSearchCV est conduite sur un sous-échantillon d'entraînement de 10 000 "
            "lignes au maximum, puis validée en trois plis. Le test n'intervient pas dans le choix des "
            "hyperparamètres. Après sélection, le meilleur pipeline est réajusté sur l'ensemble complet "
            "du split d'entraînement; les prédictions et métriques finales sont calculées sur au plus "
            "5 000 lignes du split de test, sélectionnées de manière déterministe.", body,
        ),
    ])
    split_rows = [["Étape", "Paramètre / plafond", "Valeur constatée"]]
    split_rows.extend([
        ["Développement du modèle", "Au plus 50 000 lignes", _integer(metrics.get("model_development_rows")) if metrics else "À calculer"],
        ["Apprentissage", "80 % du développement", _integer(metrics.get("train_rows")) if metrics else "À calculer"],
        ["Test", "20 % du développement", _integer(metrics.get("test_split_rows")) if metrics else "À calculer"],
        ["Recherche", "Au plus 10 000 lignes d'entraînement", _integer(metrics.get("tuning_sample_rows")) if metrics and metrics.get("tuning_sample_rows") is not None else "Plafond codé : 10 000"],
        ["Évaluation finale", "Au plus 5 000 lignes de test", _integer(metrics.get("evaluated_test_rows")) if metrics else "À calculer"],
    ])
    story.append(_table(split_rows, [44 * mm, 66 * mm, 64 * mm], styles, small=True))
    story.append(_paragraph("Tableau 5. Partition et limites d'échantillonnage inscrites dans train.py.", caption))
    story.append(_paragraph("4.2 Prévention des fuites", subsection))
    story.append(_table([
        ["Risque", "Mesure mise en œuvre"],
        ["La cible réapparaît dans X", "Run1–Run4 sont retirées; X contient les seules colonnes FEATURES."],
        ["Standardisation ajustée avant la séparation", "StandardScaler est un maillon du Pipeline scikit-learn."],
        ["Choix de paramètres sur le test", "GridSearchCV ne voit que le sous-échantillon du train; le test est réservé au bilan final."],
        ["Évaluation trop étendue", "Le rapport consigne le nombre réellement évalué, plafonné à 5 000."],
    ], [54 * mm, 120 * mm], styles, small=True))
    story.append(_paragraph(
        "Tableau 6. Garde-fous de séparation observables dans le code. Le protocole réduit les fuites "
        "directes; il ne remplace pas une étude de sensibilité à plusieurs partitions.", caption,
    ))

    # 5. Estimator and grid.
    story.append(PageBreak())
    story.append(_paragraph("5. Modèle et réglage des hyperparamètres", section))
    story.extend([
        _paragraph(
            "Le modèle retenu est un KNeighborsRegressor précédé d'un StandardScaler. KNN est une "
            "méthode locale : pour une configuration à prédire, elle recherche des configurations "
            "proches dans l'espace standardisé, puis combine leurs runtimes. La standardisation est "
            "nécessaire parce que les entrées n'ont pas toutes la même échelle; elle est apprise au sein "
            "du pipeline afin que, dans chaque pli de validation croisée, les paramètres de mise à "
            "l'échelle proviennent uniquement des observations d'entraînement de ce pli.", body,
        ),
        _paragraph(
            "La grille explore les nombres de voisins k = 3, 5, 9 ou 15, deux pondérations (uniforme "
            "et par distance) et deux distances de Minkowski : p = 1 correspond à la distance de "
            "Manhattan, p = 2 à la distance euclidienne. Le critère de sélection est la MAE moyenne "
            "minimisée sur trois plis. La grille ne compare pas KNN à d'autres familles de modèles : "
            "le projet n'entraîne qu'un seul type d'estimateur.", body,
        ),
    ])
    story.append(_table([
        ["Composant", "Choix codé", "Rôle"],
        ["Prétraitement", "StandardScaler", "Ramener les échelles numériques à une base comparable."],
        ["Estimateur", "KNeighborsRegressor", "Régression non paramétrique fondée sur les observations proches."],
        ["Nombre de voisins", "3, 5, 9, 15", "Contrôler la taille du voisinage local."],
        ["Pondération", "uniform / distance", "Donner un poids identique ou plus fort aux voisins proches."],
        ["Métrique", "Minkowski p = 1 ou 2", "Comparer les distances Manhattan et euclidienne."],
        ["Sélection", "MAE négative, CV à 3 plis", "Choisir la configuration dont l'erreur absolue moyenne est la plus faible."],
    ], [34 * mm, 54 * mm, 86 * mm], styles, small=True))
    story.append(_paragraph("Tableau 7. Pipeline et espace de recherche de GridSearchCV.", caption))
    story.extend([
        _paragraph(
            "Le nombre de voisins est un compromis entre une prédiction très locale, sensible au bruit, "
            "et une moyenne sur un voisinage plus large, qui peut lisser des particularités de configuration. "
            "La pondération par distance ne rend pas le modèle interprétable au sens de coefficients "
            "linéaires : la prédiction dépend des lignes d'entraînement stockées, de leur distance et de "
            "la configuration retenue. Le coût mémoire et le temps de recherche augmentent avec la taille "
            "de cet ensemble de référence.", body,
        ),
        _paragraph(
            "Le modèle sérialisé est le pipeline complet, et non l'estimateur isolé. Cette décision "
            "garantit que la même standardisation est appliquée lors de l'entraînement et du service "
            "des prédictions par Joblib.", body,
        ),
    ])

    # 6. Résultats réellement présents dans les artefacts.
    story.append(PageBreak())
    story.append(_paragraph("6. Évaluation et résultats", section))
    story.append(_paragraph(_metric_status(metrics, summary), styles["Callout"]))
    story.extend([
        _paragraph(
            "La MAE et la RMSE sont exprimées en millisecondes et se lisent comme des amplitudes "
            "d'erreur sur la durée; la MSE est en ms² et pénalise davantage les grandes erreurs. R² "
            "compare l'erreur du modèle à la variance de la cible sur le seul échantillon évalué. Ces "
            "indicateurs ne se substituent pas à un examen des résidus ni à une validation externe sur "
            "un autre environnement matériel.", body,
        ),
    ])
    result_rows = [["Indicateur", "Valeur", "Unité / lecture"]]
    if metrics is None:
        result_rows.extend([
            ["MAE", "Non calculée", "ms; à produire par train.py"],
            ["MSE", "Non calculée", "ms²; à produire par train.py"],
            ["RMSE", "Non calculée", "ms; à produire par train.py"],
            ["R²", "Non calculé", "Sans unité; interprétation sur le split de test"],
            ["MAE de validation croisée", "Non calculée", "ms; meilleure moyenne des trois plis"],
            ["Meilleurs paramètres", "Non disponibles", "GridSearchCV"],
        ])
    else:
        result_rows.extend([
            ["MAE", _number(metrics.get("mae_ms")), "ms"],
            ["MSE", _number(metrics.get("mse_ms2"), 4), "ms²"],
            ["RMSE", _number(metrics.get("rmse_ms")), "ms"],
            ["R²", _number(metrics.get("r2"), 4), "variance expliquée sur le test"],
            ["MAE de validation croisée", _number(metrics.get("cv_best_mae_ms")), "ms; score de sélection"],
            ["Meilleurs paramètres", _best_params_text(metrics), "configuration issue de la recherche"],
        ])
    story.append(_table(result_rows, [48 * mm, 43 * mm, 83 * mm], styles))
    story.append(_paragraph(
        "Tableau 8. Résultats enregistrés dans artifacts/metrics.json. Un résultat non disponible "
        "est explicitement distingué d'un score nul.", caption,
    ))
    count_rows = [["Effectif", "Valeur"]]
    if metrics is None:
        count_rows.extend([
            ["Lignes valides", _integer(valid_rows) if valid_rows is not None else "À calculer"],
            ["Entraînement", "À calculer"],
            ["Test évalué", "À calculer; plafond de 5 000"],
        ])
    else:
        count_rows.extend([
            ["Lignes valides", _integer(metrics.get("valid_dataset_rows", valid_rows))],
            ["Développement", _integer(metrics.get("model_development_rows"))],
            ["Entraînement", _integer(metrics.get("train_rows"))],
            ["Test évalué", _integer(metrics.get("evaluated_test_rows"))],
        ])
    story.append(_table(count_rows, [87 * mm, 50 * mm], styles))
    story.append(_paragraph("Tableau 9. Effectifs nécessaires à l'interprétation des scores.", caption))

    story.append(PageBreak())
    story.append(_paragraph("6.1 Diagnostics des erreurs", subsection))
    story.extend([
        _paragraph(
            "Le nuage réel-prédit permet d'examiner l'écart à la diagonale d'identité : une dispersion "
            "croissante signale une précision qui varie selon l'échelle du runtime, tandis qu'un décalage "
            "systématique indique une tendance à surestimer ou sous-estimer. Le graphique des résidus "
            "(valeur réelle moins valeur prédite) devrait être lu avec la ligne de référence zéro. Une "
            "structure courbe ou une dispersion dépendant du niveau prédit révèle une limite que les "
            "seules valeurs moyennes de MAE/RMSE masquent.", body,
        ),
    ])
    plot_paths = [
        (ARTIFACTS / "plots" / "actual_vs_predicted.png",
         "Figure 4. Temps réel et temps prédit sur l'échantillon d'évaluation; la diagonale représente une prédiction parfaite."),
        (ARTIFACTS / "plots" / "residuals.png",
         "Figure 5. Résidus en fonction du runtime prédit; l'axe horizontal de référence correspond à zéro."),
    ]
    found_plot = False
    for path, caption_text in plot_paths:
        if path.name in verified_plots:
            image = _image_flowable(path, max_width=150 * mm, max_height=77 * mm)
            if image is not None:
                story.extend([image, _paragraph(caption_text, caption)])
                found_plot = True
    if not found_plot:
        story.append(_paragraph(
            "Les figures 4 et 5 seront incluses après python train.py. Elles ne sont pas dessinées à "
            "partir de valeurs fictives; les versions produites par le script utilisent les prédictions "
            "de l'échantillon de test effectivement évalué.", styles["Callout"],
        ))
    story.append(_paragraph("6.2 Lecture des résultats", subsection))
    if metrics is not None:
        mae_value = metrics.get("mae_ms")
        rmse_value = metrics.get("rmse_ms")
        r2_value = metrics.get("r2")
        cv_value = metrics.get("cv_best_mae_ms")
        try:
            mae_number = float(mae_value)
            rmse_number = float(rmse_value)
            rmse_mae_ratio = rmse_number / mae_number if mae_number > 0 else math.nan
        except (TypeError, ValueError, OverflowError, ZeroDivisionError):
            rmse_mae_ratio = math.nan
        interpretation = (
            f"Sur les {_integer(metrics.get('evaluated_test_rows'))} observations évaluées, "
            f"R² = {_number(r2_value, 4)} est un coefficient de détermination, non un taux "
            "d'exactitude. "
        )
        if math.isfinite(rmse_mae_ratio):
            interpretation += (
                f"La RMSE ({_number(rmse_value)} ms) vaut {_number(rmse_mae_ratio, 2)} fois "
                f"la MAE ({_number(mae_value)} ms), ce qui rend utile l'inspection des résidus "
                "pour repérer les erreurs de grande amplitude. "
            )
        if cv_value is not None:
            interpretation += (
                f"La MAE moyenne de validation croisée ({_number(cv_value)} ms) et la MAE de test "
                "sont calculées sur des observations et des rôles distincts; leur écart n'est pas, "
                "à lui seul, une estimation d'incertitude."
            )
        story.append(_paragraph(interpretation, body))
    story.append(_paragraph(
        "Les erreurs rapportées décrivent un split déterministe et, lorsque le test est plus grand "
        "que le plafond d'évaluation, un sous-échantillon de ce split. Il convient donc d'indiquer "
        "les effectifs avec les scores, de ne pas présenter la MAE comme une précision garantie, et "
        "de ne pas inférer une supériorité sur d'autres algorithmes qui ne sont pas entraînés dans "
        "ce dépôt. Les scripts enregistrent ces effectifs, les paramètres retenus, le score de "
        "validation croisée, les métriques finales et les figures de diagnostic.", body,
    ))

    # 7. API.
    story.append(PageBreak())
    story.append(_paragraph("7. Mise à disposition : API et interface", section))
    story.extend([
        _paragraph(
            "Le modèle persisté est chargé par Flask au démarrage. Le même objet Pipeline sert les "
            "requêtes de l'API et le formulaire web : aucune transformation séparée n'est réimplémentée "
            "dans l'interface. Le point de contrôle de santé indique si l'artefact est présent; l'endpoint "
            "de prédiction refuse de répondre tant qu'aucun modèle entraîné n'est disponible.", body,
        ),
    ])
    story.append(_table([
        ["Route", "Entrée", "Réponse"],
        ["GET /api/health", "Aucun corps", "status et model_ready; HTTP 503 si le modèle manque."],
        ["POST /api/predict", "Objet JSON avec exactement les 14 champs FEATURES", "prediction_ms et interprétation; HTTP 400 si l'entrée est invalide."],
    ], [39 * mm, 61 * mm, 80 * mm], styles, small=True))
    story.append(_paragraph("Tableau 10. Contrat des deux routes exposées par app.py.", caption))
    story.append(_paragraph("Exemple d'entrée JSON :", plain_body))
    example_json = (
        '{<br/>&nbsp;&nbsp;"MWG": 64, "NWG": 64, "KWG": 16,<br/>'
        '&nbsp;&nbsp;"MDIMC": 8, "NDIMC": 8, "MDIMA": 8, "NDIMB": 8,<br/>'
        '&nbsp;&nbsp;"KWI": 2, "VWM": 1, "VWN": 1,<br/>'
        '&nbsp;&nbsp;"STRM": 0, "STRN": 0, "SA": 1, "SB": 1<br/>'
        "}"
    )
    story.append(_paragraph(example_json, styles["Code"]))
    story.extend([
        _paragraph(
            "La validation de l'API rejette les champs manquants ou supplémentaires, les booléens, "
            "les valeurs non convertibles en nombres, les valeurs non finies, les dimensions non entières ou non positives et les indicateurs autres que 0 ou 1. "
            "Le schéma ne valide pas une appartenance à une liste fermée de configurations matérielles; "
            "une requête syntaxiquement recevable peut donc rester éloignée du domaine observé.", body,
        ),
        _paragraph(
            "La configuration de déploiement Render lance l'application avec Gunicorn et permet de "
            "définir les origines CORS autorisées. Le projet est une démonstration académique : "
            "l'authentification, la limitation de débit, la surveillance et une revue de sécurité sont "
            "à ajouter avant tout usage public sans restriction.", body,
        ),
    ])

    # 8. Discussion et menaces sur la validité.
    story.append(PageBreak())
    story.append(_paragraph("8. Discussion et limites", section))
    story.append(_paragraph("8.1 Ce que le modèle permet de conclure", subsection))
    story.extend([
        _paragraph(
            "Le pipeline établit une estimation reproductible du runtime moyen à partir des champs "
            "disponibles dans le benchmark. Sa portée dépend de la représentation des configurations "
            "dans le jeu d'entraînement : KNN interpole au voisinage des exemples stockés et n'offre "
            "aucune garantie d'extrapolation pour des paramètres inédits. Les distances calculées après "
            "standardisation traitent les entrées comme des variables numériques; elles ne démontrent "
            "pas que deux configurations proches dans cet espace sont également proches du point de "
            "vue de l'architecture matérielle.", body,
        ),
        _paragraph(
            "La cible moyenne atténue une partie de la variabilité entre les quatre mesures, mais ne "
            "modélise pas cette variabilité comme une sortie distincte. Le projet n'estime ni intervalle "
            "de prédiction ni incertitude épistémique. En l'absence d'un identifiant de GPU, d'un pilote "
            "ou d'un environnement d'exécution dans les quatorze entrées, les métriques ne doivent pas "
            "être interprétées comme une validation inter-appareils.", body,
        ),
    ])
    story.append(_paragraph("8.2 Menaces à la validité", subsection))
    story.append(_table([
        ["Menace", "Conséquence pour l'interprétation", "Prolongement raisonnable"],
        ["Partition unique", "Les scores peuvent dépendre du tirage random_state=42.", "Répéter les splits et résumer dispersion / intervalles."],
        ["Test plafonné à 5 000", "Les métriques portent sur un sous-échantillon si le test est plus grand.", "Rapporter systématiquement l'effectif évalué."],
        ["Une seule famille de modèles", "Aucune comparaison avec une baseline ou un autre estimateur.", "Comparer des baselines sous le même protocole, si le cahier des charges l'autorise."],
        ["Données de benchmark", "Le runtime dépend des conditions de mesure d'origine.", "Valider séparément sur la cible matérielle visée."],
        ["KNN à grande échelle", "Mémoire et latence de prédiction croissent avec le référentiel.", "Mesurer temps / mémoire avant toute mise en service étendue."],
    ], [39 * mm, 67 * mm, 74 * mm], styles, small=True))
    story.append(_paragraph(
        "Tableau 11. Menaces identifiées à partir du protocole et de l'implémentation. Les prolongements "
        "sont des propositions de travail futur, non des fonctionnalités déjà réalisées.", caption,
    ))
    story.append(_paragraph("8.3 Reproductibilité et traçabilité", subsection))
    story.append(_paragraph(
        "Les graines sont fixées à 42 pour l'échantillonnage, le split et les sous-échantillons. Les "
        "résultats sont écrits dans des fichiers JSON plutôt que recopiés manuellement dans le rapport. "
        "Le jeu source et les artefacts entraînés sont ignorés par Git; il faut donc conserver le CSV "
        "utilisé et les JSON/figures de l'expérience pour pouvoir auditer une version donnée du PDF. "
        "Les commandes et chemins sont détaillés dans l'annexe A.", body,
    ))

    # 9. Conclusion and references.
    story.append(PageBreak())
    story.append(_paragraph("9. Conclusion", section))
    story.extend([
        _paragraph(
            "Le projet réalise une chaîne cohérente de régression pour le benchmark SGEMM : le runtime "
            "moyen des quatre essais est construit comme cible, les quatorze paramètres de configuration "
            "restent les seules entrées, et le prétraitement est encapsulé avec KNN dans un pipeline "
            "réutilisable. La recherche d'hyperparamètres est séparée du test, les métriques et diagnostics "
            "sont exportés, puis le pipeline est exposé via Flask.", body,
        ),
        _paragraph(
            "La conclusion scientifique dépend toutefois des mesures effectivement obtenues. Lorsque "
            "les artefacts sont absents, il serait trompeur d'affirmer que le modèle prédit bien ou mal; "
            "l'exemplaire courant le signale explicitement. Après exécution sur le CSV du projet, le même "
            "générateur insère les statistiques, les scores, les paramètres retenus et les graphiques, "
            "sans modification manuelle des chiffres.", body,
        ),
        _paragraph(
            "La suite la plus utile est de compléter l'évaluation par plusieurs partitions ou par une "
            "validation sur un environnement matériel documenté, de mesurer le coût de prédiction et "
            "d'étudier l'incertitude. Ces expériences doivent rester séparées des résultats déjà produits "
            "et être décrites avec leur protocole propre.", body,
        ),
        _paragraph("Références", subsection),
        _paragraph(
            "[1] UCI Machine Learning Repository. <i>SGEMM GPU kernel performance</i>, jeu de données "
            "440. https://archive.ics.uci.edu/dataset/440/sgemm+gpu+kernel+performance.", small,
        ),
        _paragraph(
            "[2] Cover, T. M. et Hart, P. E. (1967). Nearest neighbor pattern classification. "
            "<i>IEEE Transactions on Information Theory</i>, 13(1), 21–27.", small,
        ),
        _paragraph(
            "[3] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. "
            "<i>Journal of Machine Learning Research</i>, 12, 2825–2830.", small,
        ),
    ])

    # Annexes de conformité au projet et de reproductibilité.
    story.append(PageBreak())
    story.append(_paragraph("Annexe A — Reconstitution de l'expérience", section))
    story.append(_paragraph(
        "Le CSV n'est pas versionné avec le dépôt. Lorsqu'il n'est pas déjà disponible, sgemm.py tente "
        "de télécharger l'archive UCI configurée dans le code. En environnement hors ligne, placer le "
        "fichier attendu dans data/sgemm_product.csv ou définir SGEMM_DATA_PATH vers un CSV au même "
        "schéma. Les répertoires data/ et artifacts/ restent exclus du contrôle de version.", body,
    ))
    story.append(_paragraph("Séquence de reproduction :", plain_body))
    commands = (
        "python -m venv .venv<br/>"
        "source .venv/bin/activate  # Windows : .venv\\Scripts\\Activate.ps1<br/>"
        "pip install -r requirements.txt<br/>"
        "python analysis.py<br/>"
        "python train.py<br/>"
        "python report.py --require-results"
    )
    story.append(_paragraph(commands, styles["Code"]))
    story.append(_table([
        ["Artefact", "Producteur", "Contenu"],
        ["artifacts/eda_summary.json", "analysis.py", "Effectifs, validation, statistiques descriptives, corrélations."],
        ["artifacts/plots/*.png", "analysis.py / train.py", "Distribution, corrélations, nuages de points et diagnostics."],
        ["artifacts/metrics.json", "train.py", "Split, effectifs, paramètres retenus, MAE, MSE, RMSE, R²."],
        ["artifacts/knn_pipeline.joblib", "train.py", "Pipeline entraîné complet : mise à l'échelle + KNN."],
        ["rapport_final.pdf", "report.py", "Rapport; scores empiriques intégrés si les JSON sont présents."],
    ], [51 * mm, 33 * mm, 96 * mm], styles, small=True))
    story.append(_paragraph("Tableau A1. Correspondance entre scripts, résultats et document généré.", caption))
    story.append(_paragraph(
        "Variables d'environnement prises en charge : SGEMM_DATA_PATH sélectionne le CSV; "
        "ARTIFACTS_DIR déplace les JSON, graphiques et modèle; MODEL_PATH déplace le pipeline chargé "
        "par l'API. Le rapport accepte également --output pour choisir son fichier PDF. Sans les deux "
        "JSON d'analyse et d'entraînement, il produit un document préparatoire clairement signalé; "
        "l'option --require-results impose leur présence.", body,
    ))

    story.append(PageBreak())
    story.append(_paragraph("Annexe B — Vérification de conformité au dépôt", section))
    story.append(_paragraph(
        "Le tableau B1 fait correspondre les étapes du travail aux fichiers qui les attestent. Il "
        "décrit les fonctionnalités effectivement présentes dans ce dépôt, et non une conformité à un "
        "cahier des charges externe qui n'aurait pas été fourni.", body,
    ))
    story.append(_table([
        ["Étape", "Implémentation", "Trace attendue"],
        ["Chargement et schéma", "sgemm.py", "CSV UCI ou SGEMM_DATA_PATH; 14 entrées + 4 mesures."],
        ["Cible et contrôles", "prepare_data()", "Moyenne des runtimes; rejet des lignes invalides."],
        ["Exploration", "analysis.py", "eda_summary.json et graphiques EDA."],
        ["Modélisation", "train.py", "Pipeline StandardScaler + KNeighborsRegressor."],
        ["Réglage", "GridSearchCV dans train.py", "CV à 3 plis; k, poids et métrique consignés."],
        ["Évaluation", "train.py", "MAE, MSE, RMSE, R² et graphiques de résidus."],
        ["Service", "app.py", "GET /api/health et POST /api/predict."],
        ["Interface", "templates/ et static/", "Formulaire web connecté au modèle servi."],
        ["Documentation", "README.md / report.py", "Procédure, limites et rapport généré."],
    ], [39 * mm, 52 * mm, 89 * mm], styles, small=True))
    story.append(_paragraph("Tableau B1. Matrice de traçabilité fonctionnelle.", caption))
    story.append(_paragraph("Notations", subsection))
    story.append(_table([
        ["Notation", "Définition"],
        ["X", "Matrice des quatorze paramètres de configuration."],
        ["y = runtime_ms", "Moyenne des quatre mesures de runtime, en millisecondes."],
        ["k", "Nombre de voisins retenus par le KNeighborsRegressor."],
        ["MAE", "Moyenne des valeurs absolues des erreurs, en ms."],
        ["MSE / RMSE", "Moyenne des erreurs au carré en ms² / racine carrée en ms."],
        ["R²", "Coefficient de détermination calculé sur les observations évaluées."],
        ["p", "Paramètre de Minkowski : 1 Manhattan, 2 euclidienne."],
    ], [42 * mm, 138 * mm], styles, small=True))
    story.append(_paragraph("Tableau B2. Notations utilisées dans le rapport.", caption))

    if not all_results_ready:
        story.append(_paragraph(
            "État de cet exemplaire : rapport préparatoire sans résultats empiriques complets. "
            "Pour obtenir la version chiffrée, exécuter analysis.py puis train.py sur le CSV du projet, "
            "et régénérer ce PDF. Les lignes de résultats actuellement non calculées ne doivent pas "
            "être interprétées comme des valeurs nulles.", styles["Callout"],
        ))
    return story


def generate_report(output_path: str | Path | None = None, *, require_results: bool = False) -> Path:
    """Build the project report and return the path to the generated PDF.

    ``require_results=True`` refuses to create a report unless both the EDA
    summary and model metrics exist. The default permits a clearly labelled
    methodology draft, useful before the dataset has been run locally.
    """
    summary_path = ARTIFACTS / "eda_summary.json"
    metrics_path = ARTIFACTS / "metrics.json"
    summary = _read_json(summary_path)
    metrics = _read_json(metrics_path)
    source_info = _source_provenance(summary, metrics)
    verified_plots, rejected_plots = _verified_plots(summary, metrics)
    if require_results and (summary is None or metrics is None):
        missing = [str(path) for path, data in
                   ((summary_path, summary), (metrics_path, metrics)) if data is None]
        raise FileNotFoundError(
            "Empirical report requires both generated files: " + ", ".join(missing)
            + ". Run `python analysis.py` and `python train.py` first."
        )

    output = Path(output_path).expanduser() if output_path else DEFAULT_OUTPUT
    if not output.is_absolute():
        output = (Path.cwd() / output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    styles = _make_styles()

    def footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(LIGHT_GREY)
        canvas.setLineWidth(0.55)
        canvas.line(18 * mm, 15 * mm, PAGE_WIDTH - 18 * mm, 15 * mm)
        canvas.setFont(FONTS["regular"], 8)
        canvas.setFillColor(MID_GREY)
        canvas.drawCentredString(PAGE_WIDTH / 2, 9.8 * mm, str(document.page))
        canvas.restoreState()

    document = SimpleDocTemplate(
        str(output), pagesize=A4,
        rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=17 * mm, bottomMargin=22 * mm,
        title="Prédire le temps d'exécution d'un kernel SGEMM sur GPU",
        author="Dhia Eddin Mouelhi; Youssef Karoud",
        subject="Rapport de projet — régression KNN sur le jeu UCI SGEMM",
    )
    document.build(_build_story(metrics, summary, source_info, styles, verified_plots, rejected_plots), onFirstPage=footer, onLaterPages=footer)
    state = "avec les résultats expérimentaux" if summary is not None and metrics is not None else "en version préparatoire"
    print(f"Rapport PDF généré {state} : {output}")
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Générer le rapport français du projet SGEMM KNN.")
    parser.add_argument("--output", type=Path, default=None, help="Chemin du PDF à produire (défaut : artifacts/rapport_final.pdf).")
    parser.add_argument(
        "--require-results", action="store_true",
        help="Refuser la génération si artifacts/eda_summary.json ou artifacts/metrics.json manque.",
    )
    args = parser.parse_args(argv)
    generate_report(args.output, require_results=args.require_results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
