# app.py
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
from shiny import App, reactive, render, ui
from pathlib import Path

# ---------- Chargement des données ----------
DATA_PATH = Path(__file__).parent / ".csv" / "samu_shiny.csv"
df = pd.read_csv(DATA_PATH)
BASE_DIR = Path(__file__).resolve().parent

# S'assurer que la variable cible 'precoce' est binaire (0/1)
if df['precoce'].dtype == 'object':
    df['precoce'] = df['precoce'].map({'Oui': 1, 'Non': 0})
else:
    df['precoce'] = df['precoce'].astype(int)

# Liste des variables explicatives (toutes sauf 'precoce')
var_list = [col for col in df.columns if col != 'precoce']

# Détection du type de variable (simple)
def est_quantitative(col):
    return pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 5

# ---------- Définition de l'interface utilisateur ----------
app_ui = ui.page_navbar(
    ui.nav_panel(
    "Méthode",
    ui.layout_columns(
        # Colonne de gauche : image
        ui.div(
            ui.img(src="flowchart.png", style="width: 100%; max-width: 70%;"),
        ),
        # Colonne de droite : titre et liste
        ui.div(
            ui.h2("Méthodologie de l'étude"),
            ui.tags.ul(
                ui.tags.li("Point méthodologique 1 : ..."),
                ui.tags.li("Point méthodologique 2 : ..."),
                ui.tags.li("Point méthodologique 3 : ..."),
                ui.tags.li("Point méthodologique 4 : ..."),
                ui.tags.li("Point méthodologique 5 : ..."),
            ),
        ),
        col_widths=(6, 6),  # Deux colonnes de largeur égale
        gap="15px",
    ),
),
    ui.nav_panel(
        "Description",
        ui.layout_columns(
            ui.value_box("Effectif total", ui.output_text("n_total")),
            ui.value_box("Nombre de variables", ui.output_text("n_vars")),
            ui.value_box("Décès précoce (Y)", ui.output_text("y_precoce")),
            col_widths=(4, 4, 4),
        ),
        ui.hr(),
        ui.layout_sidebar(
            ui.sidebar(
                ui.input_selectize(
                    "var_dist",
                    "Choisissez une variable",
                    choices=var_list,
                    selected=var_list[0] if var_list else None,
                    multiple=False,  # ← sélection unique
                ),
                width=3,
            ),
            ui.card(
                ui.card_header("Distributions"),
                ui.output_ui("dist_plot"),
            ),
        ),
    ),
    ui.nav_panel(
        "Statistiques analytiques",
        ui.h3("Régression logistique"),
        ui.layout_columns(
            ui.card(
                ui.card_header("Régression logistique univariée"),
                ui.input_selectize(
                    "x_var",
                    "Choisissez une variable explicative",
                    choices=var_list,
                    selected=var_list[0] if var_list else None,
                    multiple=False,  # ← sélection unique
                ),
                ui.output_ui("logistic_plot"),
            ),
            ui.card(
                ui.card_header("Forest plot de la régression multiple"),
                ui.img(src="forest_plot_multiple.png", style="width: 80%;"),
            ),
            col_widths=(6, 6),
        ),
    ),
    title=ui.div(
        ui.h1("Projet registre ReAC", style="margin-bottom: 2px; font-size: 1.5rem;"),
        ui.h6("Décès par AC avant l'espérance de vie à 65 ans", style="margin-top: 0; color: #6c757d; font-size: 0.9rem;"),
        style="text-align: left; display: inline-block;"
    ),
    id="navbar",
)

# ---------- Serveur ----------
def server(input, output, session):
    # --- Page Vue d'ensemble ---
    @output
    @render.text
    def n_total():
        return f"{len(df)}"

    @output
    @render.text
    def n_vars():
        return f"{len(df.columns)}"

    @output
    @render.text
    def y_precoce():
        nb_precoce = df['precoce'].sum()
        pourc = (nb_precoce / len(df)) * 100
        return f"{nb_precoce} ({pourc:.1f}%)"

    @output
    @render.ui
    def dist_plot():
        var = input.var_dist()
        if not var:
            return ui.p("Aucune variable sélectionnée.")
        
        if est_quantitative(var):
            fig = px.box(df, x='precoce', y=var,
                         title=f"Distribution de {var} selon le décès précoce",
                         labels={'precoce': 'Décès précoce', var: var})
        else:
            ct = pd.crosstab(df[var], df['precoce'])
            fig = px.bar(ct, barmode='group',
                         title=f"Distribution de {var} selon le décès précoce",
                         labels={'value': 'Effectif', 'precoce': 'Décès précoce'})
        return ui.HTML(fig.to_html(include_plotlyjs="cdn"))

    # --- Page Analyse ---
    @output
    @render.ui
    def logistic_plot():
        var_sel = input.x_var()
        if not var_sel:
            return ui.p("Veuillez sélectionner une variable.")
        
        # Préparer les données (une seule variable)
        X = df[[var_sel]].copy()
        y = df['precoce']
        
        # Vérifier que la variable est numérique
        if not pd.api.types.is_numeric_dtype(X[var_sel]):
            return ui.p("Erreur : la variable doit être numérique pour la régression logistique.")
        
        # Ajouter une constante
        X_const = sm.add_constant(X)
        
        # Ajuster le modèle
        try:
            model = sm.Logit(y, X_const).fit(disp=0)
        except Exception as e:
            return ui.p(f"Erreur d'ajustement du modèle : {e}")
        
        # Extraire les résultats : OR et IC 95% pour la variable (pas la constante)
        params = model.params
        conf = model.conf_int()
        or_val = np.exp(params[var_sel])
        or_ci_low = np.exp(conf.loc[var_sel, 0])
        or_ci_high = np.exp(conf.loc[var_sel, 1])
        
        # Créer un forest plot avec un seul point
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[or_val],
            y=[var_sel],
            mode='markers',
            marker=dict(size=12, color='blue'),
            error_x=dict(
                type='data',
                symmetric=False,
                array=[or_ci_high - or_val],
                arrayminus=[or_val - or_ci_low],
                thickness=1.5,
                width=5
            ),
            name="OR (IC 95%)"
        ))
        fig.add_vline(x=1, line_dash="dash", line_color="red")
        fig.update_layout(
            title="Odds Ratio avec intervalle de confiance à 95%",
            xaxis_title="Odds Ratio (échelle log)",
            yaxis_title="Variable",
            height=300,
            showlegend=False
        )
        return ui.HTML(fig.to_html(include_plotlyjs="cdn"))

# ---------- Création de l'application ----------
from shiny import App

app = App(app_ui, server, static_assets=BASE_DIR / "www")

# Pour lancer l'application : shinylive export ou simplement python app.py
# avec : uvicorn app:app --reload (si utilisation de shiny[asgi])
