
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==================================================
# AURELUNE CUSTOMER ANALYTICS
# Project Work PW28
# ==================================================

# 1. CONFIGURAZIONE DELLA PAGINA

st.set_page_config(
    page_title="Aurelune Customer Analytics",
    page_icon="🌙",
    layout="wide"
)

# 2. PERSONALIZZAZIONE GRAFICA

st.markdown("""
<style>
.stApp {
    background-color: #FAF8F5;
    color: #302B28;
}
[data-testid="stSidebar"] {
    background-color: #EEE8E0;
}
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E5DED5;
    padding: 18px;
    border-radius: 12px;
}
h1, h2, h3 {
    color: #554638;
}
.aurelune-header {
    text-align: center;
    padding: 25px;
    background-color: #EDE5DA;
    border-radius: 12px;
    margin-bottom: 20px;
}
.aurelune-brand {
    font-family: Georgia, serif;
    font-size: 42px;
    letter-spacing: 9px;
    color: #554638;
}
.aurelune-subtitle {
    font-size: 13px;
    letter-spacing: 4px;
    color: #776858;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="aurelune-header">
    <div class="aurelune-brand">AURELUNE</div>
    <div class="aurelune-subtitle">
        BEAUTY & PERSONAL CARE
    </div>
    <p>Customer Analytics | Marketing Intelligence</p>
</div>
""", unsafe_allow_html=True)

# 3. CARICAMENTO DATI E MODELLO

BASE = Path(__file__).resolve().parent

variabili = [
    "Numero_richieste",
    "Importo_totale_speso",
    "Giorni_ultima_richiesta"
]

@st.cache_resource
def prepara_modello():

    dati = pd.read_csv(
        BASE / "aurelune_clienti_puliti.csv"
    )

    dati["Data_iscrizione"] = pd.to_datetime(
        dati["Data_iscrizione"]
    )

    scaler = StandardScaler()

    X = scaler.fit_transform(dati[variabili])

    modello = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    dati["Cluster"] = modello.fit_predict(X)

    # Identificazione dei segmenti in base
    # alle caratteristiche effettive dei gruppi

    profili = dati.groupby("Cluster").agg(
        Spesa=("Importo_totale_speso", "mean"),
        Recency=("Giorni_ultima_richiesta", "mean")
    )

    inattivi = profili["Recency"].idxmax()

    attivi = profili.drop(
        index=inattivi
    )["Spesa"].idxmax()

    intermedi = next(
        c for c in profili.index
        if c not in [attivi, inattivi]
    )

    nomi = {
        attivi: "Aurelune Loyal",
        intermedi: "Aurelune Potential",
        inattivi: "Aurelune Reconnect"
    }

    dati["Segmento"] = dati["Cluster"].map(nomi)

    score = silhouette_score(
        X, dati["Cluster"]
    )

    return dati, scaler, modello, nomi, score


dati, scaler, modello, nomi, score = prepara_modello()

colori = {
    "Aurelune Loyal": "#B39A79",
    "Aurelune Potential": "#778C80",
    "Aurelune Reconnect": "#9296AD"
}

# 4. MENU E FILTRI

st.sidebar.title("AURELUNE")

st.sidebar.caption(
    "Customer Analytics Dashboard"
)

pagina = st.sidebar.radio(
    "Navigazione",
    [
        "Overview",
        "Customer Segmentation",
        "Customer Classification",
        "Marketing Strategy"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Filtri di analisi")

zone = st.sidebar.multiselect(
    "Zona geografica",
    sorted(dati["Zona"].unique()),
    default=sorted(dati["Zona"].unique())
)

categorie = st.sidebar.multiselect(
    "Categoria preferita",
    sorted(dati["Categoria_preferita"].unique()),
    default=sorted(dati["Categoria_preferita"].unique())
)

data_min = dati["Data_iscrizione"].min().date()
data_max = dati["Data_iscrizione"].max().date()

periodo = st.sidebar.date_input(
    "Periodo di iscrizione",
    value=(data_min, data_max),
    min_value=data_min,
    max_value=data_max
)

if len(periodo) != 2:
    st.info("Seleziona entrambe le date.")
    st.stop()

filtrati = dati[
    dati["Zona"].isin(zone)
    & dati["Categoria_preferita"].isin(categorie)
    & (
        dati["Data_iscrizione"]
        >= pd.Timestamp(periodo[0])
    )
    & (
        dati["Data_iscrizione"]
        <= pd.Timestamp(periodo[1])
    )
].copy()

st.sidebar.caption(
    f"Clienti selezionati: {len(filtrati)} "
    f"su {len(dati)}"
)

st.sidebar.caption(
    "Data di riferimento: 17 dicembre 2026"
)

# Funzione per formattare gli importi

def euro(valore):
    return (
        f"{valore:,.2f} €"
        .replace(",", "X")
        .replace(".", ",")
        .replace("X", ".")
    )

# ==================================================
# 5. OVERVIEW
# ==================================================

if pagina == "Overview":

    st.title("Overview")

    st.write(
        "Panoramica dei comportamenti di acquisto "
        "e prenotazione della clientela Aurelune."
    )

    if filtrati.empty:
        st.warning(
            "Nessun cliente corrisponde ai filtri."
        )
        st.stop()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Clienti",
        len(filtrati)
    )

    c2.metric(
        "Spesa complessiva",
        euro(filtrati["Importo_totale_speso"].sum())
    )

    c3.metric(
        "Spesa media cliente",
        euro(filtrati["Importo_totale_speso"].mean())
    )

    c4.metric(
        "Prenotazioni medie",
        f"{filtrati['Numero_richieste'].mean():.2f}"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        distribuzione = (
            filtrati["Segmento"]
            .value_counts()
            .reset_index()
        )

        distribuzione.columns = [
            "Segmento", "Clienti"
        ]

        fig = px.pie(
            distribuzione,
            names="Segmento",
            values="Clienti",
            hole=0.55,
            title="Distribuzione dei segmenti",
            color="Segmento",
            color_discrete_map=colori
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    with col2:

        servizi = (
            filtrati["Categoria_preferita"]
            .value_counts()
            .reset_index()
        )

        servizi.columns = [
            "Categoria", "Clienti"
        ]

        fig = px.bar(
            servizi,
            x="Clienti",
            y="Categoria",
            orientation="h",
            title="Servizi preferiti",
            color_discrete_sequence=["#B39A79"]
        )

        fig.update_layout(
            yaxis={
                "categoryorder": "total ascending"
            }
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    st.subheader("Distribuzione geografica")

    geografica = (
        filtrati.groupby(
            ["Zona", "Segmento"]
        ).size().reset_index(name="Clienti")
    )

    fig = px.bar(
        geografica,
        x="Zona",
        y="Clienti",
        color="Segmento",
        barmode="group",
        color_discrete_map=colori
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

# ==================================================
# 6. CUSTOMER SEGMENTATION
# ==================================================

elif pagina == "Customer Segmentation":

    st.title("Customer Segmentation")

    st.write(
        "Analisi dei gruppi individuati mediante "
        "l'algoritmo K-Means."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Algoritmo", "K-Means")
    c2.metric("Cluster", modello.n_clusters)
    c3.metric("Silhouette Score", f"{score:.4f}")

    st.caption(
        "Il modello è addestrato sull'intero dataset. "
        "I filtri modificano soltanto la visualizzazione."
    )

    if filtrati.empty:
        st.warning(
            "Nessun cliente corrisponde ai filtri."
        )
        st.stop()

    st.subheader("Mappa della clientela")

    assi = {
        "Numero di prenotazioni": "Numero_richieste",
        "Spesa totale (€)": "Importo_totale_speso",
        "Giorni dall'ultima prenotazione":
            "Giorni_ultima_richiesta",
        "Spesa media per prenotazione (€)":
            "Importo_medio_prenotazione"
    }

    c1, c2 = st.columns(2)

    asse_x = c1.selectbox(
        "Asse orizzontale",
        list(assi.keys()),
        index=0
    )

    asse_y = c2.selectbox(
        "Asse verticale",
        list(assi.keys()),
        index=1
    )

    fig = px.scatter(
        filtrati,
        x=assi[asse_x],
        y=assi[asse_y],
        color="Segmento",
        hover_name="ID_cliente",
        hover_data=[
            "Zona",
            "Categoria_preferita",
            "Giorni_ultima_richiesta"
        ],
        color_discrete_map=colori,
        labels={
            assi[asse_x]: asse_x,
            assi[asse_y]: asse_y
        },
        opacity=0.75
    )

    fig.update_traces(
        marker=dict(size=9)
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    st.subheader("Profili dei segmenti")

    profili = filtrati.groupby("Segmento").agg(
        Clienti=("ID_cliente", "count"),
        Prenotazioni_medie=("Numero_richieste", "mean"),
        Spesa_totale_media=("Importo_totale_speso", "mean"),
        Giorni_ultima_prenotazione=(
            "Giorni_ultima_richiesta", "mean"
        ),
        Spesa_media_prenotazione=(
            "Importo_medio_prenotazione", "mean"
        )
    ).round(2)

    st.dataframe(
        profili,
        use_container_width=True
    )

    st.subheader("Valutazione del modello")

    confronto = pd.read_csv(
        BASE / "aurelune_confronto_cluster.csv"
    )

    fig = px.line(
        confronto,
        x="Numero_cluster",
        y="Silhouette_score",
        markers=True,
        color_discrete_sequence=["#B39A79"]
    )

    fig.update_xaxes(dtick=1)

    st.plotly_chart(
        fig, use_container_width=True
    )

    st.dataframe(
        confronto.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Dettaglio clienti")

    st.dataframe(
        filtrati,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Scarica clienti selezionati",
        filtrati.to_csv(index=False).encode("utf-8"),
        file_name="aurelune_clienti_filtrati.csv",
        mime="text/csv"
    )

# ==================================================
# 7. CUSTOMER CLASSIFICATION
# ==================================================

elif pagina == "Customer Classification":

    st.title("Customer Classification")

    st.write(
        "Assegnazione automatica di nuovi clienti "
        "ai segmenti esistenti."
    )

    st.caption(
        "La classificazione utilizza il modello "
        "addestrato sul dataset completo, "
        "indipendentemente dai filtri laterali."
    )

    tab1, tab2 = st.tabs([
        "Singolo cliente",
        "Caricamento CSV"
    ])

    with tab1:

        with st.form("nuovo_cliente"):

            numero = st.number_input(
                "Numero di prenotazioni negli ultimi 365 giorni",
                min_value=1,
                value=5,
                step=1
            )

            spesa = st.number_input(
                "Importo totale speso in servizi (€)",
                min_value=0.0,
                value=250.0,
                step=10.0
            )

            giorni = st.number_input(
                "Giorni dall'ultima prenotazione",
                min_value=0,
                max_value=365,
                value=30,
                step=1
            )

            conferma = st.form_submit_button(
                "Classifica cliente"
            )

        if conferma:

            nuovo = pd.DataFrame([{
                "Numero_richieste": numero,
                "Importo_totale_speso": spesa,
                "Giorni_ultima_richiesta": giorni
            }])

            nuovo_normalizzato = scaler.transform(
                nuovo[variabili]
            )

            cluster = modello.predict(
                nuovo_normalizzato
            )[0]

            segmento = nomi[cluster]

            st.success(
                f"Segmento assegnato: {segmento}"
            )

            st.write(
                f"Cluster tecnico: {cluster}"
            )

    with tab2:

        st.subheader("Importazione di nuovi clienti")

        st.write(
            "Carica un CSV contenente almeno "
            "le tre variabili richieste dal modello."
        )

        esempio = pd.DataFrame({
            "ID_cliente": [
                "NUOVO001",
                "NUOVO002",
                "NUOVO003"
            ],
            "Numero_richieste": [15, 4, 2],
            "Importo_totale_speso": [1000, 250, 100],
            "Giorni_ultima_richiesta": [5, 35, 180]
        })

        st.download_button(
            "Scarica CSV di esempio",
            esempio.to_csv(index=False).encode("utf-8"),
            file_name="aurelune_nuovi_clienti.csv",
            mime="text/csv"
        )

        file = st.file_uploader(
            "Carica il file CSV",
            type=["csv"]
        )

        if file is not None:

            try:

                nuovi = pd.read_csv(file)

                mancanti = [
                    v for v in variabili
                    if v not in nuovi.columns
                ]

                if mancanti:

                    st.error(
                        "Colonne mancanti: "
                        + ", ".join(mancanti)
                    )

                elif nuovi.empty:

                    st.error("Il file non contiene clienti.")

                else:

                    numerici = nuovi[variabili].apply(
                        pd.to_numeric,
                        errors="coerce"
                    )

                    non_validi = (
                        numerici.isna().any(axis=1)
                        | ~np.isfinite(numerici).all(axis=1)
                        | (numerici["Numero_richieste"] < 1)
                        | (
                            numerici["Numero_richieste"] % 1
                            != 0
                        )
                        | (
                            numerici["Importo_totale_speso"] < 0
                        )
                        | (
                            numerici["Giorni_ultima_richiesta"] < 0
                        )
                        | (
                            numerici["Giorni_ultima_richiesta"] > 365
                        )
                        | (
                            numerici["Giorni_ultima_richiesta"] % 1
                            != 0
                        )
                    )

                    if non_validi.any():

                        st.error(
                            "Il file contiene valori "
                            "mancanti o non validi."
                        )

                    else:

                        X_nuovi = scaler.transform(
                            numerici
                        )

                        nuovi["Cluster"] = modello.predict(
                            X_nuovi
                        )

                        nuovi["Segmento"] = nuovi[
                            "Cluster"
                        ].map(nomi)

                        st.success(
                            f"{len(nuovi)} clienti classificati."
                        )

                        st.dataframe(
                            nuovi,
                            hide_index=True,
                            use_container_width=True
                        )

                        st.download_button(
                            "Scarica risultati",
                            nuovi.to_csv(
                                index=False
                            ).encode("utf-8"),
                            file_name=(
                                "aurelune_nuovi_segmentati.csv"
                            ),
                            mime="text/csv"
                        )

            except Exception as errore:

                st.error(
                    f"Errore nella lettura del file: {errore}"
                )

# ==================================================
# 8. MARKETING STRATEGY
# ==================================================

elif pagina == "Marketing Strategy":

    st.title("Marketing Strategy")

    st.write(
        "Proposte di marketing differenziato "
        "basate sui segmenti della clientela."
    )

    st.caption(
        "Le strategie sono ipotesi applicative "
        "e non risultati di campagne reali."
    )

    strategie = {

        "Aurelune Loyal": {
            "profilo": (
                "Clienti attivi con elevato "
                "valore economico."
            ),
            "obiettivo": "Consolidare la fidelizzazione.",
            "azioni": [
                "Programmi fedeltà e vantaggi esclusivi",
                "Promemoria personalizzati dei trattamenti",
                "Offerte su servizi complementari",
                "Accesso anticipato alle promozioni"
            ]
        },

        "Aurelune Potential": {
            "profilo": (
                "Clienti moderatamente attivi "
                "con potenziale di crescita."
            ),
            "obiettivo": (
                "Incrementare la frequenza "
                "delle prenotazioni."
            ),
            "azioni": [
                "Pacchetti di trattamenti",
                "Offerte sulla categoria preferita",
                "Incentivi alla seconda prenotazione",
                "Suggerimenti di servizi complementari"
            ]
        },

        "Aurelune Reconnect": {
            "profilo": (
                "Clienti con un lungo periodo "
                "di inattività."
            ),
            "obiettivo": "Favorire la riattivazione.",
            "azioni": [
                "Campagne di riattivazione",
                "Coupon personalizzati",
                "Promemoria dei servizi preferiti",
                "Offerte per tornare a prenotare"
            ]
        }
    }

    for segmento, strategia in strategie.items():

        with st.container(border=True):

            st.subheader(segmento)

            gruppo = filtrati[
                filtrati["Segmento"] == segmento
            ]

            st.metric(
                "Clienti selezionati",
                len(gruppo)
            )

            st.write(strategia["profilo"])

            st.markdown(
                "**Obiettivo:** "
                + strategia["obiettivo"]
            )

            st.markdown("**Azioni consigliate:**")

            for azione in strategia["azioni"]:
                st.write("• " + azione)

    st.divider()

    st.subheader("Possibili sviluppi futuri")

    st.write("""
    - Promemoria basati sulla periodicità dei trattamenti.
    - Promemoria di riacquisto dei prodotti cosmetici.
    - Integrazione dello storico degli acquisti.
    - Analisi del Customer Lifetime Value.
    - Aggiornamento periodico della segmentazione.
    - Valutazione delle campagne mediante A/B testing.
    """)

    st.info(
        "I promemoria di riacquisto richiedono dati "
        "aggiuntivi sui prodotti e sulle date di acquisto, "
        "non presenti nel dataset attuale."
    )

# ==================================================
# 9. FOOTER
# ==================================================

st.divider()

st.caption(
    "AURELUNE Customer Analytics | Project Work PW28 | "
    "Prototipo dimostrativo basato su dati sintetici. "
    "Nessun dato personale reale utilizzato."
)
