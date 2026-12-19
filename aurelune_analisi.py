# -*- coding: utf-8 -*-
"""AURELUNE Customer Analytics - PW28.
Generazione dei dati sintetici, pulizia e segmentazione.
Esecuzione: python aurelune_analisi.py
I file prodotti vengono salvati nella cartella dello script.
"""

import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent

# AURELUNE - Generazione del dataset sintetico

# 1. Impostazioni iniziali
np.random.seed(42)
n_clienti = 400
data_riferimento = pd.Timestamp("2026-12-17")

# Periodo di osservazione: ultimi 365 giorni

# 2. Categorie dei servizi offerti
# Fasce di prezzo ipotetiche per singola prenotazione
servizi = {
    "Trattamenti viso": (35, 100),
    "Make-up": (40, 120),
    "Manicure": (20, 65),
    "Pedicure": (25, 60),
    "Hair styling": (25, 120),
    "Ciglia e sopracciglia": (30, 100),
    "Trattamenti corpo": (40, 110),
    "Trattamenti drenanti": (45, 100)
}

# 3. Generazione dei comportamenti simulati
comportamenti = np.random.choice(
    ["Attivi", "Occasionali", "Recenti", "Inattivi"],
    size=n_clienti,
    p=[0.35, 0.30, 0.15, 0.20]
)

# 4. Generazione dei record
records = []

for i, comportamento in enumerate(comportamenti):

    zona = np.random.choice(
        ["Nord", "Centro", "Sud", "Isole"]
    )

    categoria = np.random.choice(list(servizi.keys()))

    if comportamento == "Attivi":
        giorni_iscrizione = np.random.randint(180, 366)
        numero_richieste = np.random.randint(8, 21)
        giorni_ultima = np.random.randint(1, 21)

    elif comportamento == "Occasionali":
        giorni_iscrizione = np.random.randint(100, 366)
        numero_richieste = np.random.randint(2, 8)
        giorni_ultima = np.random.randint(15, 100)

    elif comportamento == "Recenti":
        giorni_iscrizione = np.random.randint(7, 61)
        numero_richieste = np.random.randint(1, 4)
        giorni_ultima = np.random.randint(
            0, giorni_iscrizione + 1
        )

    else:
        giorni_iscrizione = np.random.randint(240, 366)
        numero_richieste = np.random.randint(1, 5)
        giorni_ultima = np.random.randint(120, 241)

    # Calcolo della data di iscrizione
    data_iscrizione = data_riferimento - pd.Timedelta(
        days=int(giorni_iscrizione)
    )

    # Calcolo della spesa in base al servizio preferito
    prezzo_min, prezzo_max = servizi[categoria]

    importo_medio = np.random.uniform(
        prezzo_min, prezzo_max
    )

    importo_totale = round(
        numero_richieste * importo_medio, 2
    )

    records.append({
        "ID_cliente": f"AUR{i+1:04d}",
        "Zona": zona,
        "Data_iscrizione": data_iscrizione,
        "Numero_richieste": numero_richieste,
        "Importo_totale_speso": importo_totale,
        "Giorni_ultima_richiesta": giorni_ultima,
        "Categoria_preferita": categoria
    })

# 5. Creazione del DataFrame
clienti = pd.DataFrame(records)

# 6. Inserimento intenzionale di valori mancanti
for colonna in [
    "Zona",
    "Importo_totale_speso",
    "Categoria_preferita"
]:
    indici = np.random.choice(
        clienti.index, size=5, replace=False
    )
    clienti.loc[indici, colonna] = np.nan

# 7. Esportazione del dataset
clienti.to_csv(
    BASE / "aurelune_clienti_sintetici.csv",
    index=False
)

# 8. Visualizzazione dei risultati
print("AURELUNE - DATASET SINTETICO")
print("Data di riferimento:", data_riferimento.date())
print("Numero di clienti:", len(clienti))
print("Numero di variabili:", len(clienti.columns))

print("\nAnteprima del dataset:")
print(clienti.head(10))

print("\nDistribuzione delle categorie:")
print(clienti["Categoria_preferita"].value_counts())

print("\nValori mancanti:")
print(clienti.isnull().sum())

# 9. Controllo di coerenza temporale
giorni_da_iscrizione = (
    data_riferimento - clienti["Data_iscrizione"]
).dt.days

errori_temporali = (
    clienti["Giorni_ultima_richiesta"] > giorni_da_iscrizione
).sum()

print("\nIncoerenze temporali:", errori_temporali)


# Fase 2 - Pulizia e preparazione dei dati

# AURELUNE - Pulizia e preparazione dei dati

import pandas as pd
import numpy as np

# 1. Caricamento del dataset originale
clienti = pd.read_csv(BASE / "aurelune_clienti_sintetici.csv")

# 2. Creazione di una copia di lavoro
clienti_puliti = clienti.copy()

print("Valori mancanti prima della pulizia:")
print(clienti_puliti.isnull().sum())

# 3. Gestione delle informazioni categoriche mancanti
clienti_puliti["Zona"] = (
    clienti_puliti["Zona"].fillna("Non specificata")
)

clienti_puliti["Categoria_preferita"] = (
    clienti_puliti["Categoria_preferita"]
    .fillna("Non specificata")
)

# 4. Calcolo della spesa media per prenotazione
clienti_puliti["Importo_medio_prenotazione"] = (
    clienti_puliti["Importo_totale_speso"] /
    clienti_puliti["Numero_richieste"]
)

# 5. Calcolo delle mediane per categoria
mediane_categoria = clienti_puliti.groupby(
    "Categoria_preferita"
)["Importo_medio_prenotazione"].median()

mediana_generale = clienti_puliti[
    "Importo_medio_prenotazione"
].median()

# 6. Gestione degli importi mancanti
for indice in clienti_puliti.index[
    clienti_puliti["Importo_totale_speso"].isna()
]:

    categoria = clienti_puliti.loc[
        indice, "Categoria_preferita"
    ]

    numero_richieste = clienti_puliti.loc[
        indice, "Numero_richieste"
    ]

    stima = mediane_categoria.get(
        categoria, mediana_generale
    )

    if pd.isna(stima) or categoria == "Non specificata":
        stima = mediana_generale

    clienti_puliti.loc[
        indice, "Importo_totale_speso"
    ] = round(stima * numero_richieste, 2)

# 7. Ricalcolo dell'importo medio
clienti_puliti["Importo_medio_prenotazione"] = (
    clienti_puliti["Importo_totale_speso"] /
    clienti_puliti["Numero_richieste"]
).round(2)

# 8. Conversione delle date
clienti_puliti["Data_iscrizione"] = pd.to_datetime(
    clienti_puliti["Data_iscrizione"]
)

# 9. Controllo dei duplicati
duplicati = clienti_puliti[
    "ID_cliente"
].duplicated().sum()

# 10. Verifica finale
print("\nValori mancanti dopo la pulizia:")
print(clienti_puliti.isnull().sum())

print("\nNumero di ID duplicati:", duplicati)
print("Numero di clienti:", len(clienti_puliti))
print("Numero di variabili:", len(clienti_puliti.columns))

print(clienti_puliti.head(10))

# 11. Salvataggio del dataset pulito
clienti_puliti.to_csv(
    BASE / "aurelune_clienti_puliti.csv",
    index=False
)


# Fase 3 - Normalizzazione e segmentazione della clientela

# AURELUNE - Normalizzazione e segmentazione

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Salvataggio del grafico senza finestra interattiva
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Caricamento del dataset pulito
clienti = pd.read_csv(BASE / "aurelune_clienti_puliti.csv")

# 2. Selezione delle variabili per il clustering
variabili = [
    "Numero_richieste",
    "Importo_totale_speso",
    "Giorni_ultima_richiesta"
]

X = clienti[variabili]

# 3. Normalizzazione delle variabili
scaler = StandardScaler()
X_normalizzato = scaler.fit_transform(X)

print("NORMALIZZAZIONE COMPLETATA")

print(pd.DataFrame(
    X_normalizzato,
    columns=variabili
).head(10))

# 4. Confronto tra 3, 4 e 5 cluster
risultati = []

for k in [3, 4, 5]:

    modello = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    etichette = modello.fit_predict(X_normalizzato)

    silhouette = silhouette_score(
        X_normalizzato,
        etichette
    )

    risultati.append({
        "Numero_cluster": k,
        "Silhouette_score": silhouette,
        "Inerzia": modello.inertia_
    })

# 5. Tabella dei risultati
confronto = pd.DataFrame(risultati)

print("\nCONFRONTO TRA CONFIGURAZIONI")
print(confronto.round(4))

# 6. Grafico del Silhouette Score
plt.figure(figsize=(8, 5))

plt.plot(
    confronto["Numero_cluster"],
    confronto["Silhouette_score"],
    marker="o",
    color="#B39A79"
)

plt.title("Aurelune - Confronto Silhouette Score")
plt.xlabel("Numero di cluster")
plt.ylabel("Silhouette Score")
plt.xticks([3, 4, 5])
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    BASE / "aurelune_silhouette.png",
    dpi=150
)

plt.close()

# 7. Scelta della configurazione migliore
miglior_k = int(
    confronto.loc[
        confronto["Silhouette_score"].idxmax(),
        "Numero_cluster"
    ]
)

print("\nNumero di cluster selezionato:", miglior_k)

# 8. Addestramento del modello definitivo
kmeans = KMeans(
    n_clusters=miglior_k,
    random_state=42,
    n_init=10
)

clienti["Cluster"] = kmeans.fit_predict(
    X_normalizzato
)

# 9. Profilo dei cluster
profili = clienti.groupby("Cluster").agg(
    Numero_clienti=("ID_cliente", "count"),
    Prenotazioni_medie=("Numero_richieste", "mean"),
    Spesa_totale_media=("Importo_totale_speso", "mean"),
    Giorni_medi_ultima_richiesta=(
        "Giorni_ultima_richiesta", "mean"
    ),
    Spesa_media_prenotazione=(
        "Importo_medio_prenotazione", "mean"
    )
).round(2)

print("\nPROFILI DEI CLUSTER")
print(profili)

# 10. Salvataggio dei risultati
clienti.to_csv(
    BASE / "aurelune_clienti_segmentati.csv",
    index=False
)

confronto.to_csv(
    BASE / "aurelune_confronto_cluster.csv",
    index=False
)

profili.to_csv(
    BASE / "aurelune_profili_cluster.csv"
)



print("\nAnalisi completata. CSV e grafico salvati in:", BASE)
