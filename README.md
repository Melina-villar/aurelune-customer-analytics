
# AURELUNE Customer Analytics

## Project Work PW28

Sistema di segmentazione automatica della clientela per un'azienda digitale di servizi nel settore Beauty & Personal Care.

## Descrizione del progetto

Aurelune è una piattaforma digitale fittizia operante nel mercato italiano, specializzata nella prenotazione di servizi beauty presso saloni e professionisti convenzionati, nella vendita online di prodotti professionali e di gift card.

Il progetto ha l'obiettivo di sviluppare un prototipo di segmentazione automatica della clientela attraverso tecniche di Machine Learning non supervisionato, al fine di supportare strategie di marketing personalizzato e fidelizzazione.

## Dashboard online

La dashboard interattiva è disponibile al seguente indirizzo:

https://aurelune-customer-analytics.streamlit.app/

## Dataset

Il dataset contiene 400 clienti sintetici, generati appositamente mediante Python.

Non sono stati utilizzati dati personali o informazioni relative a clienti reali.

Le principali variabili analizzate sono:

- Numero di prenotazioni.
- Importo totale speso nei servizi.
- Giorni trascorsi dall'ultima prenotazione.

Le informazioni relative alla zona geografica, alla data di iscrizione e alla categoria di servizio preferita sono utilizzate per l'esplorazione dei risultati.

## Metodologia

La pipeline di elaborazione comprende:

1. Generazione dei dati sintetici.
2. Pulizia e gestione dei valori mancanti.
3. Standardizzazione delle variabili numeriche mediante StandardScaler.
4. Applicazione dell'algoritmo K-Means.
5. Confronto tra configurazioni con 3, 4 e 5 cluster.
6. Valutazione mediante Silhouette Score.
7. Interpretazione dei segmenti.
8. Visualizzazione mediante dashboard interattiva.

## Risultati

La configurazione selezionata comprende tre cluster, con un Silhouette Score pari a 0,5251.

| Segmento | Clienti | Percentuale |
|---|---:|---:|
| Aurelune Loyal | 116 | 29% |
| Aurelune Potential | 203 | 50,75% |
| Aurelune Reconnect | 81 | 20,25% |

## Struttura del repository

- `aurelune_analisi.py`: script eseguibile per la generazione, la pulizia e la segmentazione dei dati.
- `aurelune_analisi.ipynb`: notebook originale di analisi.
- `app.py`: codice sorgente della dashboard.
- `requirements.txt`: dipendenze Python.
- `aurelune_clienti_sintetici.csv`: dataset originale.
- `aurelune_clienti_puliti.csv`: dataset dopo la preparazione.
- `aurelune_clienti_segmentati.csv`: risultati del clustering.
- `aurelune_confronto_cluster.csv`: confronto delle configurazioni.
- `aurelune_profili_cluster.csv`: statistiche descrittive dei segmenti.
- `aurelune_silhouette.png`: grafico di valutazione.

## Istruzioni per l'esecuzione locale

Scaricare il repository tramite GitHub, utilizzando l'opzione Download ZIP, ed estrarre il contenuto.

Aprire un terminale nella cartella del progetto.

Installare le dipendenze richieste:

```bash
python -m pip install -r requirements.txt
```

Eseguire lo script di analisi:

```bash
python aurelune_analisi.py
```

Lo script genera nuovamente i dataset, le tabelle dei risultati e il grafico di valutazione nella cartella del progetto, sostituendo gli eventuali file di output già presenti.

Per avviare la dashboard:

```bash
python -m streamlit run app.py
```

## Funzionalità della dashboard

- Panoramica degli indicatori aziendali.
- Visualizzazione e analisi dei segmenti.
- Filtri geografici, temporali e per categoria di servizio.
- Grafici e tabelle interattive.
- Classificazione di nuovi clienti mediante inserimento manuale o caricamento CSV.
- Esportazione dei risultati.
- Proposte di strategie di marketing differenziato.

## Tecnologie utilizzate

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Plotly
- Streamlit
- Google Colab
- GitHub

## Limiti del progetto

Il sistema rappresenta un prototipo dimostrativo basato esclusivamente su dati sintetici.

I risultati non costituiscono evidenze empiriche sul mercato beauty italiano. Le strategie di marketing individuate rappresentano proposte applicative la cui efficacia dovrebbe essere verificata attraverso dati reali e successive sperimentazioni.
