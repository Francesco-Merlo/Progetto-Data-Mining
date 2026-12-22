📚 Sistema di Raccomandazione "Book-Crossing" (Collaborative Filtering con SVD)

Questo progetto implementa un Recommender System basato su Collaborative Filtering per suggerire libri personalizzati agli utenti, utilizzando il dataset pubblico Book-Crossing.

L'obiettivo principale è affrontare e risolvere il problema dell'elevata sparsità dei dati (data sparsity) tipico dei sistemi di raccomandazione reali, confrontando l'approccio basato su fattorizzazione matriciale (SVD - Singular Value Decomposition) rispetto ai classici algoritmi lazy learner come il KNN.

🛠️ Metodologia e Pipeline del Progetto

Il progetto segue una struttura rigorosa divisa in 5 fasi principali (ispirata alla metodologia CRISP-DM):

1. Acquisizione e Data Cleaning (Fase 1)

I file CSV originali (Users.csv, Books.csv, Ratings.csv) presentavano inconsistenze strutturali, disallineamenti dei separatori e metadati mancanti.

Approccio conservativo: Invece di eliminare massivamente righe anomale o ricorrere all'imputazione statistica (che avrebbe introdotto un forte bias sistematico su dati così sparsi), è stato forzato il parsing sulle colonne strettamente necessarie (UserID, ISBN, BookRating), saltando solo le righe irrimediabilmente corrotte (on_bad_lines='skip').

2. Pre-Processing e Filtraggio K-Core (Fase 2)

Per abbattere il rumore statistico e la sparsità della matrice:

Rimozione dei feedback impliciti: Sono stati eliminati i voti pari a 0, in quanto indicano una semplice interazione priva di una valutazione esplicita (scala 1-10).

K-Core Filtering (Soglia = 10): Sono stati mantenuti solo gli utenti con almeno 10 recensioni e i libri con almeno 10 valutazioni. L'operazione sfrutta il lookup basato su Tabelle Hash di Pandas (.isin()), garantendo una complessità temporale media $O(1)$.

3. Scelta del Modello: Perché SVD e non KNN?

Limiti del KNN: Un approccio memory-based come il KNN soffre enormemente l'alta sparsità. Se due utenti non hanno letto gli stessi identici libri, l'intersezione nelle misure di similarità (come l'Indice di Jaccard per dati binari o la Similarità del Coseno per dati continui) si azzera, paralizzando l'algoritmo. Inoltre, calcolare le distanze in tempo reale ha una complessità computazionale insostenibile.

Vantaggi dell'SVD: L'algoritmo di fattorizzazione matriciale scompone la matrice sparsa Utenti-Item in matrici più piccole estraendo fattori latenti (caratteristiche nascoste dedotte dai pattern globali dei voti, come il genere o lo stile). Ciò consente di calcolare l'affinità tra utenti e libri anche in assenza di letture in comune.

4. Ottimizzazione: Grid Search e Cross-Validation (Fase 3 & 4)

Per prevenire l'Overfitting e calibrare gli iperparametri, è stata utilizzata una GridSearchCV (libreria surprise) con 3-Fold Cross-Validation:

param_grid = {
    'n_epochs': [10, 20],
    'lr_all': [0.002, 0.005],
    'reg_all': [0.02, 0.1]
}

Parametri ottimali trovati: {'n_epochs': 20, 'lr_all': 0.005, 'reg_all': 0.1}

Valutazione finale (5-Fold CV): Il modello ottimizzato è stato valutato tramite RMSE (Root Mean Square Error, $\approx 1.5651$) e MAE (Mean Absolute Error), monitorando inoltre Fit Time e Test Time per garantire reattività in fase di inferenza.

Nota sulla regolarizzazione: Un valore di reg_all = 0.1 ha agito come "freno" matematico essenziale per impedire al modello di memorizzare il rumore del training set.

5. Motore di Raccomandazione Top-10 (Fase 5)

Una volta addestrato il modello finale sull'intero trainset, la funzione genera_top_10(user_id, ...) filtra i libri già letti dall'utente target, predice il voto per tutti i titoli rimanenti e restituisce la classifica dei 10 libri con il punteggio stimato più alto.

Use-Case di test: Nel notebook viene testato l'utente 11676, noto outlier statistico e super-user del dataset Book-Crossing, ideale per verificare la precisione delle predizioni in uno scenario ad alta densità informativa.

💻 Requisiti e Installazione

Per eseguire il progetto in locale, assicurati di avere Python 3.x e installa le seguenti librerie:

pip install pandas matplotlib scikit-surprise

🚀 Come Eseguire il Progetto

Scarica il dataset Book-Crossing e posiziona i file Users.csv, Books.csv e Ratings.csv nella stessa directory dello script/notebook.

Apri ed esegui le celle del Jupyter Notebook in ordine sequenziale dalla Fase 1 alla Fase 5.

Per testare un utente diverso nella Fase 5, modifica il parametro user_id nella chiamata alla funzione genera_top_10().

📊 Metriche Utilizzate

RMSE (Root Mean Square Error): Penalizza quadraticamente gli errori più gravi nella predizione del voto continuo:

$$
RMSE = \sqrt{\frac{1}{N}\sum_{u,i}(r_{ui} - \hat{r}_{ui})^2}
$$

MAE (Mean Absolute Error): Misura linearmente l'errore medio in punti di valutazione:

$$
MAE = \frac{1}{N}\sum_{u,i}|r_{ui} - \hat{r}_{ui}|
$$

📝 Licenza e Riferimenti

Progetto sviluppato per l'esame di Data Mining.Dataset originale: Book-Crossing Dataset (Cai-Nicolas Ziegler).
