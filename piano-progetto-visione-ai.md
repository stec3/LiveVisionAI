# LiveVision — Riconoscimento oggetti in tempo reale con AI

Mini-progetto da 1 settimana per il portfolio GitHub. Livello: principiante.

## Cosa fa

Un'app che accende la webcam e riconosce in tempo reale gli oggetti inquadrati, disegnando riquadri colorati con etichetta e percentuale di confidenza: "person 99%", "cup 94%", "cell phone 89%". Riconosce 80 tipi di oggetti (persone, animali, veicoli, oggetti comuni).

In più: contatore oggetti sullo schermo, scatto di screenshot, e una "modalità sentinella" che ti avvisa quando compare un certo oggetto (es. una persona).

## Perché fa dire wow

- Sembra fantascienza ma gira sul tuo portatile, senza GPU speciale.
- La demo è irresistibile: chiunque la veda vuole inquadrare qualcosa per provare.
- Nel portfolio dimostra: computer vision, uso di modelli AI, elaborazione video in tempo reale — roba che pochi junior hanno nel repo.

## Il trucco (che è anche il punto di forza)

Usi **YOLO**, un modello di visione artificiale pre-addestrato e open source, tramite la libreria `ultralytics`. Il riconoscimento in sé funziona in ~5 righe di codice: il tuo lavoro è costruirci sopra un'applicazione vera — interfaccia, funzioni, rifinitura. Esattamente come si lavora con l'AI nelle aziende.

## Stack

- **Python 3.12**
- **ultralytics** — il modello YOLO (`pip install ultralytics`)
- **OpenCV** — cattura webcam e disegno su video (installato con ultralytics)
- Tutto gira in locale, **gratis, nessuna API key**

## Piano giorno per giorno

### Giorno 1 — Setup e prima magia
- Repo GitHub: README provvisorio, `.gitignore` Python, licenza MIT.
- Virtual environment, `pip install ultralytics`.
- Script `test.py`: carica il modello e riconosce gli oggetti in una **foto** (5 righe). Vedere la tua prima immagine annotata dall'AI è il momento "wow" personale.
- Commit: "Setup e prima detection su immagine".

### Giorno 2 — Webcam in tempo reale
- Script principale: apri la webcam con OpenCV, passa ogni frame a YOLO, mostra il video con i riquadri disegnati.
- Loop base: leggi frame → detect → disegna → mostra → esci con 'q'.
- Se va lento, usa il modello più piccolo (`yolov8n`) e riduci la risoluzione: fluido su qualsiasi portatile.

### Giorno 3 — Da demo ad applicazione
- Contatore live in un angolo: "2 persone, 1 tazza, 1 telefono".
- Tasto per salvare uno screenshot annotato in una cartella `captures/`.
- Slider o tasti per la soglia di confidenza (mostra solo oggetti sopra il 60%, ecc.).
- Organizza il codice in funzioni pulite, non un unico blocco.

### Giorno 4 — Modalità sentinella
- L'utente sceglie un oggetto da sorvegliare (es. "person"): quando compare nel video, l'app emette un suono, salva uno screenshot con timestamp e scrive l'evento in un file di log.
- È la feature che trasforma il giocattolo in un prodotto: "sistema di videosorveglianza AI fai-da-te".

### Giorno 5 — Filtri e rifinitura
- Filtro classi: mostra solo le categorie scelte (es. solo persone e animali).
- Colori diversi per categoria, contatore FPS sullo schermo.
- Argomenti da riga di comando (`--webcam 0`, `--model yolov8n`, `--watch person`) con `argparse`.
- Gestione errori: webcam occupata o assente, ecc.

### Giorno 6 — README e pulizia
- README in inglese con in cima una **GIF dell'app in azione** (fondamentale: è un progetto webcam, la GIF È la demo). Registra lo schermo mentre inquadri oggetti diversi.
- Sezioni: cos'è, demo, come funziona YOLO in 3 righe, installazione, uso, feature.
- `requirements.txt`, pulizia finale del codice, nomi in inglese.

### Giorno 7 — Extra e pubblicazione
- Extra a scelta:
  - Riconoscimento anche su **file video** (`--video film.mp4`), non solo webcam
  - Statistiche di sessione: quali oggetti visti, quante volte, grafico finale
  - Tracking: segui lo stesso oggetto tra i frame con un ID (ultralytics lo fa quasi da solo)
- Topic sul repo (`python`, `computer-vision`, `yolo`, `ai`, `opencv`), descrizione, ultimo giro di revisione e commit.

## Consigli

- Commit piccoli e frequenti, messaggi chiari: la history è parte del portfolio.
- Se un giorno sfora, taglia gli extra — mai la GIF nel README: senza demo visiva questo progetto perde il 90% dell'effetto.
- Codice e README in inglese: più professionale.
- Il modello si scarica da solo al primo avvio (~6 MB per yolov8n): non committarlo, mettilo nel `.gitignore`.

## Estensioni future (roadmap nel README)

- Interfaccia web con Streamlit per usarlo dal browser
- Notifica Telegram quando la sentinella scatta
- Conteggio persone che attraversano una linea (stile negozi)
- Addestramento su oggetti personalizzati
