# LiveVisionAI

*[Read in English](README.md)*

Riconoscimento di oggetti in tempo reale dalla tua webcam, basato su YOLO. Inquadra qualsiasi cosa e vedila etichettata all'istante: "person 99%", "cup 94%", "cell phone 89%".

> 🚧 Lavori in corso — GIF di demo in arrivo.

## Cosa fa

LiveVisionAI accende la webcam e riconosce in tempo reale 80 tipi di oggetti comuni (persone, animali, veicoli, oggetti di uso quotidiano), disegnando riquadri colorati con etichetta e percentuale di confidenza.

Funzionalità extra:
- Contatore oggetti live a schermo
- Scatto di screenshot
- "Modalità sentinella": ricevi un avviso (suono + screenshot salvato) quando compare un oggetto scelto, es. una persona

## Perché è interessante

- Gira su un normale portatile, nessuna GPU speciale richiesta
- Demo dal vivo: inquadra qualsiasi cosa e guardala riconosciuta all'istante
- Dimostra computer vision, uso di modelli AI applicati ed elaborazione video in tempo reale

## Come funziona

Il riconoscimento è basato su **YOLO** (libreria `ultralytics`), un modello di visione artificiale pre-addestrato e open source. Tutto gira in locale — gratis, nessuna API key richiesta.

## Stack tecnologico

- Python 3.12
- [ultralytics](https://github.com/ultralytics/ultralytics) (YOLO)
- OpenCV (cattura webcam e disegno video)

## Installazione

```bash
git clone https://github.com/<tuo-username>/LiveVisionAI.git
cd LiveVisionAI
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Uso

```bash
python main.py
```

Altre opzioni (scelta webcam, dimensione modello, modalità sentinella) in arrivo.

## Roadmap

- [ ] Interfaccia web con Streamlit
- [ ] Notifica Telegram quando scatta la modalità sentinella
- [ ] Conteggio persone che attraversano una linea (stile negozi)
- [ ] Addestramento su oggetti personalizzati

## Licenza

MIT
