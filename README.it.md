# LiveVisionAI

*[Read in English](README.md)*

Riconoscimento di oggetti in tempo reale dalla tua webcam, basato su YOLO. Inquadra qualsiasi cosa e vedila etichettata all'istante: "person 99%", "cup 94%", "cell phone 89%".

> 🚧 GIF di demo in arrivo.

## Cosa fa

LiveVisionAI accende la webcam e riconosce in tempo reale 80 tipi di oggetti comuni (persone, animali, veicoli, oggetti di uso quotidiano), disegnando riquadri colorati con etichetta e percentuale di confidenza.

- **Contatore live** — quanti oggetti di ogni tipo ci sono in questo momento
- **Screenshot** — premi `s` per salvare il fotogramma annotato in `captures/`
- **Soglia regolabile** — `+` e `-` cambiano la confidenza minima senza riavviare
- **Modalità sentinella** — scegli un oggetto da sorvegliare: quando compare ricevi un beep, un avviso a schermo, uno screenshot con timestamp e una riga nel file di log
- **Filtro classi** — mostra solo le categorie che ti interessano
- **Tracking** — segue lo stesso oggetto tra i fotogrammi con un ID persistente
- **File video** — esegue il riconoscimento su un video registrato invece che sulla webcam

## Perché è interessante

- Gira su un normale portatile, nessuna GPU speciale richiesta
- Demo dal vivo: inquadra qualsiasi cosa e guardala riconosciuta all'istante
- Dimostra computer vision, uso di modelli AI applicati ed elaborazione video in tempo reale

## Come funziona

Il riconoscimento è basato su **YOLO** (libreria `ultralytics`), un modello di visione artificiale pre-addestrato e open source. Ogni fotogramma della webcam viene passato al modello, che restituisce gli oggetti trovati con coordinate e confidenza; l'app li disegna sul fotogramma e mostra il risultato. Tutto gira in locale — gratis, nessuna API key richiesta.

Su Apple Silicon il modello gira sulla GPU tramite il backend MPS di PyTorch, rilevato automaticamente.

## Stack tecnologico

- Python 3.10+
- [ultralytics](https://github.com/ultralytics/ultralytics) (YOLO)
- OpenCV (cattura webcam e disegno video)

## Installazione

```bash
git clone https://github.com/stec3/LiveVisionAI.git
cd LiveVisionAI
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

I pesi del modello (~6 MB per `yolov8n.pt`) si scaricano da soli al primo avvio.

## Uso

```bash
python main.py
```

### Opzioni

| Opzione | Cosa fa |
|---|---|
| `--webcam N` | quale fotocamera usare (default: `0`) |
| `--video FILE` | esegue su un file video invece che sulla webcam |
| `--model NOME` | modello YOLO da caricare (default: `yolov8n.pt`; `yolov8s.pt` è più preciso) |
| `--conf X` | soglia di confidenza iniziale, da 0 a 1 (default: `0.5`) |
| `--classes "a,b"` | mostra solo queste classi, separate da virgola |
| `--watch NOME` | modalità sentinella sull'oggetto indicato |
| `--track` | assegna un ID persistente a ogni oggetto tra i fotogrammi |
| `--device D` | `auto`, `cpu`, `mps` o `cuda` (default: `auto`) |

### Tasti

| Tasto | Azione |
|---|---|
| `q` / `Esc` | esce |
| `s` | salva uno screenshot annotato |
| `+` / `-` | alza o abbassa la soglia di confidenza |

### Esempi

```bash
# Sorveglia le persone e registra ogni comparsa
python main.py --watch person

# Solo persone e cani, con confidenza più alta
python main.py --classes "person,dog" --conf 0.6

# Riconoscimento con ID di tracking su un video registrato
python main.py --video clip.mp4 --track
```

Gli eventi della sentinella finiscono in coda a `sentinel_log.txt`:

```
2026-08-03 15:38:01 | person detected (x3) | captures/sentinel_person_20260803_153801_009.jpg
```

## Roadmap

- [ ] Interfaccia web con Streamlit
- [ ] Notifica Telegram quando scatta la modalità sentinella
- [ ] Conteggio persone che attraversano una linea (stile negozi)
- [ ] Addestramento su oggetti personalizzati

## Licenza

MIT
