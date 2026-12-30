# Air Strings

Corde virtuali da creare e suonare con le mani davanti alla webcam.

## Installazione (Windows 11, PowerShell, Python 3.12)

    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python air_strings.py

Al primo avvio viene scaricato il modello di MediaPipe (serve internet).
Se si apre la webcam sbagliata: aggiungi `--camera 1`.

## Comandi

- Pizzica (pollice + indice) con entrambe le mani, allontanale e rilascia: nasce una corda (max 6).
- Attraversa la corda con l'indice: suona. Più è corta, più è acuta.
- Pugno per 1 secondo oppure tasto C: cancella tutto.
- Q o Esc: esci.
