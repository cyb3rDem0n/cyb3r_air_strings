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
- Pizzica con una mano sola e disegna un anello chiuso: tondo = tamburo, schiacciato = piatto. Più è grande, più il suono è grave.
- Colpisci tamburo o piatto dall'alto con l'indice.
- Tasto Z: annulla l'ultimo oggetto creato.
- Tromba: pollice alla bocca e mignolo disteso. Piega indice, medio e anulare: nessuno=Do, indice=Re, medio=Mi, anulare=Fa, indice+medio=Sol, medio+anulare=La, indice+anulare=Si, tutti=Do alto. Allontana la mano per smettere.
- Pugno per 1 secondo oppure tasto C: cancella tutto.
- Q o Esc: esci.

## Modalità (tasti 1, 2, 3)

- 1: musica (corde, percussioni, tromba).
- 2: ragnatele. Chiudi la mano e riaprila: la ragnatela parte nella direzione delle dita. Massimo 5, poi la più vecchia cade.
- 3: pallone. Indice e medio verso il basso fanno le gambe: calcia la palla.
- C cancella o rimette al centro la palla nella modalità attiva.
