# BasketVision AI — Estensione: squadre e giocatori (TASK 023–031)

**Versione:** 1.0 · **Data:** 2026-10-13 · **Stato:** piano proposto; nessun task avviato
**Base:** MVP completato fino a TASK 022 (`docs/history/PROGRESS.md`). Questa estensione si aggiunge a
[`docs/history/BasketVision_AI_MVP_Spec.md`](BasketVision_AI_MVP_Spec.md), che resta normativa per
tutto ciò che qui non è modificato (sezioni 0, 7, 10 in particolare).
**Origine:** richiesta dell'utente registrata in D027 ("successivamente voglio anche teams e
player"); approccio ispirato a [Roboflow — Identify basketball players](https://roboflow.com/blog/identify-basketball-players)
(RF-DETR → tracking → squadre con embedding + clustering → numeri di maglia → identità).

## 0. Mandato e vincoli

Per ogni evento di tiro già prodotto dalla pipeline, attribuire **la squadra del tiratore** e,
quando leggibile, **il suo numero di maglia**, con evidenze verificabili; altrimenti `null`.

- **Rimossi dall'elenco degli esclusi (§0 della spec MVP), solo per questa estensione:**
  riconoscimento della squadra e del numero di maglia del tiratore; conteggio dei canestri
  realizzati per squadra.
- **Restano esclusi:** punti (2/3), punteggio, OCR del tabellone, statistiche avanzate,
  riconoscimento facciale o biometrico, identità di persone oltre a numero + squadra + nome
  dal roster fornito dall'utente.
- **Nessun dato inventato:** squadra, numero e giocatore sono `null` se non osservati con
  evidenza; mai dedotti dal tabellone o da conoscenza esterna.
- **Training:** nessun fine-tuning (es. classificatore di numeri) senza approvazione
  esplicita; prima zero-shot / pretrained, misurati.
- **Asset:** ogni nuovo modello o libreria (tracker, SigLIP, OCR, VLM) va proposto con fonte,
  versione, licenza del codice **e separatamente dei pesi**, prima del download (spec §0, §10).
- **Offline:** dopo l'acquisizione autorizzata, tutto gira in locale; nessun frame inviato a
  servizi esterni.
- **Un task atomico alla volta**, report nel formato della spec §10, **STOP** fino ad
  approvazione. I task marcati **GATE** richiedono una decisione esplicita dell'utente.

## 1. Assunzioni da verificare (non fatti)

- La registrazione è uno screen recording 2204×1484 con il campo in
  `x 115–2089, y 109–1220`; i giocatori possono essere piccoli e i **numeri di maglia
  potrebbero non essere leggibili** a questa risoluzione. Va misurato (TASK 024) prima di
  investire nel riconoscimento dei numeri.
- Le due squadre sono assunte visivamente distinguibili per colore di maglia; arbitri presenti.
- Il detector basket v13 già in cache (D029) ha le classi `player`, `player-in-possession`,
  `player-jump-shot`, `player-layup-dunk`, `player-shot-block`, `referee`, `number`. La loro
  qualità su questo video non è misurata: in TASK 020A `player-jump-shot` è risultata
  inaffidabile come segnale di release.
- I 9 tiri annotati (4 segnati, 5 sbagliati) sono l'unica verità a terra: ogni metrica sarà un
  aneddoto, da dichiarare come tale.

## 2. Contratti (da formalizzare in TASK 023)

- **`data/annotations/roster.json`** (fornito dall'utente, gitignored): squadre con `team_id`,
  nome, descrizione dei colori di maglia; giocatori opzionali `{number, name}`.
- **`ground_truth.json` schema 1.1** (corretto da "1.2", D033): per ogni annotazione campi opzionali
  `shooter_team_id`, `shooter_jersey_number` (`null` = non osservabile), più un file separato
  di etichette dei crop per la valutazione delle squadre.
- **`events.json` schema 1.1:** per ogni evento oggetto `shooter` annullabile con
  `track_id`, `team_id`, `jersey_number`, `player_name`, `method`, punteggi euristici
  dichiarati (non probabilità), riferimenti ai frame di evidenza e provenance. Campi esistenti
  invariati; `team_id`/`player_id` di primo livello restano coerenti con `shooter`.
- **`player_tracks.json`:** tracce dei giocatori per frame (box, classe, track id, squadra
  stimata, letture del numero), con provenance come gli altri artefatti.
- `reviewed_events.json` resta il solo luogo per le correzioni umane (anche del tiratore).

## 3. Roadmap e task atomici

**TASK 023 — Contratti, roster e schema 1.1**
Dip.: 022. Proposta e implementazione degli schemi della §2 (Pydantic, retro-compatibili:
gli `events.json` 1.0 restano leggibili), `DATA_CONTRACTS.md`, decisione in `DECISIONS.md`
che estende formalmente lo scope (riferimento D027). Editor minimo del roster nell'app di
annotazione. Test di validazione e di compatibilità. DoD: schemi validati, vecchi file
caricabili, roster compilabile. **STOP.**

**TASK 024 — Sonda di fattibilità giocatori e numeri (senza etichette)**
Dip.: 023. Eseguire il detector v13 abilitando `player*`, `referee`, `number` su 1 fps
dell'intero video e su tutti i frame delle 9 finestre di tiro (riusare `ball detect`/registry,
nuova configurazione). Misurare: giocatori per frame, altezza dei box (px), quanti box
`number` e di che dimensione, confidenze, latenza. Produrre contact sheet di crop di
giocatori e di numeri. DoD: report con distribuzioni reali e giudizio motivato sulla
leggibilità dei numeri. **GATE:** l'utente sceglie l'ambito — solo squadra, oppure squadra +
numero.

**TASK 025 — Ground truth squadre e tiratori**
Dip.: 024. L'utente compila il roster; nell'app di annotazione, per ciascuno dei 9 tiri:
squadra del tiratore e numero (o `null`). Piccola app o pagina per etichettare ≈ 300 crop di
giocatori campionati (squadra A / B / arbitro / altro / non valutabile), con file separato e
gitignored. DoD: file validi e completi, revisione segnata come completa dall'utente. **STOP.**

**TASK 026 — Tracking dei giocatori**
Dip.: 024. Proporre il tracker con licenze: baseline ByteTrack (`supervision`, MIT) sulle
detection, con la compensazione del movimento di camera già esistente
(`tracking/camera_motion.py`); SAM2 (Apache-2.0) solo come alternativa motivata (lento,
supporto MPS da verificare). Output `player_tracks.json`, overlay, report label-free
(lunghezza tracce, frammentazione, frame con tracce sovrapposte). DoD: tracce stabili nelle 9
finestre di tiro verificate a vista dall'utente. **STOP.**

**TASK 027 — Classificazione delle squadre**
Dip.: 025, 026. Confrontare due metodi su crop centrali dei box (arbitri esclusi per classe
e/o cluster): (A) istogramma colore HSV + K-means a 2 cluster; (B) embedding SigLIP
(modello e licenza pesi da proporre prima del download) + UMAP a 3 dimensioni + K-means a 2
cluster. Voto di maggioranza per traccia; mappatura cluster → `team_id` tramite il roster o
conferma dell'utente. Valutare l'accuratezza sui crop etichettati in TASK 025. DoD: report
comparativo, errori tipici, costo. **GATE:** scelta del metodo.

**TASK 028 — Riconoscimento dei numeri di maglia** *(solo se approvato al gate di TASK 024)*
Dip.: 024, 026. Box `number` di v13 associati al giocatore con intersection-over-smaller
≥ 0.9 sul box (le maschere richiederebbero SAM2). Riconoscitori zero-shot da confrontare,
con licenze verificate: EasyOCR (già presente come dipendenza di `inference-models`; licenza
dei pesi da registrare) e SmolVLM2 (taglia, licenza e compatibilità MPS da verificare).
Conferma temporale: stesso numero letto in ≥ 3 campionamenti consecutivi della traccia;
opzionale vincolo ai numeri del roster. Un classificatore addestrato (es. ResNet) richiede
fine-tuning: **solo come proposta**, mai eseguito senza approvazione. DoD: accuratezza
misurata sui numeri annotati e su un campione di crop, casi illeggibili contati. **GATE.**

**TASK 029 — Attribuzione del tiratore**
Dip.: 026, 027 (e 028 se approvato). Per ogni evento, nella finestra prima che la palla salga
sopra il ferro: traccia giocatore più vicina alla palla osservata (palla dentro o sopra la
parte alta del box), con `player-in-possession` / `player-jump-shot` solo come segnali di
supporto. `null` se ambiguo (più giocatori vicini, palla persa). Evidenze: frame, distanze,
traccia scelta e alternative. DoD: squadra (e numero) corretti/errati/nulli sui 9 tiri, con
ogni errore spiegato. **STOP.**

**TASK 030 — Fusione, review e output**
Dip.: 029. `events.json` 1.1 con `shooter`; nuovi stadi in `basketvision run` (dopo
`03_ball_track`, numerazione riallineata) con resume come gli altri; l'app di revisione
mostra e permette di correggere il tiratore (in `reviewed_events.json`); conteggio dei
canestri realizzati per squadra nel report (non punti). Test end-to-end con detector finto
esteso. DoD: run completo riproducibile, README aggiornato. **STOP.**

**TASK 031 — Run sull'intero video, report e gate**
Dip.: 030. Run completo; valutazione squadra/numero del tiratore sui 9 tiri e accuratezza
squadre sui crop; esempi buoni e cattivi; costi. Backlog ordinato e una sola direzione
proposta. DoD: report decisionale. **GATE UMANO OBBLIGATORIO.**

## 3a. Revisione della roadmap (2026-10-14, D038)

Dopo TASK 026 (nessun tracker mantiene l'identità sotto canestro) l'utente ha scelto un
approccio per riconoscimento: identità = squadra + numero di maglia; il tracking produce
frammenti prudenti e ogni osservazione porta sia il `track_id` sia l'identità.

- **TASK 026** — chiuso come "frammenti": i tracker restano, non garantiscono l'identità.
- **TASK 028 (anticipato)** — lettura dei numeri: EasyOCR `english_g2` sui box `number`,
  misurato su ≈ 200 crop di numeri etichettati dall'utente; voto temporale lungo la traccia.
  **GATE:** se la lettura regge, si prosegue; altrimenti proposta di uno small VLM.
- **TASK 027 (rivisto)** — identità sul video intero: detection su tutti i frame, frammenti,
  squadra per colore, numero per voto, elenco dei giocatori dai primi 30 s confermato
  dall'utente, propagazione / taglio / ricucitura dei frammenti per identità; test sui
  2:25 successivi con ≈ 300 crop etichettati (squadra + numero). **GATE.**
- **TASK 029–031** — invariati (attribuzione del tiratore, fusione, run completo).

## 4. Backlog (fuori da questa estensione)

- Punti 2/3 tramite keypoint del campo (es. modello di rilevamento del campo da Roboflow
  Universe; licenza da verificare) e posizione dei piedi al rilascio.
- Fine-tuning del riconoscitore di numeri o del detector (richiede approvazione e dati
  etichettati).
- Re-identificazione robusta tra tagli e occlusioni lunghe; più partite e palestre.
- Ottimizzazione del leave-one-out del ferro (oggi ripropaga tutto il video per ogni
  keyframe, ≈ 27 min).

## 5. Rischi

- Numeri illeggibili alla risoluzione del video: l'estensione si riduce alla sola squadra
  (deciso al gate di TASK 024).
- Maglie di colori simili, arbitri, panchine e pubblico confondono il clustering.
- Il tiratore può essere occluso o fuori inquadratura al rilascio; meglio `null` che un'ipotesi.
- 9 tiri non permettono stime: i numeri restano aneddoti finché non si annotano altre partite.

## 6. Primo messaggio da inviare al nuovo coding agent

> Leggi `CLAUDE.md`, `docs/history/BasketVision_AI_MVP_Spec.md` e `docs/history/SPEC_EXTENSION_TEAMS_PLAYERS.md`,
> poi `README.md`, `ARCHITECTURE.md`, `DECISIONS.md`, `docs/history/PROGRESS.md`. L'MVP è completo fino a
> TASK 022. **Esegui solo TASK 023 — Contratti, roster e schema 1.1** dell'estensione.
> Non anticipare task successivi, non scaricare modelli o librerie nuove senza proporli con
> le licenze. Al termine esegui i test, aggiorna i documenti, fornisci il report nel formato
> della spec §10 e **fermati chiedendo la mia approvazione**. Comunica con me in italiano.
