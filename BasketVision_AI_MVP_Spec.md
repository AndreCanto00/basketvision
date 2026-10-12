# BasketVision AI — Specifica tecnica eseguibile per coding agent

**Versione:** 1.0 · **Data:** 2026-10-12 · **Stato:** requisiti approvati; implementazione non avviata  
**Video di riferimento:** https://www.youtube.com/watch?v=lCuTuevhCvQ  
**Input operativo:** file MP4 fornito manualmente dall'utente in `data/raw/`. L'agente **non deve** scaricare il video da YouTube.  
**Ambiente:** MacBook Apple Silicon, 32 GB RAM; esecuzione locale e offline *dopo* l'eventuale acquisizione autorizzata dei pesi dei modelli.

## 0. Mandato e vincoli non negoziabili

Realizzare un **proof of concept riutilizzabile** che, partendo dalla registrazione di **questa specifica partita di basket**, identifichi i **canestri realizzati**, salvi eventi strutturati e generi **clip individuali** e un **montaggio di highlights**. Iniziare con tre segmenti di 2–5 minuti scelti manualmente dall'utente tramite Streamlit (uno facile, uno medio, uno difficile), quindi valutare l'estensione al filmato completo.

- **Esclusi:** OCR del tabellone/punteggio, dipendenze da scorekeeper, riconoscimento individuale dei giocatori, attribuzione dei punti, triple, percentuali di tiro, statistiche avanzate, SaaS, frontend prodotto, account, database e cloud.
- **Evidenze:** combinare geometria/traettoria della palla rispetto al ferro con segnali indiretti; questi ultimi **non possono da soli** essere descritti come prova certa del canestro.
- **Stati:** `made`, `missed`, `uncertain`; solo `made` che soddisfa i criteri espliciti entra negli highlights automatici. Gli `uncertain` producono clip separate per revisione; `missed` non entra negli highlights automatici.
- **Timestamp:** registrare sia release del tiro sia attraversamento del ferro quando visibili; usare `null` quando non osservati. Non inventare timestamp.
- **Clip:** `[event_time - 8 s, event_time + 4 s]` con clipping ai confini del sorgente. Se `rim_crossing_time` non è noto, usare un `anchor_time` motivato e dichiarato, non spacciarlo per attraversamento osservato. Unire intervalli sovrapposti nel **montaggio**, preservando ogni evento nel JSON e, quando disponibili, le clip individuali.
- **Export:** H.264/AAC in MP4, risoluzione originale ove fattibile, niente effetti; conservare audio originale se presente e legittimamente utilizzabile.
- **Qualità prima della velocità:** niente target real-time iniziale; tracciare comunque latency/throughput/memoria.
- **Training:** pretrained prima; valutazione misurata su dati annotati; **mai avviare fine-tuning senza approvazione esplicita**.
- **Autonomia agente:** eseguire **un solo task atomico alla volta**, produrre test, evidenze e resoconto; **fermarsi** fino ad approvazione dell'utente. Se test/esperimenti falliscono: documentare problemi, alternative, impatti; non procedere autonomamente.
- **Licenze:** per ogni dataset, repository, codice, modello e pesi registrare fonte, versione/revision, licenza del codice **e separatamente dei pesi**, eventuali termini d'uso commerciale; usare solo asset con permessi compatibili con ricerca e futuro uso commerciale. Se incerti, segnalare e richiedere approvazione prima dell'integrazione. Non assumere che una licenza open source sul codice copra i pesi.

## 1. Assunzioni da verificare, non fatti garantiti

Dagli screenshot allegati: campo indoor, inquadratura ampia/laterale, squadre visivamente distinguibili, pallone piccolo e soggetto a occlusione; la telecamera sembra seguire il gioco. **Non è stata verificata l'intera partita.** Le posizioni dei canestri potrebbero muoversi sullo schermo; un ROI fisso non è sufficiente senza verifiche. Il passaggio della palla sotto la regione del ferro **non è da solo prova infallibile** di canestro. Il dataset con tre segmenti è solo una prima verifica esplorativa: evitare conclusioni di generalizzazione o metriche commercialmente affidabili.

## 2. Deliverable accettati

1. CLI riproducibile per metadata, segmentazione, inferenza, benchmark ed export.
2. Streamlit locale per scelta segmenti, annotazione ground truth e revisione eventi incerti.
3. Pipeline modulare con detector palla, localizzatore ferro, tracking con gap handling, event fusion temporale.
4. Output `events.json`, `evaluation.json`, file di debug con overlay, clip evento, clip review e highlights MP4.
5. Benchmark dei modelli pretrained con fonti/licenze e fallimenti osservati.
6. Documentazione dei risultati, decisioni, limiti e istruzioni di riproduzione.

## 3. Stack e struttura repository

**Baseline:** Python 3.11+, `uv` + `pyproject.toml` + `uv.lock`, OpenCV, FFmpeg/ffprobe, PyTorch con MPS quando compatibile (fallback CPU documentato), Pytest, Streamlit, Pydantic e YAML. Ultralytics/YOLO e tracker specifici sono **candidati**, non dipendenze obbligatorie: verificare compatibilità MPS e licenze, inclusi pesi e uso commerciale, **prima** di adottarli. Evitare `torch.cuda` e assunzioni NVIDIA-only. Nessun Docker obbligatorio.

```text
basketvision/
├── README.md
├── ARCHITECTURE.md
├── DECISIONS.md
├── PROGRESS.md
├── pyproject.toml
├── uv.lock
├── .gitignore
├── configs/
│   ├── default.yaml
│   ├── camera_rois.yaml
│   └── models.yaml
├── docs/
│   ├── DATA_CONTRACTS.md
│   ├── EVALUATION.md
│   ├── MODEL_LICENSES.md
│   └── TASKS/
│       ├── 001-project-bootstrap.md
│       └── ...  (uno per task)
├── src/basketvision/
│   ├── cli.py
│   ├── config.py
│   ├── video/{io.py,metadata.py,sampling.py,segments.py}
│   ├── annotation/{schema.py,storage.py}
│   ├── models/{registry.py,base.py,adapters/}
│   ├── detection/{ball.py,hoop.py}
│   ├── tracking/{ball_tracks.py,hoop_tracks.py}
│   ├── events/{candidates.py,fusion.py,rules.py}
│   ├── evaluation/{matching.py,metrics.py}
│   ├── export/{clips.py,montage.py,debug.py}
│   └── utils/{logging.py,paths.py}
├── apps/annotation_app.py
├── tests/{unit,integration,real_video}/
├── data/{raw,segments,annotations}/      # gitignored: video e annotazioni sensibili
├── models/cache/                         # gitignored: pesi
└── artifacts/{runs,benchmarks,exports}/  # gitignored: outputs
```

La struttura è **target**, non autorizzazione a creare file vuoti preventivamente. Creare solo ciò che serve al task corrente. Tracciare eventuali modifiche architetturali in `DECISIONS.md`.

## 4. Contratti e semantica temporale

- Tutti i tempi interni sono **secondi relativi all'inizio dell'MP4 sorgente**, numeri `float` non negativi; `segment_start_sec` resta metadato e non cambia questa convenzione. Nel montaggio mantenere una tabella delle corrispondenze tra tempo originale e tempo esportato.
- `frame_index` è relativo al video sorgente quando noto. Se la frame rate è variabile, preferire PTS/tempo video reale e non ricavare i timestamp da `frame_index / nominal_fps`.
- Normalizzare coordinate bbox rispetto a frame originale **solo se dichiarato**: convenzione primaria pixel interi `[x1,y1,x2,y2]`, origine top-left, dimens. sorgente associate.
- Distinguere `detection_confidence`, `track_quality` ed `event_score`. Un event score euristico **non è probabilità calibrata**. Ogni soglia in YAML e registrata nel run.
- Ogni evento ha un ID stabile nel contesto del run e `source_video_id` derivato da hash/metadati; `run_id` separato. Conservare provenance del modello (ID, revisione, pesi/hash, configurazione).

### Esempio minimo `events.json` (valori illustrativi)

```json
{
  "schema_version": "1.0",
  "source_video": {"id": "sha256-prefix", "path": "data/raw/game.mp4", "duration_sec": 3600.0},
  "run": {"id": "run_001", "config_snapshot": "artifacts/runs/run_001/config.yaml"},
  "events": [
    {
      "id": "ev_0001",
      "status": "made",
      "shot_release_sec": 310.2,
      "rim_crossing_sec": 312.7,
      "anchor_sec": 312.7,
      "anchor_type": "observed_rim_crossing",
      "team_id": null,
      "player_id": null,
      "points": null,
      "event_score": 0.88,
      "score_is_calibrated_probability": false,
      "evidence": [
        {"kind": "ball_rim_trajectory", "start_sec": 311.9, "end_sec": 313.1,
         "frame_refs": ["frames/000123.jpg"], "ball_boxes_xyxy": [], "rim_boxes_xyxy": []}
      ],
      "provenance": [{"model_id": "candidate_ball_v1", "revision": "pinned-revision"}],
      "clip": {"start_sec": 304.7, "end_sec": 316.7},
      "review_reason": null
    }
  ]
}
```

`event_score` qui è **fittizio**, non un target né una calibrazione. JSON deve validare tramite schema Pydantic; `uncertain` richiede `review_reason` leggibile. Salvare anche candidati scartati per debugging, in un file distinto opzionale. Le evidenze devono essere riferimenti verificabili a frame/overlay/tracce realmente prodotti.

### `ground_truth.json`

Definire `segments` con ID, `start_sec`, `end_sec`, classe difficoltà (`easy|medium|hard`), note; `annotations` con `event_id`, `label` (`made|missed|uncertain`), `shot_release_sec?`, `rim_crossing_sec?`, `anchor_sec`, `annotator`, `notes`, `reviewed`. Annotare almeno tutti i `made` visibili e i tiri falliti nel segmento; segnalare scene non valutabili. Non inferire la classe da punteggio o scoreboard.

## 5. CLI richiesta (contratto progressivo)

I comandi qui sono *target*; ogni comando viene implementato **nel task di competenza**, non nel bootstrap. Sono esempi validi una volta completati i relativi task:

```bash
uv sync --locked
uv run pytest tests/unit -q
uv run basketvision video inspect data/raw/game.mp4 --out artifacts/runs/probe/
uv run basketvision video frames data/raw/game.mp4 --every-sec 30 --out artifacts/runs/frames/
uv run streamlit run apps/annotation_app.py
uv run basketvision video extract data/raw/game.mp4 --segments data/annotations/segments.json --out data/segments/
uv run basketvision models list
uv run basketvision models benchmark --config configs/models.yaml --segments data/annotations/segments.json --out artifacts/benchmarks/
uv run basketvision infer --config configs/default.yaml --segments data/annotations/segments.json --out artifacts/runs/run_001/
uv run basketvision evaluate --pred artifacts/runs/run_001/events.json --gt data/annotations/ground_truth.json --out artifacts/runs/run_001/evaluation.json
uv run basketvision export --events artifacts/runs/run_001/events.json --video data/raw/game.mp4 --out artifacts/exports/run_001/
```

Errori: file mancanti, codec non supportato, ROI invalida, segmenti sovrapposti, modello non autorizzato/licenza incerta e output già esistente devono dare messaggi chiari e exit non-zero; non sovrascrivere artefatti silenziosamente.

## 6. Roadmap e task atomici

Ogni task segue la stessa scheda: **dipendenze; input; implementazione minima; file interessati; CLI o API attesa; test; evidenza; Definition of Done; non-obiettivi; checkpoint**. Un task è completo solo con prove osservabili. Gli ID sono stabili; se un task si rivela troppo grande, proporre sotto-task `NNNa`, `NNNb` e richiedere approvazione.

### Milestone A — Base riproducibile e video

**TASK 001 — Bootstrap repository e ambiente**  
Dip.: nessuna. Implementare `uv`, packaging `src/`, entrypoint CLI con `--help`, `.gitignore`, logging basilare e documenti iniziali. File: `pyproject.toml`, `uv.lock`, `src/basketvision/cli.py`, `tests/unit/test_cli.py`, README/ARCHITECTURE/DECISIONS/PROGRESS. Test: `uv sync --locked`, `uv run basketvision --help`, `uv run pytest tests/unit -q`. DoD: installazione riproducibile, nessuna cartella pesante versionata. **Non implementare video analysis. STOP.**

**TASK 002 — Video inspect e validazione input**  
Dip.: 001; input MP4 in `data/raw/`. Implementare wrapper ffprobe, checksum, durata, pixel size, frame rate nominale, audio stream, codec, rotation, time base/PTS metadata quando disponibile. Output `video_report.json`. Test: fixture sintetica e input invalido; manual test reale. DoD: metadata reali registrati, no crash e nessuna deduzione su contenuto del video. **STOP.**

**TASK 003 — Frame sampler e contact sheet**  
Dip.: 002. Campionare a timestamp selezionati, preservando mapping PTS/originale; contact sheet con etichette temporali; output JPEG/JSON. Test frame count/boundaries, test VFR se fixture disponibile. DoD: frame controllabili visivamente nel segmento scelto. **STOP.**

**TASK 004 — Streamlit segment selector**  
Dip.: 002–003. UI di preview/scrubbing pratico, input start/end, tag easy/medium/hard, descrizione, salvataggio atomico `segments.json`, validazione range e assenza di intersezioni indesiderate. Non richiedere elaborazione di tutto il video a ogni interazione. Test funzioni di storage e schema; demo screenshot. DoD: utente può selezionare **tre** clip da 2–5 minuti (una per classe). **Checkpoint umano obbligatorio prima di 005.**

**TASK 005 — Segment extraction lossless-timestamp-aware**  
Dip.: 004. FFmpeg estrae segmenti; indicare se stream copy non garantisce taglio preciso ai keyframe e quando serve re-encode; conservare offset e risolvere conversione dei tempi locali in tempo sorgente. Test durata/offset ± tolleranza documentata; ascolto/check sample. DoD: segmenti utilizzabili e mapping verificato. **STOP.**

### Milestone B — Ground truth e baseline

**TASK 006 — Annotazione manuale ground truth**  
Dip.: 004–005. Ampliare Streamlit: timeline/seek, marcatori `made|missed|uncertain`, `shot_release`, `rim_crossing`, note, revisione, autosave affidabile, import/export JSON. UX: non assumere player frame-perfect; consentire affinamento con stepping e timestamp numerici. Test schema, roundtrip e validazione. DoD: utente può annotare ogni tiro in 3 segmenti; **il task resta in attesa finché l'utente non completa e approva le annotazioni**. **STOP.**

**TASK 007 — Inventario modelli e licenze**  
Dip.: 001, 003, 006. Ricerca documentata di modelli pretrained per palla e, se disponibili, canestro: fonte ufficiale, link, hash/revision, benchmark/ambito, dataset training dichiarato, codice/pesi/licenze e vincoli commerciali, supporto Mac MPS, uso CPU. Niente integrazione di asset non verificati. Output `docs/MODEL_LICENSES.md` + matrice candidati e decision record. DoD: shortlist motivata di massimo 2–3 candidati palla + opzione fallback; **approvazione utente su ogni candidato/licenza prima di download**. **STOP.**

**TASK 008 — Model registry, adapter e cache**  
Dip.: 007 approvato. Definire protocolli adapter (`predict(frame, roi?) -> detections`, metadati, timing), schema configs, cache, download solo HTTPS/fonti autorizzate con checksum/revision e consenso già acquisito; nessun download in import-time. Test adapter fake e invalid checksum. DoD: facile cambiare modello da YAML e rieseguire inference. **STOP.**

**TASK 009 — Benchmark ball detector**  
Dip.: 008, 006. Eseguire 2–3 candidati su frame/clip etichettati, con overlay bbox e tabella errori: falsi positivi, falsi negativi, difficoltà per scenario, latenza MPS/CPU. Se mancano annotazioni bbox palla, proporre un piccolo campione manuale di frame e **non inventare metriche detection**; in alternativa documentare valutazione qualitativa fino all'annotazione. DoD: benchmark riproducibile con esempi visivi e scelta raccomandata. Se insufficiente, STOP e proporre opzioni, senza training. **STOP.**

### Milestone C — Geometria, tracking e riconoscimento

**TASK 010 — Hoop ROI configurabile per scena**  
Dip.: 003–004. Streamlit per segnare ROI del ferro/canestro su frame chiave, salvare intervalli di validità con coordinate sorgente; gestire canestro a destra/sinistra e camera mobile. Un ROI può essere `not_visible`. Test bounds e serializzazione. DoD: ROI testate visivamente sui tre segmenti. **STOP.**

**TASK 011 — Hoop position propagation e verifica**  
Dip.: 010. Propagare posizioni tra keyframe con optical flow/tracker o matching; quando perde affidabilità: `unknown`, niente bbox presunta. Visualizzare overlay e drift; configurazione reinitialization. DoD: percorso ferro annotabile/revisionabile, errori esplicitati. **STOP.**

**TASK 012 — Ball tracking e gap handling**  
Dip.: 009, 011. Collegare detections nel tempo, prevedere traiettoria solo per gap limitati, penalità per salti implausibili, mantenere flags observed/interpolated; non generare prove visive fittizie. Output tracks + debug overlay. Test con sequenze sintetiche (crossing, missing frames, false positives), debug tre segmenti. DoD: tracce riesaminabili, occlusioni marcate, fallimenti documentati. **STOP.**

**TASK 013 — Candidate shot windows**  
Dip.: 012. Trovare finestre temporali attorno al ferro da geometria relativa palla-ferro e moto della palla; recall-oriented in questa fase, senza classificare come `made`. Deduplica temporale di candidati contigui. Output candidates.json. Test invarianti temporali e casi sintetici. DoD: confronto candidati vs ground truth; failure analysis. **STOP.**

**TASK 014 — Temporal classification rules v1**  
Dip.: 013. Implementare regole esplicite con criteri geometrici e temporali: avvicinamento dall'alto, interazione con la regione del ferro, evidenza di uscita coerente sotto il ferro, durata/continuità osservata. Segnali indiretti (reazioni/ritmo gioco) utilizzabili come corroborazione **solo se implementati e misurati**; non introdurre euristiche speculative. Classificare `made|missed|uncertain`, salvare evidenze e reason codes. Test sintetici per made/miss/occlusion. DoD: output con score euristico dichiarato, reason codes e video debug. **STOP.**

**TASK 015 — Event fusion, schema e deduplica**  
Dip.: 014. Unificare candidati e tracce, conservare `shot_release_sec`, `rim_crossing_sec`, `anchor_sec` disponibili, conformità allo schema, provenance, filtri temporali, ordinamento. Non assegnare squadre o punti; mantenere `null`. Test schema, doppio evento, overlap, missing timestamp, VFR. DoD: `events.json` validato e senza timestamp inventati. **STOP.**

### Milestone D — Valutazione e video

**TASK 016 — Metrics e matching**  
Dip.: 006, 015. Matching 1:1 tra predizioni `made` e GT `made` con tolleranza temporale **configurabile** (default sperimentale 3 s), senza doppio match; descrivere matching strategy e edge cases. Misurare TP/FP/FN, precision/recall/F1, errore temporale su matched events; per `missed/uncertain` fornire confusion summary solo dove GT è completa. Suddividere per easy/medium/hard e riportare n per segmento e falsi positivi/minuto. Zero-denominator = `null` + spiegazione, non 100%. DoD: JSON e Markdown valutazione, lista errori con timestamp. **Nessuna soglia di pass/fail prefissata: prima baseline. STOP per revisione dei risultati.**

**TASK 017 — Clip generator**  
Dip.: 015. Per ogni `made`, esportare clip ±8/4 sec; per `uncertain`, clip nella directory review; per `missed`, nessun export salvo debug opt-in. Clip bounds e collisions deterministic, FFmpeg process robusto, audio sync verificata. Distinguere clip individuali dai segmenti uniti per montaggio. Test clip ai confini, durate, file con/no audio. DoD: video riproducibili ed elenco manifest. **STOP.**

**TASK 018 — Montage generator**  
Dip.: 017. Unire intervalli sovrapposti di `made` nel montaggio, ordinarli cronologicamente, generare MP4 H.264 senza effetti; creare `montage_manifest.json` (source start/end, output start/end, IDs eventi coperti). Pista audio conservata quando esiste, gestione concatenazione affidabile e risoluzione originale se possibile. Non includere `uncertain`. Test overlap, no-made (output esplicitamente vuoto/non generato senza crash), durata. DoD: filmato riproducibile, assenza di duplicati inutili. **STOP.**

**TASK 019 — Debug visualizer e review UI**  
Dip.: 015–018. Video overlay con bbox/tracce osservate vs interpolate, ROI del ferro, label eventi e stato; Streamlit lista eventi con salto timestamp, clip incerte e possibilità di correzione **senza mutare silenziosamente predizioni originali** (salvare `reviewed_events.json` separato). Test I/O correzioni, evidenze screenshot/video. DoD: errori investigabili visivamente. **STOP.**

### Milestone E — Decisione MVP e partita completa

**TASK 020 — Report comparativo e decision gate**  
Dip.: 016–019. Consolidare benchmark, precision/recall, failure modes per tre segmenti, costi computazionali, licenze, esempi buoni/cattivi, backlog ordinato: (A) tuning regole, (B) ulteriore labeling, (C) nuovo pretrained, (D) video classifier, (E) fine-tuning. Proporre **una** direzione motivata e chiedere approvazione; nessun fine-tuning automatico. DoD: report decisionale con rischi e stime tecniche, non promessa di prodotto. **GATE UMANO OBBLIGATORIO.**

**TASK 021 — Elaborazione dell'intera partita**  
Dip.: 020 approvato; preprocessing a chunk con overlap almeno pari alla finestra temporale usata per inferenza, dedup cross-chunk e mapping sorgente coerente; checkpoint/resume e error handling. Confronto manuale campionato delle uscite, più annotazioni addizionali dove richieste. DoD: `events.json`, highlights e review clips del video intero + report. **STOP.**

**TASK 022 — Packaging della demo e handoff**  
Dip.: 021. Comando CLI end-to-end documentato, README installazione, riproduzione, limitazioni, output esempio senza caricare video protetto in Git, `PROGRESS.md` finale e task futuri. DoD: utente ripete il flusso da una checkout pulita avendo MP4 e pesi autorizzati; report licenze/asset. **STOP.**

**Opzionali solo dopo decisione dell'utente:** benchmark modello video su clip, pipeline classificatore temporale, labeling addizionale/fine-tuning, attribuzione squadre, statistiche, cloud/SaaS. **Non sono compresi nell'MVP approvato.**

## 7. Protocollo di evaluation (normativo)

1. Split iniziale = 3 segmenti diversi, **scelti dall'utente**. Documentare criteri easy/medium/hard; non trattare questi tre segmenti come test indipendente per generalizzazione.
2. GT annotata su tempo sorgente e revisionata. Il tool deve permettere `unknown/not-visible`; non forzare annotazioni arbitrarie.
3. Dopo selezione modello e soglie, mantenere traccia delle modifiche: se si effettua tuning sullo stesso segmento, **non definire quella valutazione una stima unbiased**. Per la conferma aggiungere clip mai usate per tuning.
4. Event matching 1:1 senza doppio conteggio, tolleranza configurable in YAML, report per segmento e aggregato. `uncertain` non conta come `made` positivo per l'highlight automatico; nelle metriche made è un FN quando corrisponde a GT-made e non c'è predizione made; riportare separatamente coverage in review.
5. Report contenente denominatori, numero di eventi reali, falsi positivi/minuto, errori di timestamp, casi con occlusione e frame di debug. Nessuna metrica se non supportata da GT.
6. Non fissare una soglia iniziale; dopo baseline proporre target ragionati in base a costi degli errori e uso previsto.

## 8. Strategia tecnica e fallback

**V1 primaria:** ROI ferro per scena → detector palla pretrained benchmarkato → tracking temporalmente coerente con gap corti → candidate windows → regole geometriche osservabili → eventi tri-state e review. `made` richiede combinazione di evidenze dirette sufficienti secondo soglie registrate; `uncertain` quando osservabilità non permette decisione affidabile.

| Fallimento osservato | Evidenza richiesta | Proposta da sottoporre all'utente |
|---|---|---|
| Palla troppo piccola / confusa | campioni FP/FN con bbox e scala pixel | test crop ROI, higher-res inference, differente pretrained, fine-tune solo approvato |
| Ferro fuori frame / drift | overlay ROI per keyframe e failure timestamps | reinizializzazione manuale, per-scene tracking, fallback `not_visible` |
| Occlusione sul ferro | traces observed/interpolated e clip | aumentare `uncertain`, classificatore temporale **come esperimento separato** |
| Duplicati ravvicinati | lista candidate/time windows | temporal NMS / event fusion con audit trail |
| Alta precision ma bassa recall | conteggi FN e momenti mancati | ottimizzare candidate proposal, campionamento, recall benchmark |
| Scarso trasferimento ad altre partite | test esterno su partita non usata | nuova milestone generalizzazione, non dichiarare SaaS ready |
| Licenza pesi incerta | fonte, testo licenza e terms | non usare asset; cercare alternativa compatibile |

## 9. Configurazione suggerita

```yaml
video:
  input_path: data/raw/game.mp4
  segment_manifest: data/annotations/segments.json
inference:
  device_priority: [mps, cpu]
  ball_detector_id: null  # da selezionare solo dopo task 007-009
  hoop_mode: manually_initialized_tracked
  max_ball_gap_frames: 4  # ipotesi iniziale da validare, non requisito fisso
  made_score_threshold: null  # non inventare threshold prima della baseline
  shot_candidate_min_separation_sec: 1.0  # sperimentale
export:
  pre_event_sec: 8.0
  post_event_sec: 4.0
  video_codec: libx264
  output_container: mp4
  include_uncertain_in_montage: false
evaluation:
  match_tolerance_sec: 3.0  # convenzione sperimentale esplicita
```

La configurazione non deve essere usata così com'è per inferenza finché il detector e le soglie obbligatorie non sono selezionati. Fail-fast sui parametri mancanti.

## 10. Standard per ogni task e rapporto dell'agente

Prima del lavoro leggere `README.md`, `ARCHITECTURE.md`, `DECISIONS.md`, `PROGRESS.md` e la scheda del task corrente. Non passare ai task successivi. Nessuna decisione non banale (nuovo framework, cambio architettura, asset/licenza, training, rete o servizi esterni) senza proposta e approvazione.

Alla fine produrre **sempre**:

```text
TASK <ID> — <titolo>
Stato: COMPLETED | BLOCKED | FAILED
File modificati:
Comandi eseguiti:
Risultati test (pass/fail/skip, con motivi):
Artefatti generati (percorsi esatti):
Evidenze reali (timestamp/frame/metriche; non inventare):
Problemi, incertezze e limiti:
Proposta task successivo (non eseguire):
Richiesta esplicita di approvazione:
```

Aggiornare `PROGRESS.md` e, se necessario, `DECISIONS.md`. Task incompleto se mancano test applicabili, evidenze verificabili o descrizione dell'errore. Evitare over-engineering, file segnaposto, download e training automatici. Non committare video, annotazioni originali, pesi, credenziali e artefatti ingombranti. Tracciare manifest leggeri/configuration snapshots quando non contengono dati sensibili.

## 11. Primo messaggio da inviare al coding agent

> Leggi integralmente `BasketVision_AI_MVP_Spec.md`. Questa è la specifica normativa del progetto. **Esegui solo TASK 001 — Bootstrap repository e ambiente**. Non creare o anticipare i file dei task successivi, non scaricare video o pesi, non cercare modelli. Usa Python + uv come definito. Al termine esegui i test, aggiorna README/ARCHITECTURE/DECISIONS/PROGRESS, fornisci il report nel formato della sezione 10 e **fermati chiedendo la mia approvazione** prima di qualsiasi altro task. Se qualcosa è ambiguo, riporta l'ipotesi e chiedi conferma invece di inventare un requisito.

## 12. Checklist di accettazione finale dell'MVP

- [ ] Repo clonabile/installabile con uv e lockfile; CLI/test operativi.
- [ ] MP4 locale ispezionato; 3 segmenti selezionati/annotati in Streamlit.
- [ ] Licenze di ogni peso/modello/codice/dataset adottato verificate e documentate.
- [ ] Benchmark pretrained riproducibili, overlay e decisioni di modello motivate.
- [ ] ROI ferro inizializzabile/propagabile; pallone tracciato con gap espliciti.
- [ ] Eventi `made/missed/uncertain` con timestamp reali/null e provenance.
- [ ] Metriche sui tre segmenti e report FP/FN senza sovrastimare le prestazioni.
- [ ] Clip `made`, clip review `uncertain`, highlights montati senza sovrapposizioni duplicate.
- [ ] Export MP4 H.264 controllato, JSON validato, manifest sorgente→montaggio.
- [ ] Report finale con limiti, prossime decisioni ed esito del gate umano.

**Criterio di successo del POC:** workflow end-to-end verificabile, con errori e limiti misurati sui video reali. Non implica ancora performance adatte al mercato né generalizzazione ad altre palestre.
