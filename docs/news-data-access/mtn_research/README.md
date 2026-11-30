# Que contiennent les révisions d'objectif de cours ? Ampleur, nouveauté et dérive, à partir du fil MT Newswires

Projet de recherche sur données alternatives. Source : dépêches MT Newswires (XML bruts : 2 archives + ~81 000 fichiers
`live/`), rapprochées des prix quotidiens Compustat. Aucun lien avec le mémoire sur le détroit d'Ormuz.

## Pré-spécification (fixée avant de regarder les résultats)
**Objet** : les dépêches du type « Courtier X relève l'objectif de cours de Y à 250 $ contre 230 $ ».
Ampleur de la révision = nouvel objectif / ancien objectif - 1, lue dans le titre ou, à défaut, dans une phrase du corps
qui parle d'objectif de cours. Garde-fous de lecture : niveaux > 0 et rapport nouveau/ancien dans [0,2 ; 5].

| | Hypothèse | Variable expliquée | Spécification |
|---|---|---|---|
| A | La réaction croît avec l'ampleur signée de la révision | CAR[0,+1] (pb) | `A1` linéaire ; `A2` pentes séparées hausse/baisse ; `A3` + potentiel implicite (nouvel objectif / prix de la veille - 1) |
| B | La réaction est plus forte si l'information est nouvelle, plus faible si d'autres révisions du même titre ont eu lieu dans les 7 jours | CAR[0,+1] | ampleur, nouveauté, foule, et leurs interactions avec l'ampleur |
| C | Pas de renversement ni de continuation | CAR[+2,+20] | ampleur |
| P | Placebo : pas d'anticipation | CAR[-5,-1] | ampleur |

- Contrôles : taille (log du volume monétaire retardé), rendement anormal cumulé des 20 séances précédentes, jour de
  résultats, nombre de révisions le même jour. **Effets fixes date**, erreurs groupées par date ; robustesse : groupées par
  titre, hors jours de résultats, une seule révision par jour.
- Rendement anormal = rendement - médiane transversale du jour. Séance de réaction : publié avant 16h (New York) ->
  même séance ; après 16h ou hors séance -> séance suivante.
- Nouveauté = 1 - cosinus maximal (TF-IDF, titre + 800 premiers caractères) avec les dépêches du même émetteur sur les
  30 jours précédents.
- Univers : ISIN US/CA, dépêche ciblant un seul émetteur. Aucune variante ajoutée après coup sans la signaler.
- Lecture des coefficients : régresseurs standardisés, donc « points de base de CAR pour 1 écart-type ». Pour `A2`,
  `rev_neg` est négatif : une pente positive signifie que les baisses plus fortes sont suivies de rendements plus négatifs.

## Lancer (dans votre environnement, accès Wasabi nécessaire)
```bash
pip install -r requirements.txt
python explore.py                       # 2-3 min : contrôle des formats. Collez-moi la sortie complète.
python run_pipeline.py --stages 1 --live-limit 3000 --no-archives   # test rapide sur 3 000 XML
python run_pipeline.py --stages 1       # complet (plusieurs heures, REPRENABLE : relancez si coupure)
python run_pipeline.py --stages 2       # texte + lecture des objectifs ; regardez la ligne « révisions chiffrées lues »
python run_pipeline.py --stages 3,4     # lien aux prix, puis résultats dans results/pt/
python run_pipeline.py --stages 4 --extra   # ajoute les analyses secondaires (attention, nouveauté, prédiction)
```
Variables : `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, éventuellement `WASABI_ENDPOINT`.
Prix : `mtn/prices.py` lit `maqi-sp-clean/schema=ohlcv-daily` et `reference/security_master.parquet` (CONVENTIONS.md).
Rendement = variation du prix ajusté des splits (close / adj_factor), sans dividendes. Alternative : `--prices-file`
avec `isin,cusip9,date,ret,prc,vol`.

## Points de contrôle (à lire avant d'interpréter quoi que ce soit)
1. Étape 2 : « révisions chiffrées lues » en % des titres qui mentionnent un objectif. Sous ~60 %, ouvrir
   `data/pt_unparsed_sample.txt`, me coller 20 lignes : j'ajuste les motifs.
2. Étape 3 : « ISIN appariés ». Sous 50 %, le lien aux prix est à revoir.
3. Étape 4 : moins de 200 événements -> pas de conclusion.
4. Fuseau de `ReleaseTime` (supposé New York) : vérifier sur quelques dépêches dont le corps indique l'heure.

## État de vérification
Code exécuté de bout en bout sur des données SIMULÉES (`python tests/run_synth.py`) : l'effet d'ampleur, l'interaction
avec la nouveauté et l'absence de dérive plantés sont retrouvés, ce qui valide la plomberie et non la science.
Non testé sur vos données : lecture S3 (`s3fs`), lecture pyarrow des deux tables de prix (le calcul de rendement est
testé), couverture du lien ISIN -> prix, formats réels de titres d'objectif (j'ai vu un seul titre réel).

## Limites à écrire dans l'article
Rendement sans dividendes ; pas de coûts de transaction ; fuseau supposé ; titres d'analystes lus par motifs et non
par modèle (erreurs de lecture possibles, taux de couverture rapporté) ; plusieurs révisions publiées le même jour
agrégées ; les révisions du même courtier sont corrélées dans le temps, d'où le contrôle de robustesse par titre.

## Formats réels des fichiers (constat sur le notebook d'exemple, à confirmer par `explore.py`)

| | `live/` | `archive/` |
|---|---|---|
| Fichier | `G<id>_0.xml`, un par dépêche | `archive.zip` → `AAAA/MM/AAAAMMJJ.zip` → `M<id>.xml` |
| `ReleaseTime`, `TransmissionID`, `RevisionID`, `Retract` | oui (attributs de `<Document>`) | non |
| `<ISIN>` | oui | non |
| `<Tickers>` | oui | oui (US : symbole simple, ex. `XOM`) |
| Heure | attribut `ReleaseTime` | ligne datée du corps : `11:13 PM EST, 02/01/2026 (MT Newswires) --` |

Conséquences gérées dans le code : identifiant d'archive = `<archive>:<nom du fichier>` ; heure d'archive lue dans la ligne datée
(EST/EDT = heure de New York ; autre fuseau : dépêche retirée, comptée dans les logs) ; recouvrement live/archive détecté sur
minute + titre + tickers (on garde le live) ; émetteur des archives retrouvé par une table ticker → ISIN apprise sur le live
(`stage2_features.attach_isin_from_tickers`).

**Limites à écrire dans le papier** : (1) un ticker jamais vu dans le live n'est pas résolu : les sociétés disparues avant la
période live manquent (biais de survie) ; piste : lier par (ticker, date) à la colonne `ticker` d'`ohlcv-daily` ; (2) les
dépêches multi-tickers des archives ne sont pas attribuées ; (3) l'heure des archives est à la minute.
Test : `python tests/test_archive.py`.
