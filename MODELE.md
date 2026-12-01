# MODELE.md : choix d'implémentation de TEANet

Ce document consigne **comment** le modèle de Zhang et al. (2022), *Transformer-based attention
network for stock movement prediction* (TEANet), est implémenté dans ce dépôt. Il distingue trois
cas, chacun marqué dans les tableaux :
- 📄 **Article** : ce que l'article fixe ;
- ❓ **Non précisé** : ce que l'article laisse ouvert, et ce que nous avons choisi ;
- 🔁 **Adaptation** : là où nos données nous obligent à nous écarter du protocole.

Le code se trouve dans `src/teanews/` : `splits.py`, `evaluation.py`, `baselines.py` et
`teanet/{vocab,data,model,train}.py`.

Cette étape réplique **le modèle de l'article**. L'extension demandée par le cours (changer un
choix de modélisation) viendra plus tard ; les candidats sont listés dans `RESEARCH_PROCESS.md` §7.

---

## 1. Échantillons et découpage train / validation / test

| | Choix | Source |
|---|---|---|
| Échantillon | Un couple (action, jour cible *td*). Entrées : les 5 slots *td−5 … td−1*. Cible : le mouvement du jour *td* (clôture *td−1* → clôture *td*). | 📄 fenêtre de 5 jours ; 🔁 5 **séances**, pas 5 jours calendaires (voir §1.1) |
| Étiquette | 1 si rendement > +0,55 %, 0 si ≤ −0,50 %, sinon l'échantillon est écarté de l'entraînement et des métriques de classification. | 📄 §5.4 |
| Validité | Les 5 jours de la fenêtre doivent avoir des prix. Le jour cible doit avoir un rendement. Aucune séance de la fenêtre ne doit tomber dans le trou du fil (octobre 2026, `gap_in_lag`). | ❓ |
| Échantillons sans texte | **Conservés** (13 % des échantillons étiquetés) : le jour concerné reçoit un vecteur texte nul. Les métriques sont aussi données séparément avec et sans texte. | ❓ L'article dit seulement que la qualité baisse sans texte la veille. |
| Découpage | **Chronologique** : train du 2016-01-01 au 2022-12-31, validation sur 2023, test du 2024-01-01 au 2026-11-13. | 📄 découpage temporel ; 🔁 nos dates |
| Embargo | Aucun. La cible est à un jour, et les fenêtres des premiers échantillons de validation ou de test contiennent de l'information passée, pas des étiquettes futures. | ❓ |

### 1.1 Jours calendaires et séances

L'article regroupe les tweets par jour calendaire, sur 5 jours calendaires (soit 3 à 5 séances).
Nous utilisons 5 **séances** et la règle du *slot* : un article appartient à la première séance dont
la clôture est strictement postérieure à sa publication (voir `align.py`).

Cette règle supprime une fuite d'information. 64 % des articles MT Newswires paraissent hors
séance ; 24 % paraissent après la clôture du jour même dont on prédit le mouvement.

### 1.2 Deux populations

`splits.sample_index` renvoie **tous** les échantillons valides, avec un indicateur `labelled` :
- **classification** (exactitude, MCC) : uniquement les échantillons étiquetés, comme dans l'article ;
- **simulation de trading** : tous les échantillons. Savoir à l'avance qu'un mouvement sortira de la
  bande ±0,5 % reviendrait à regarder le futur.

---

## 2. Mesure de performance (`evaluation.py`)

Tous les modèles passent par le **même** protocole : une table `[ticker, date, p_up]` évaluée sur
les mêmes échantillons.

| Mesure | Population | Rôle |
|---|---|---|
| **Exactitude** et **MCC** | Échantillons étiquetés | 📄 Métriques de l'article ; la MCC est la principale (insensible au déséquilibre de classes). |
| IC à 95 % de l'exactitude et de la MCC | Idem | ❓ Bootstrap **par date** (1 000 tirages) : les actions d'un même jour sont corrélées, donc les échantillons ne sont pas indépendants. |
| Exactitude équilibrée, AUC, log-loss, part prédite « hausse » | Idem | ❓ Diagnostic : un modèle qui prédit toujours « hausse » a une exactitude de 51,6 % et une MCC nulle. |
| Ventilations par année et par présence de texte | Idem | ❓ Stabilité dans le temps, apport du texte. |
| Exactitude directionnelle sur **tous** les jours | Tous les échantillons | ❓ Signe du rendement, sans le filtre ±0,5 %. |
| **Simulation de trading** | Tous les échantillons | 📄 §5.6, règle de Ding et al. (2020). Prédiction « hausse » : achat à l'ouverture, revente à +2 % si le plus haut l'atteint, sinon à la clôture. Prédiction « baisse » : vente à découvert à l'ouverture, rachat à −1 % si le plus bas l'atteint, sinon à la clôture. Pondération égale entre actions, sans frais. Sorties : rendement et volatilité annualisés, Sharpe, rendement cumulé, drawdown maximal, taux de réussite. |
| Référence de trading « toujours acheteur » | Tous les échantillons | ❓ La même règle avec une prédiction toujours « hausse ». |

Limites de la simulation, à rappeler dans le rapport :
- **Ordre intrajournalier** : avec des barres quotidiennes, on ignore si le plus haut précède le
  plus bas. La prise de profit est supposée exécutée dès que la fourchette du jour l'atteint, ce
  qui est **optimiste**.
- **Coûts** : aucun frais ni coût d'emprunt de titres.
- **Rendements** : prix ajustés des splits, sans dividendes.

**Plusieurs graines.** Chaque modèle neuronal est entraîné avec 3 graines. On rapporte la moyenne
et l'écart-type ; l'article ne donne qu'un chiffre par modèle.

**Références.**
- `majority` : probabilité constante, égale à la part de hausses du train. MCC = 0, c'est le
  plancher.
- `logistic_price` : régression logistique sur les 15 variables de prix de la fenêtre. Elle joue
  le rôle de l'ARIMA de l'article, qui n'utilise que les prix.

Les ablations de l'article sont prévues par des options de `scripts/train_teanet.py` :
- `--no-text` : TEANet (W/O text) ;
- `--no-price` : TEANet (W/O price).

**Contrôle de cohérence (diagnostic, avec anticipation volontaire).**
`--sanity-same-day-text` donne à chaque position les news du slot de la séance **dont elle
prédit le mouvement**, et non celles de la veille. Ce n'est pas un modèle, car il regarde le futur.
Il vérifie seulement que la chaîne de traitement du texte sait extraire un signal : l'EDA montre
que la tonalité des titres du jour est fortement liée au mouvement du jour.

Si TEANet est proche du hasard mais que ce contrôle donne de bons scores, c'est la tâche qui est
difficile, pas l'implémentation qui est défaillante. Ces runs sont nommés `SANITY_*` et rapportés
à part, dans `reports/models/sanity/`.

---

## 3. Architecture (`teanet/model.py`)

| Bloc | Implémentation | Source |
|---|---|---|
| Texte d'un message | **Titre** du communiqué MT Newswires. Option `headline_lead` : titre + 600 premiers caractères du corps. | 🔁 tweets → titres de dépêches (médiane de 12 mots) |
| Tokenisation | Minuscules ; mots, nombres et `$ % &`. Le ticker de l'action cible est remplacé par le jeton `<tgt>` (un ticker d'une lettre seulement dans les formes `(F)` ou `:F`). | 📄 « la position du symbole est marquée » ; ❓ procédé exact |
| Plafonds | 40 mots par message et 30 messages par jour : les plus récents avant la clôture. | 📄 (40, 30). Ces plafonds ne jouent presque jamais ici : 0,1 % des jours ont plus de 30 messages. |
| Plongements | **GloVe 6B en 50 dimensions, gelés.** `<unk>` et `<tgt>` sont appris. Source : miroir Hugging Face `stanfordnlp/glove`, car nlp.stanford.edu est inaccessible depuis la plateforme. | 📄 GloVe-50 ; ❓ gelé ou non (option `train_embeddings`) |
| Encodeur Transformer | 1 couche, d_model = 50, **5 têtes**, d_k = d_v = 10, FFN 50→200→50 (ReLU), résidus + LayerNorm (post-norm), dropout 0,1. **Pas d'encodage positionnel.** | 📄 h = 5, d_k = d_v = 10, d_model = 50, pas d'encodage positionnel ; ❓ nombre de couches, taille du FFN, dropout |
| Vecteur d'un message | **Moyenne masquée** des sorties de l'encodeur sur les mots. | ❓ L'article ne dit pas comment on passe des mots au message. |
| Attention sur les messages (éq. 8-9) | `u = softmax(w_uᵀ tanh(W_m M))`, `c = M uᵀ`, masquée sur les jours sans message : c = 0. | 📄. Les dimensions de w_u et W_m sont interverties dans l'article ; nous prenons la forme additive standard. |
| Prix (éq. 10-11) | `p_a = [close, high, low]_t / close_{t-1} − 1`, ajustés des splits. | 📄 ; 🔁 sans dividendes |
| Fusion (éq. 12) | `x_t = [c_t, p_a,t]`, de dimension 53. | 📄 |
| LSTM (éq. 13-18) | 1 couche, état caché de 100. | ❓ taille (celle de StockNet) |
| Représentation du jour (éq. 19) | `d_t = tanh(W_d [x_t, h_t] + b_d)`, de dimension 100. | 📄 ; ❓ dimension |
| Attention temporelle (éq. 20-22) | Score d'information `v'_i = w_iᵀ tanh(W_{d,i} D)`. Score de dépendance `v'_m = d_Tᵀ tanh(W_{d,m} D)`. Puis `v = softmax(v'_i ⊙ v'_m)` sur les T−1 jours auxiliaires. | 📄 |
| Sorties (éq. 23-24) | Jours auxiliaires : `z_t = softmax(W_y d_t + b_y)`, pour t < T. Jour cible : `z_T = softmax(W_T [Z vᵀ, d_T] + b_T)`. | 📄 |

**Alignement de la séquence.** T = 5 positions. La position t prédit le mouvement de la séance
*td − T + t* à partir de l'information de la séance précédente (slot de news et prix). La position
T est la cible. Les positions 1 à 4 sont les « jours auxiliaires » de l'article, dont les mouvements
sont déjà connus au moment de la prédiction.

---

## 4. Fonction de perte et entraînement (`teanet/train.py`)

| | Choix | Source |
|---|---|---|
| Perte | `CE(z_T, y_T) + α · Σ_{t<T} v_t · CE(z_t, y_t)`, avec **α = 0,5**. Les jours auxiliaires sans étiquette (bande morte) sont masqués. | ❓ L'article ne donne pas la perte. Il cite la stratégie auxiliaire « objective-level » de StockNet (Xu & Cohen, 2018), dont c'est la forme discriminante ; α = 0,5 est la valeur de StockNet. |
| Lot | 32 échantillons mélangés (toutes actions confondues). | 📄 |
| Optimiseur | Adam, taux initial 1e-3, décroissance exponentielle 0,96 tous les 100 pas (continue, comme `tf.train.exponential_decay`). | 📄 |
| Durée | 8 époques au plus. On garde les poids de la **meilleure MCC de validation** ; arrêt après 3 époques sans gain. | ❓ L'article ne donne ni le nombre d'époques ni le critère d'arrêt. |
| Écrêtage du gradient | Norme 5. | ❓ Précaution de stabilité pour le LSTM, absente de l'article. |
| Seuil de décision | p_up > 0,5. | ❓ |
| Matériel | CPU de la plateforme MaQI (torch 2.14 CPU), 8 fils. | 🔁 L'article utilisait TensorFlow 1.14. |

Note sur le taux d'apprentissage. Notre jeu d'entraînement compte environ 120 000 échantillons
(3 800 pas par époque), contre 26 600 cibles en tout pour le jeu 1 de l'article. Le taux est donc
divisé par environ 5 à chaque époque, et l'apprentissage se fait surtout sur les 2 ou 3 premières
époques. Nous gardons le réglage de l'article ; c'est un levier possible pour l'extension.

---

## 5. Reproductibilité et sorties

- Graines : Python, NumPy et torch sont fixés par `--seeds`. L'ordre des lots dépend de la graine.
- Poids : `models/<nom>__seed<k>.pt`, sur la plateforme (non versionnés, copiés au besoin).
- Courbes d'entraînement et configuration : `reports/models/<nom>__seed<k>_training.json`.
- Prédictions : `~/.cache/teanet/predictions/` sur la plateforme.
- Comparaison : `reports/models/comparison_<split>.md` et `metrics_<split>.json`.

Commandes, sur la plateforme, dans `~/maqi-teanet` :
```bash
python scripts/make_splits.py            # échantillons, découpage, vocabulaire GloVe
python scripts/run_baselines.py          # références
python scripts/train_teanet.py --seeds 0 1 2
python scripts/evaluate_models.py        # tableau comparatif (test)
python scripts/evaluate_models.py --split validation
```

## 6. Écarts assumés, à discuter dans le rapport

1. **Texte** : des dépêches professionnelles et non des tweets d'investisseurs, donc un registre
   factuel plutôt que des opinions. C'est le changement de jeu de données exigé par le cours.
2. **Fenêtre** : 5 séances, alignées sur les clôtures, au lieu de 5 jours calendaires (§1.1).
3. **Prix** : ajustés des splits, sans dividendes.
4. **Univers** : 100 actions et ADR américains, 2016–2026, environ 7 fois plus d'échantillons que
   le jeu 1 de l'article.
5. Les **points non précisés** de l'article (perte, époques, pooling, tailles cachées) sont fixés
   par les conventions de StockNet, le modèle dont TEANet dérive. Ils sont regroupés dans
   `TrainConfig` pour pouvoir les faire varier.

---

## 7. Premiers résultats et diagnostic (2026-12-01)

Configuration de l'article, 3 graines, sur le jeu de test (2024 → novembre 2026) :
- **exactitude 51,21 ± 0,28 %** ;
- **MCC 0,006 ± 0,003**, dont l'intervalle de confiance contient 0 ;
- AUC 0,503 ;
- trading équivalent à « toujours acheteur ».

C'est le niveau de la classe majoritaire (51,53 %, MCC 0) et de la régression logistique sur les
prix (MCC 0,003). L'article rapporte 65,16 % et une MCC de 0,364 sur StockNet.

Diagnostic :
- **Sous-apprentissage.** Le modèle s'ajuste à peine au train : la perte passe de 0,943 à 0,934,
  avec une MCC de 0,02 sur le train. Le taux d'apprentissage de l'article (×0,96 tous les 100 pas)
  est divisé par environ 5 à chaque époque sur nos 3 800 pas par époque ; il passe sous 1e-5 après
  3 époques.
- **Contrôle avec anticipation.** Avec les titres du jour même, la MCC de test vaut
  0,041 [0,029 ; 0,054]. La chaîne de traitement du texte capte donc un signal quand il existe, à
  un niveau comparable à celui d'un simple lexique (MCC 0,040 en validation).
- **Diagnostic du taux d'apprentissage.** `--decay-steps 600` reproduit la décroissance **par
  époque** de l'article (environ 625 pas par époque chez eux). Résultats sur le test :
  - avec anticipation, il améliore nettement l'apprentissage : MCC 0,041 → 0,059, AUC 0,529 → 0,544 ;
  - sur la vraie tâche du lendemain, TEANet s'ajuste mieux au train (perte 0,891) mais ne
    généralise pas : MCC de test −0,008 [−0,018 ; 0,002], AUC 0,493.
- **Conclusion.** Le résultat proche du hasard n'est pas un défaut d'implémentation. Le sens du
  mouvement du lendemain n'est pas prévisible, à ce niveau, à partir des titres MT Newswires et des
  prix passés. La configuration de l'article reste notre référence « même modèle » ; le réglage
  `decay600` est conservé comme diagnostic.

---

## 8. Jeux de données externes : BigData22 et ACL18 (StockNet)

**But.** Vérifier si des données de **tweets**, du même type que celles de l'article, permettent
de meilleurs résultats que les dépêches MT Newswires, avec exactement le même modèle et le même
protocole d'évaluation.

**Source.** `data.zip` du dépôt public des auteurs de SLOT (Soun et al., IEEE BigData 2022) :
`https://github.com/deeptrade-public/slot`, 71 Mo, empreinte SHA-256 vérifiée au téléchargement.
L'archive contient trois jeux au même format :
- `bigdata22` : 50 actions, 2019-07-05 → 2020-06-30 ;
- `acl18` : StockNet, soit **le jeu 1 de l'article TEANet** ;
- `cikm18` : enregistré, mais pas encore utilisé.

Ce sont des données publiques, hors licence MaQI, mais elles restent hors de git : elles vivent
dans le cache de la plateforme, `~/.cache/teanet/external/`.

**Intégration modulaire** (`src/teanews/external/stocknet_format.py`). Le jeu est converti dans
les mêmes tables que la chaîne MT Newswires (`calendar`, `messages`, `panel`, plus `ohlc`). Ensuite,
`splits`, `teanet/data`, le modèle, les références et `evaluation` sont réutilisés tels quels. Le
jeu se choisit avec `--dataset {mtn,bigdata22,acl18,cikm18}` dans les quatre scripts ; `mtn` reste
la valeur par défaut, avec des chemins inchangés.

Faits vérifiés sur les fichiers :
- `label[d]` est le mouvement du jour d (clôture d−1 → clôture d), avec les seuils +0,55 % et
  −0,5 % : 100 % de concordance quand on le recalcule ;
- `n_adj_close[d] = 100·(P_d / P_{d−1} − 1)`, où P est la clôture ajustée ;
- `c_open`, `c_high` et `c_low` sont relatifs à la clôture du jour.

Caractéristiques de prix de l'article : `p_a = [ret, (1+c_high)(1+ret)−1, (1+c_low)(1+ret)−1]`.
Le trading utilise l'OHLC ajusté reconstruit.

| | BigData22 | ACL18 (StockNet) |
|---|---|---|
| Actions | 50 | 87 |
| Séances | 260 | 514 |
| Tweets | 275 120 (article SLOT : 272 762) | 106 338 (StockNet : 106 271) |
| Découpage | train 2019-07-05 → 2020-03-31, validation avril 2020, test mai–juin 2020 (❓ notre choix : SLOT ne publie pas ses dates) | 📄 train → 2015-07-31, validation août–septembre 2015, test octobre–décembre 2015 (dates de l'article, tableau 1) |
| Échantillons étiquetés (train / validation / test) | 6 197 / 926 / 1 681 | 20 781 / 2 555 / 3 720 (article : 26 614 cibles au total ; nous en avons 27 056) |
| Avec texte dans la fenêtre | 92 % | 75–80 % |

**Datation des tweets** (🔁 les fichiers n'ont pas d'horodatage, seulement le jour) :
- `calendar` (par défaut) : la convention de StockNet, TEANet et SLOT. Un tweet daté d sert à toute
  cible postérieure à d. Cela introduit une légère anticipation : les tweets publiés après la
  clôture de td−1 servent à prédire le mouvement de td.
- `strict` : chaque tweet est traité comme publié après la clôture de son jour, donc aucune
  anticipation.

L'écart entre les deux règles mesure la part du résultat qui vient de cette anticipation.

**Entraînement.** Même configuration que pour MT Newswires (paramètres de l'article, perte
auxiliaire, 3 graines). Seule différence : au plus 15 époques et une patience de 5, car les jeux
sont petits et la validation est bruitée. Sur ces jeux, la décroissance de l'article (×0,96 tous
les 100 pas) correspond à peu près à celle de l'article par époque : 194 pas par époque sur
BigData22, 650 sur ACL18.

Les résultats sont dans `reports/models/<jeu>_<règle>/comparison_test.md` et dans
`RESEARCH_PROCESS.md`.

**Résultats (test, 3 graines).**
- **BigData22** : TEANet 50,2 % / MCC 0,001 (règle `calendar`) et 50,8 % / 0,008 (règle
  `strict`). Sans texte : 52,9 % / 0,039. Classe majoritaire : 52,9 %.
- **ACL18 (StockNet, jeu 1 de l'article)** : TEANet 50,7 % / 0,016, contre **65,16 % / 0,364**
  dans l'article. Sans texte : 50,1 % / −0,007, contre 59,99 % / 0,170 dans l'article.

Les données de type tweets ne font pas mieux que les dépêches. Le résultat de l'article sur son
propre jeu ne se reproduit pas avec notre implémentation, ce qui rejoint la reproduction de
StockNet par les auteurs de SLOT (53,6 % / −0,025).

---

## 9. Reproduction fidèle sur le jeu de l'article : StockNet original

**Consigne (2026-12-01).** Supposer que les résultats de l'article sont vrais, et reproduire sa
chaîne de traitement sur **son propre jeu de données**. Soigner le jeu de test, et utiliser l'EDA
pour savoir avant l'entraînement si le résultat est atteignable.

**Données.** La publication originale de StockNet (`github.com/yumoxu/stocknet-dataset`, MIT,
94 Mo, empreinte SHA-256 vérifiée), et non la copie re-conditionnée par SLOT. Elle contient les
tweets prétokenisés **avec horodatage** (`created_at`), les prix bruts Yahoo et les prix
prétraités par StockNet. Module : `src/teanews/external/stocknet_original.py`, appelé avec
`--dataset stocknet`.

**Construction des échantillons** : portage ligne à ligne de `DataPipe.py` (code officiel de
StockNet), dont TEANet reprend la stratégie auxiliaire et les plafonds.

| Élément | StockNet `DataPipe` / TEANet | Avant (§8) |
|---|---|---|
| Fenêtre | séances de [td−4, td] en jours calendaires, donc **T = 2 à 5** (le plus souvent 3) | 5 séances fixes |
| Tweets | fichiers datés td−5 … td−1 ; un fichier daté d sert à la première séance > d | idem |
| Prix d'une position | ceux de la séance précédente | idem |
| Étiquettes auxiliaires | **signe** du mouvement | seuils, bande morte masquée |
| Messages par jour | les **30 premiers** (fichiers les plus anciens d'abord) | les 30 plus récents |
| Vecteur d'un message | sortie de l'encodeur **à la position du symbole** de l'action (`ss_index`) | moyenne |
| Plongements | **GloVe Twitter 27B-50d** (choix de StockNet), couverture 92,2 % | GloVe 6B |
| Dropout en entrée | 0,3 (StockNet) | 0 |
| Époques | **15** (StockNet `n_epochs`), meilleure époque en validation | 8 |
| Filtre « tweets chaque jour » | option : le code de StockNet l'applique, mais TEANet ne l'applique pas (voir ci-dessous) | – |

**Le jeu d'échantillons est exactement celui de l'article :**
- **20 339 / 2 555 / 3 720 échantillons étiquetés**, soit les nombres publiés par StockNet ;
- **26 614 cibles au total**, soit le nombre de TEANet ;
- des classes à **50,22 % / 49,78 %**, soit la répartition de TEANet.

TEANet utilise donc *tous* les échantillons étiquetés, sans le filtre « tweets chaque jour » du code
de StockNet. Ce filtre ne garderait que 5 321 / 706 / 1 074 échantillons.

**Caractéristiques de prix** (`--tweet-rule` porte ici le jeu de caractéristiques) :
- `paper` : l'éq. (10-11) calculée de façon cohérente ;
- `stocknet` : les colonnes du fichier prétraité que lit `DataPipe`, `[haut, bas, Δclôture en $]`,
  où haut et bas mélangent prix bruts et prix ajustés. Elles ne corrèlent qu'à 0,08–0,28 avec
  l'éq. (11).

**Configurations entraînées** (3 graines chacune) :
- (a) protocole TEANet : `--dataset stocknet --tweet-rule paper --stocknet-protocol --all-samples` ;
- (b) la même chose avec les prix prétraités de StockNet (`--tweet-rule stocknet`) ;
- (c) le protocole du code de StockNet, avec le filtre « tweets chaque jour »
  (`--stocknet-protocol` sans `--all-samples`).

### 9.1 Ce que dit l'EDA avant l'entraînement (`reports/stocknet/eda.md`)

- **Horodatage.** 9,6 % des tweets d'un fichier daté d sont postés après la clôture de New York
  du jour d : c'est l'anticipation légère de la convention de StockNet. Aucun tweet n'est postérieur
  à la date de son fichier.
- **Régime du test.** La validation (août–septembre 2015) baisse de 8,6 %, avec 44,6 % de hausses.
  Le test (4ᵉ trimestre 2015) monte : en octobre 2015, 67 % des échantillons éligibles sont des
  hausses. Sur le sous-ensemble éligible du test, « toujours hausse » donne **57,6 %**, soit à peu
  près les 58,2 % publiés par StockNet. Sur les 3 720 échantillons, la classe majoritaire donne
  51,3 %.
- **Prévisibilité avec des modèles transparents** (échantillons éligibles, test) :
  - logistique sur les prix : 51,7 % / MCC 0,012 ;
  - TF-IDF sur les tweets de la veille : 46,6 % / −0,049 ;
  - TF-IDF + prix : 49,0 % / 0,003 ;
  - *même avec les tweets du jour même (anticipation) : 52,6 % / 0,023, AUC 0,51.*
- **Conclusion de l'EDA.** Aucun signal linéaire ne relie les tweets au mouvement, ni le lendemain
  ni le jour même. Pour atteindre 65 % (MCC 0,36), un réseau devrait extraire bien plus
  d'information qu'un sac de mots, sur 20 000 échantillons d'entraînement. Les données n'en
  montrent pas la trace.

### 9.2 Résultats (test : 3 720 échantillons, le jeu de test de TEANet ; 3 graines)

| Configuration | Exactitude | MCC | AUC | Sous-ensemble éligible (1,074) |
|---|---|---|---|---|
| Classe majoritaire | 51.29 % | 0 | 0.500 | 57.64 % |
| Régression logistique sur les prix | 49.46 % | −0.015 | – | 49.26 % |
| **(a) TEANet protocol, eq. (11) prices** | **51.95 ± 2.01 %** (53.4 / 49.1 / 53.4) | **0.035 ± 0.049** (0.069 / −0.035 / 0.070) | 0.525 / 0.498 / 0.528 | 55.09 % |
| (b) same, StockNet preprocessed prices | 50.56 ± 0.92 % | 0.003 ± 0.025 | – | 52.36 % |
| (c) StockNet code protocol (eligible training) | 50.15 ± 0.85 % | 0.009 ± 0.036 | – | 48.85 % |
| *Diagnostic: best of 15 epochs chosen ON TEST (seed 0)* | *53.39 %* | *0.069* | | |
| *TEANet paper* | *65.16 %* | *0.364* | | |
| *StockNet paper / SLOT's re-run of StockNet* | *58.23 % / 53.60 %* | *0.081 / −0.025* | | |

**Lecture.**
- Les configurations fidèles sont proches du hasard. La meilleure, (a), atteint 53,4 % / MCC 0,07
  sur 2 graines sur 3.
- Même en choisissant l'époque sur le test, on n'atteint pas 65 % : le maximum est 53,4 %.
- L'EDA le laissait prévoir : aucun signal transparent, même avec les tweets du jour même.
- Les 65,16 % de l'article ne se reproduisent pas sur ses propres données, avec ses propres
  échantillons. L'écart doit venir d'un élément que l'article ne décrit pas (protocole d'évaluation,
  sélection, alignement, détail du modèle).
