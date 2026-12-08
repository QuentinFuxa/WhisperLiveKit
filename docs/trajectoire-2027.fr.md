# WhisperLiveKit : trajectoire 2027

Écrit le 31 décembre 2026, à partir de mesures faites sur ton MacBook M5. Les sept branches sont
en PR brouillon, rien n'est fusionné.

## En une phrase

WLK peut devenir **le moteur vocal local des agents** : on parle à son ordinateur, il connaît
les mots de la page affichée, il répond en une seconde, et il s'installe en une commande.
Les quatre sujets ci-dessous mènent là.

## 1. Vocabulaire dynamique : ça marche, et c'est gratuit

**La question était : où entre le contexte, et que faut-il recalculer quand il change ?**

| Famille | Où entre la liste | Coût d'un changement de page |
|---|---|---|
| Whisper | au début du prompt | rien de plus, mais le prompt est payé à chaque pas et limité à 224 tokens |
| Qwen3-ASR | avant l'audio | tout l'audio est relu : 0,4 s pour 200 libellés, 9,7 s pour 2 000 |
| Nemotron (transducteur) | au décodage | **0,1 ms pour 20 phrases, 3 ms pour 200** : aucun audio n'est réencodé |

J'ai donc construit la fonction sur Nemotron, en deux temps. Le décodeur favorise légèrement
les mots attendus. Puis, quand un mot écrit ressemble à un mot de la liste, le modèle compare
les deux sur l'audio déjà encodé et garde le meilleur.

| Enregistrements réels | Mots de la liste reconnus | Taux d'erreur global |
|---|---|---|
| Appels financiers, jeu de test officiel (772 extraits) | 47 % → **72 %** | 22,5 → 20,9 % |
| Instructions de computer use (351 tâches) | 65 % → **81 %** | 14,5 → 14,2 % |
| Les mêmes, avec 200 libellés macOS banals en plus | 65 % → 80 % | 14,5 → 14,5 % |
| Noms propres en français (137 phrases) | 69 % → **88 %** | 9,7 → 9,7 % |

Une liste périmée (celle de la page d'avant) ne fait pas de dégâts. Le client envoie
`{"type": "vocabulary", "phrases": [...]}` quand il veut, et `--vocabulary fichier.txt` donne une
liste fixe à toutes les sessions. Les mots encore corrigeables s'affichent tout de suite et sont
validés 0,25 s plus tard.

**Ce qui manque**
- Les chemins et noms de fichiers dictés (« slash home slash user ») : c'est du formatage, pas de
  la reconnaissance. C'est la première cause d'échec restante en computer use.
- Les libellés banals (« Ouvrir », « Modifier ») n'ont pas besoin d'aide : il faut envoyer ce qui
  est propre à la page.
- Une étude récente ([Talk2Agent](https://arxiv.org/abs/2609.38867)) rapporte que favoriser les mots
  de l'écran change peu le taux de réussite d'un agent. Je n'ai pas revérifié ce chiffre. Il faut donc
  mesurer la réussite des commandes, pas seulement les mots.
- Rien sur CUDA pour l'instant : c'est MLX seulement.

**Suite proposée :** l'extension Chrome du dépôt envoie les libellés de la page à chaque
navigation. C'est la démo qui montre l'idée en dix secondes.

## 2. Organisation du code

**Le vrai manque était un contrat écrit.** Neuf moteurs suivaient des règles jamais notées, et
ces règles les ont cassés. En les vérifiant avec de vrais modèles, j'ai trouvé trois bugs :

- `voxtral-mlx` s'effondrait dès **deux sessions simultanées**, alors que `wlk models` le recommande
  en premier sur Mac.
- Des mots étaient **collés après une pause** (« chilies,Sugar ») sur Voxtral, FunASR et Qwen vLLM. Sur
  six extraits avec Voxtral : 11 mots collés → 0, erreurs 11,3 → 8,7 %.
- Les modèles Nemotron repartaient de zéro à chaque micro-pause : 18,9 → 15,9 % en anglais une fois corrigé.

**Ajouter un moteur touche environ 18 fichiers**, dont 7 endroits dans `cli.py`. L'ordre que je propose :

| Étape | Gain | Risque | État |
|---|---|---|---|
| Contrat écrit et testé | un nouveau moteur sait quoi faire | nul | fait |
| Code mort retiré | 1 050 lignes | faible, transcriptions identiques | fait |
| Moteurs chargés à la demande | démarrage 3,0 → 0,6 s | faible, transcriptions identiques | fait |
| Une fiche par moteur (nom, langues, téléchargement) | environ 12 endroits à ne plus toucher | faible à moyen | à faire |
| Options générées depuis la configuration | environ 600 lignes | faible à moyen | à faire |
| Découper `cli.py` (2 092 lignes) | lisibilité | faible | à faire |
| `transcription_processor` (249 lignes) | lisibilité | **élevé**, à faire en dernier | à faire |

À ne pas faire : une classe mère commune à tous les moteurs. Elle a existé trois jours en août, puis a été supprimée.

## 3. Benchmark

L'ancien mesurait le temps de calcul, jamais ce que voit l'utilisateur. Le nouveau répond à deux
questions : les mots sont-ils justes, et combien de temps après avoir été dits s'affichent-ils pour
de bon ? Les temps de référence viennent d'un aligneur séparé, pas du modèle testé.

| Moteur (M5, FLEURS) | Erreurs en / fr, hors nombres | Affiché pour de bon | Validé | Mots réécrits |
|---|---|---|---|---|
| **Nemotron Unified, 1,12 s** | **5,9** / 7,9 % | 1,28 s | 1,28 s | 0 % |
| Nemotron Unified, 0,56 s | 6,3 / **7,7 %** | 0,99 s | 0,99 s | 0 % |
| Whisper small, LocalAgreement | 7,2 / 16,1 % | **0,53 s** | 1,14 s | 39 % |
| Qwen3-ASR 0.6B | 7,8 / 8,9 % | 1,40 s | 2,27 s | 3 % |
| Voxtral Mini 4B | 9,8 / 8,9 % | 1,27 s | 1,55 s | 0 % |
| Nemotron 3.5 | 10,0 / 9,1 % | 0,93 s | 0,93 s | 0 % |
| TinyASR | 10,4 / 10,4 % | 0,58 s | 1,87 s | 34 % |
| Whisper base, SimulStreaming | 13,7 / 34,0 % | 0,83 s | **0,83 s** | 0 % |

Limites : 30 extraits par langue de parole lue (12 en temps réel), un seul Mac. Un ou deux points d'écart ne
veulent rien dire. Il manque Whisper large, CUDA, et de la vraie conversation.

**Ce que j'en tire :** Unified devrait devenir le choix recommandé sur Mac pour les langues
européennes, à la place de Voxtral. Il est plus précis et prend environ 3 Go au lieu de 8.

## 4. Rust ou Python ?

**Non à une réécriture.** Les chiffres :

- Hors modèle, une session coûte 4,5 ms de CPU par seconde d'audio. **64 sessions simultanées
  occupent 29 % d'un seul cœur**, et la moitié environ est la détection de voix, déjà en code natif.
- Le modèle coûte 50 à 500 ms par seconde d'audio. C'est lui qui limite, et il tourne déjà en natif.
- Réécrire ferait perdre l'accès direct à MLX, NeMo, vLLM et Transformers, donc la raison d'être de WLK.

Ce qu'on reproche à Python ici est le démarrage et le poids. Ça se corrige sans changer de langage :
le démarrage est passé de 3,0 à 0,6 s. Il reste l'installation : 1,2 Go pour Nemotron, dont environ 360 Mo de
torch, qui ne sert plus à ce moteur.

**Quand rouvrir la question :** si tu veux embarquer le moteur dans une application sans Python. Dans ce
cas, un petit cœur natif pour un seul modèle suffit (TinyASR en est un, 1,1 Mo), pas une réécriture.

## Les branches, dans l'ordre où je les fusionnerais

| PR | Branche | Contenu |
|---|---|---|
| [592](https://github.com/QuentinFuxa/WhisperLiveKit/pull/592) | `fix/word-spacing` | les deux bugs de Voxtral et des mots collés |
| [593](https://github.com/QuentinFuxa/WhisperLiveKit/pull/593) | `perf/light-start` | démarrage à la demande (part de la précédente) |
| [597](https://github.com/QuentinFuxa/WhisperLiveKit/pull/597) | `chore/backend-contract` | contrat des moteurs (part de `fix/word-spacing`) |
| [594](https://github.com/QuentinFuxa/WhisperLiveKit/pull/594) | `chore/remove-dead-code` | code mort (à fusionner après les PR 587 et 588, qui modifient le décodeur retiré) |
| [595](https://github.com/QuentinFuxa/WhisperLiveKit/pull/595) | `feat/nemotron-unified` | Unified, et les pauses des modèles Nemotron |
| [596](https://github.com/QuentinFuxa/WhisperLiveKit/pull/596) | `feat/dynamic-vocabulary` | vocabulaire (part de la précédente) |
| [598](https://github.com/QuentinFuxa/WhisperLiveKit/pull/598) | `feat/live-benchmark` | benchmark et résultats (part de la PR 575) |

Tout est réuni dans `try/all-together` : 846 tests au vert, vrai serveur vérifié.

## Ce que je ferais en janvier

1. Fusionner ces branches et sortir une version : c'est la plus grosse amélioration sur Mac depuis longtemps.
2. La démo « parle à ton ordinateur », avec l'extension Chrome et le vocabulaire de la page.
3. Le formatage des commandes dictées (chemins, extensions, nombres).
4. Une fiche par moteur, puis torch en option.
5. Refaire le tableau sur un GPU NVIDIA et sur de la conversation.
