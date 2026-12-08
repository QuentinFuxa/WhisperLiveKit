# WhisperLiveKit : async, threads et processus

Lecture du code au 7 novembre 2026 : WLK `346b2ef` (première version au 17 septembre sur `b2baee9`, mise à jour après #445, #461 et #465), sous-module Qwen `8975258`. Analyse statique, sans benchmark de charge. Les détails Qwen décrivent le sous-module fourni ; le shim privilégie un paquet `qwen3_asr_causal` déjà installé.

**L’architecture repose sur un pipeline async par session, des modèles partagés par processus et du calcul déporté dans des threads.** La concurrence des connexions est distincte du parallélisme d’inférence, qui dépend du backend et de ses verrous.

**Orchestration async.** FastAPI/Uvicorn reçoit l’audio pendant qu’une tâche distincte renvoie les résultats. Chaque connexion crée son `AudioProcessor`, ses buffers, son état et ses files. `create_tasks()` lance les consommateurs ASR, diarisation et traduction lorsqu’ils sont activés, ainsi qu’un lecteur FFmpeg si nécessaire et un watchdog.

```mermaid
flowchart LR
    WS[WebSocket entrant] --> PCM[PCM direct ou FFmpeg]
    PCM --> VAC[VAC / segmentation]
    VAC --> QA[File ASR]
    VAC --> QD[File diarisation]
    QA --> ASR[ASR via to_thread]
    ASR --> QT[File traduction]
    QT --> MT[Traduction via to_thread]
    ASR --> S[État de session]
    QD --> D[Diarisation selon backend]
    D --> S
    MT --> S
    S --> OUT[Formatage et WebSocket sortant]
```

Les étapes se chevauchent : l’ASR peut traiter le fragment suivant pendant que la traduction travaille sur le précédent. Chaque consommateur reste séquentiel dans sa session, préservant l’ordre audio et l’état du décodeur. Le formateur vérifie les changements toutes les **50 ms** et n’émet que si nécessaire. Le watchdog inspecte les tâches toutes les **10 s** ; il journalise leur fin ou erreur, sans les relancer. [Pipeline](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/audio_processor.py:944)

**Threads et partage mémoire.** Les appels ASR `process_iter()`, les principales finalisations et les calculs de traduction passent par `await asyncio.to_thread(...)`. Ils utilisent l’exécuteur par défaut de la boucle, sans pool dimensionné par WLK ni thread dédié garanti par session. L’attente libère la boucle réseau ; le parallélisme de calcul dépend ensuite des bibliothèques natives, du GIL et du GPU.

`TranscriptionEngine` est un singleton protégé par `threading.Lock` : les poids sont mutualisés dans le processus. Les processeurs de session portent l’état évolutif. Les publications et lectures de l’état agrégé utilisent un `asyncio.Lock`, distinct des verrous d’inférence. [Moteur](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/core.py:38) · [Déport ASR](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/audio_processor.py:514) · [Traduction](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/translation_processor.py:24)

| Chemin | Mécanisme réellement utilisé |
|---|---|
| Whisper/LocalAgreement via `SessionASRProxy` | Verrou par ASR partagé autour de `transcribe()` ; sérialise les appels et protège les changements temporaires de langue. |
| SimulStreaming/AlignAtt | Poids partagés, décodeur et caches propres à la session (`DecoderState`, notamment KV). Aucun verrou global d’inférence appelé dans ce chemin. |
| Qwen3 streaming HF | `decode_lock` partagé pour les sections de calcul protégées. |
| Qwen3 vLLM **causal, `vllm-live`** | Un thread dédié héberge une seconde boucle asyncio et un `AsyncLLM` partagé. Une requête streaming par session ; pont via `run_coroutine_threadsafe`, file async d’entrée et `queue.Queue` de sortie. L’ordonnancement des requêtes est confié à vLLM. |
| Qwen3 vllm-metal | Un worker dédié exécute les opérations MLX via une `queue.Queue` ; les appels soumis sont sérialisés. |
| Voxtral HF | Un thread de génération par processeur de session, alimenté par `queue.Queue`, avec `threading.Event` de fin et verrou sur l’état textuel. |
| Traduction `mlx-llm-mt` | Cache de modèles partagé ; génération protégée par un `RLock` de classe. |
| Fermeture des traductions | `close_translation()` passe par un `ThreadPoolExecutor` dédié de **4** threads (`wlk-translation-close`), pour qu’une fermeture qui interrompt l’inférence ne fasse pas la queue derrière elle dans l’exécuteur par défaut (#445). |
| Diarisation Sortformer | Modèle NeMo partagé, état de streaming par session. La passe avant `_diarize_chunk()` est déportée par `asyncio.to_thread` (#461) ; les segments sont protégés par un `threading.Lock` de session. |

Sources : [proxy](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/session_asr_proxy.py:148), [état AlignAtt](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/simul_whisper/decoder_state.py:8), [Qwen HF](/Users/quentin/Documents/repos/WhisperLiveKit/third_party/qwen3-asr-causal/src/qwen3_asr_causal/online.py:181), [vLLM live](/Users/quentin/Documents/repos/WhisperLiveKit/third_party/qwen3-asr-causal/src/qwen3_asr_causal/vllm.py:1483), [Metal](/Users/quentin/Documents/repos/WhisperLiveKit/third_party/qwen3-asr-causal/src/qwen3_asr_causal/metal.py:63), [Voxtral](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/voxtral_hf_streaming.py:352), [MT MLX](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/translation_mlx_llm_mt.py:180), [fermeture MT](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/translation_processor.py:15), [Sortformer](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/diarization/sortformer_backend.py:254).

**Régulation de charge.** `ProcessingQueue` borne chaque file à **256 éléments** et les files audio à **30 s d’audio en attente** par défaut. `await put()` suspend le producteur lorsque la file est pleine ; après **30 s** d’attente, la session échoue explicitement. Cette contre-pression remonte vers l’ingestion et les pipes FFmpeg. Elle borne les files du pipeline, pas tous les buffers internes des backends.

`get_all_from_queue()` regroupe les fragments déjà disponibles sans franchir silence, changement de locuteur ou fin de flux. L’option `asr_coalesce_min_s`, désactivée par défaut, accumule davantage d’audio avant l’inférence : moins d’appels, mais plus de latence. Ce regroupement concerne une seule session ; WLK n’a pas de batcher global entre clients. Les métriques suivent l’attente et le pic d’audio en file. [Files](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/processing_queue.py:22)

**Admission des sessions.** Depuis #465, un middleware ASGI (`WebSocketSessionLimitMiddleware`) borne les WebSocket `/asr` et `/v1/listen` à **64** sessions par application/worker (`--max-concurrent-sessions`). La réservation est prise avant le handler et rendue après son nettoyage complet ; au-delà, l’upgrade est refusé (HTTP 403) avant toute création de processeur, de décodeur ou de FFmpeg. Le flux natif `/asr` est fermé (code 1001) après **60 s** sans trame audio (`--session-idle-timeout`, 0 pour désactiver) ; le silence compte comme de l’audio, pas les ping/pong. Deepgram garde son propre délai de 30 s. Le REST n’est pas concerné, et 64 est un plafond de ressources, pas une capacité garantie par backend. [Admission]({R}/whisperlivekit/session_limits.py:6) · [Délai d’inactivité]({R}/whisperlivekit/basic_server.py:168)

**Processus et distribution.** Le lanceur WLK ne configure pas plusieurs workers serveur ni de pool Python de processus. FFmpeg est un **processus enfant par session utilisant une entrée encodée**, avec stdin/stdout/stderr asynchrones ; le PCM direct l’évite. À l’arrêt, les pipes sont drainés, puis `terminate()`/`kill()` servent de recours avant `wait()`.

Qwen/vLLM expose des options de multiprocessing live/aligner et `vllm_tensor_parallel_size` (défaut **1**) : leur portée dépend du mode et du runtime vLLM. La traduction AlignAtt utilise un **service externe par WebSocket**, appelé depuis les threads du pipeline. Pour répartir WLK sur plusieurs workers ou machines, il faut une orchestration externe ; chaque processus recharge ses modèles. [FFmpeg](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/ffmpeg_manager.py:57) · [vLLM](/Users/quentin/Documents/repos/WhisperLiveKit/third_party/qwen3-asr-causal/src/qwen3_asr_causal/vllm.py:2097) · [Déploiement](/Users/quentin/Documents/repos/WhisperLiveKit/docs/deployment.md:15)

**Côté navigateur**, le mode PCM utilise un `AudioWorklet` pour récupérer l’audio et un Web Worker pour le rééchantillonnage à 16 kHz et la conversion PCM16. Les buffers sont transférés par `postMessage(..., [buffer])`, puis envoyés par le thread principal. Cela déporte la conversion hors de l’interface. [Client](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/web/live_transcription.js:692)

**Limites concrètes à retenir :**

- **Le VAC tourne toujours sur la boucle serveur** ; sa session ONNX limite les threads intra/inter-op à **1**. Sortformer ne bloque plus la boucle depuis #461, mais plusieurs sessions peuvent désormais lancer leur passe avant en parallèle sur le modèle partagé, sans verrou d’inférence. Diart utilise un exécuteur et un thread d’alimentation, avec une instance partagée entre sessions. [Sortformer](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/diarization/sortformer_backend.py:253) · [Diart](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/diarization/diart_backend.py:196)
- **Le plafond porte sur les connexions, pas sur les inférences** : `--max-concurrent-sessions` borne les WebSocket par worker, mais aucun plafond global ne limite les inférences en cours ni le REST. Plusieurs threads peuvent attendre un même verrou ; les temps ASR mesurés englobent l’attente dans l’exécuteur et les verrous, pas seulement le calcul.
- **L’arrêt async ne tue pas une inférence en thread** : sentinelles pour vider normalement le pipeline, fermeture des files pour réveiller les producteurs bloqués, puis annulation et `gather()` au nettoyage. Une fonction déjà engagée via `to_thread` peut continuer. Le nettoyage central n’appelle pas de `close()` ASR générique. [Nettoyage](/Users/quentin/Documents/repos/WhisperLiveKit/whisperlivekit/audio_processor.py:1012)
- **`thread_safety.py` n’est pas branché au pipeline** : ses variables `WHISPERLIVEKIT_MODEL_LOCK` et `WHISPERLIVEKIT_LOCK_TIMEOUT` ne pilotent pas les verrous réellement utilisés ci-dessus.
