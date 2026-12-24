# SingFake — сбор, подготовка и EDA

## Источник и пайплайн

- **Источник:** URL-аннотации с [singfake.org](https://singfake.org) → `data/SingFake/singfake.csv` (1480 строк: 776 spoof / 704 bonafide).
- **Пайплайн (`notebooks/singfake/01_singfake_prepare.ipynb`):**
  1. нормализация CSV → `manifest_source.csv` (1480 строк);
  2. скачивание аудио `yt-dlp` (FLAC): bilibili с cookies, YouTube с `--js-runtimes node`;
  3. Demucs (`mdx_extra`, two-stems) → вокал + микс;
  4. PyAnnote VAD (`pyannote/segmentation`, `min_duration_on=3.0`) → нарезка на клипы 16 кГц FLAC;
  5. T03: сжатие T02 кодеками (MP3 128, AAC 64, Opus 64, Vorbis 64);
  6. сборка `data/SingFake/manifest.csv`.
- **Скачано:** 927 песен из 1480 (~63%); обработано **926** (`s0116` — 80-мин компиляция, пропущена по `MAX_SONG_SEC=900`).
- **Потери ~37%:** удалённые/приватные/гео-ограниченные bilibili (~45% недоступны по API) + лимиты YouTube (403/таймауты). Датасет 2023–2024 к 2026 частично деградировал.

## Состав датасета (`manifest.csv`)

| Показатель | Значение |
| :--- | :--- |
| Клипов всего | **37 606** |
| Уникальных песен | 926 |
| Певцов | 35 |
| Языков | 10 |
| Потоки | vocals 18 803 / mixtures 18 803 |
| Метки (vocals) | 11 496 bonafide / 7 307 spoof (доля spoof **0.389**) |
| Сплиты (vocals) | train 7 177 / val 1 422 / test 10 204 |

**Сеты (vocals):** Training 7 177, Validation 1 422, T01 776, T02 1 846, T04 198, T03 7 384 (4 кодека × T02).

**Кодеки T03:** `mp3_128`, `aac_64`, `opus_64`, `vorbis_64` — по 1 846 клипов (на поток).

## EDA

### Баланс классов
- Общий spoof-share: **38.9%** (против 85% spoof в CtrSVDD — обратный дисбаланс).
- По сплитам: train 0.415 / val 0.366 / test 0.373.

### Языки (vocals)
| Язык | Клипов | spoof-share |
| :--- | ---: | ---: |
| Mandarin | 13 441 | 0.372 |
| Cantonese | 4 389 | 0.442 |
| Japanese | 338 | 0.494 |
| English | 240 | 0.358 |
| Spanish | 173 | 0.000 |
| Persian | 171 | 0.556 |
| Hokkien | 28 | 0.000 |
| French | 16 | 1.000 |
| Mandarin+Japanese | 5 | 1.000 |
| Russian | 2 | 1.000 |

> Русского практически нет (2 клипа) — для русской генерализации нужна собственная wild-выборка.

### Певцы / утечки
- 35 певцов; топ: Li_Jian 7240, Eason_Chan 4850, Stefanie_Sun 4152, Miriam_Yeung 3380, Hebe_Tien 2424, Jay_Chou 2262…
- **Overlap певцов:** train–val 0, val–test 0, **train–test 1** (`Stefanie_Sun`) — как задумано (T01 = знакомый певец).

### Генераторы (spoof, нормализовано)
- `unknown` ~4045, `So-VITS` ~2482 + URL-вариант So-VITS ~635 (итого So-VITS ~3117), `So-VITS (Ozzy23)` ~67, `DiffSinger` ~78 + `diffsinger` 20.

### Длительности клипов (выборка 50, vocals)
- median **8.8 с**, mean 12.4 с, min 3.2 с (VAD `min_duration_on=3.0`), max 44.8 с.

### Прочее
- Клипов на песню: median 13, mean 20.3, max 160.
- Дублей по `path`: 0. Vocals и mixtures — равные доли (18 803 / 18 803).

## Выводы и ограничения

- Датасет собран и пригоден для обучения/оценки (в т.ч. two-stream вокал+микс, T03-кодеки, T04-язык).
- Дисбаланс классов — **39% spoof** (нужны веса классов / Focal, но в другую сторону, чем CtrSVDD).
- Существенная потеря исходных видео (~37%) — ограничение in-the-wild сбора; T04/Persian и редкие языки малы.
- `unknown`-генераторы — заметная доля spoof; для кросс-генераторного анализа стоит комбинировать с CtrSVDD (где генераторы известны) и Echoes.

## Дальше

- Обучение/оценка модели на SingFake (vocals и mixtures, отдельно и two-stream).
- Проверка переноса CtrSVDD-модели на SingFake (cross-dataset).
- Замер на T03 (кодеки) и T04 (язык).

## Baseline и перенос CtrSVDD → SingFake (03_singfake_baseline, 24.12)

Обучение: ResNet18 (log-mel 4 с), Training (7177 клипов), 20 эпох (early stop не сработал; лучший чекпоинт — эпоха 20, val AUC 0.9184, val EER 0.1504).

| set | n | Baseline EER / AUC | Transfer CtrSVDD EER / AUC |
| :--- | ---: | :--- | :--- |
| T01 (знакомый певец) | 776 | **12.62%** / 0.9391 | 33.64% / 0.7189 |
| T02 (невиданные певцы) | 1846 | **18.26%** / 0.9061 | 31.86% / 0.7288 |
| T04 (Persian, язык/стиль) | 198 | 30.80% / 0.7306 | 35.33% / 0.6781 |

**T03 (кодеки), baseline:** aac_64 19.18%, mp3_128 19.46%, opus_64 22.21%, vorbis_64 19.82%.
**T03, transfer:** aac_64 31.46%, mp3_128 31.38%, opus_64 36.52%, vorbis_64 37.12%.

### Выводы
- Сильный domain shift: перенос CtrSVDD→SingFake (EER 32–37%) против обучения на SingFake (12–19%); обучение на целевом датасете критично.
- Разрыв по певцам: T01 (знакомый) 12.6% vs T02 (невиданные) 18.3%.
- T04 (Persian) самый сложный (30.8%) — кросс-языковая генерализация.
- Кодеки: умеренная деградация (EER +1.5–4 п.п.; opus_64 хуже всего — 22.2%).
- Модель не насытилась (val AUC рос до 20-й эпохи).

### Mixtures (STREAM="mixtures")

| set | Baseline EER / AUC | Transfer CtrSVDD EER / AUC |
| :--- | :--- | :--- |
| T01 | 22.94% / 0.8662 | 45.10% / 0.5663 |
| T02 | 29.99% / 0.7725 | 42.54% / 0.5993 |
| T04 | 34.32% / 0.6588 | 58.56% / 0.3869 |

**T03 (mixtures), baseline:** aac 29.95%, mp3 32.66%, opus 30.82%, vorbis 30.10%.
**T03 (mixtures), transfer:** aac 43.11%, mp3 43.54%, opus 44.97%, vorbis 42.82%.

Лучший val AUC — эпоха 17 (0.8584); 20 эпох без early stop.

### Выводы vocals vs mixtures
- **Vocals заметно лучше mixtures** на всех сетах (T01 12.6 vs 22.9; T02 18.3 vs 30.0; T04 30.8 vs 34.3) — согласуется с SingFake paper: разделённый вокал выявляет артефакты.
- Перенос CtrSVDD на mixtures ещё хуже (42–59% EER) — domain shift усиливается.
- Мотивация для two-stream (vocals+mixtures) / Demucs-сепарации.
