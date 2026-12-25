# Структура проекта

Описание файлов репозитория: назначение, ключевые функции и классы.

## Дерево проекта

```
HSE_VKR_Detecting_Deepfakes_In_Music/
├── README.md                  # описание проекта и план работ
├── AGENTS.md                  # соглашения проекта и требования (локально, не входит в git)
├── literature_review.md       # обзор литературы
├── requirements.txt           # зависимости Python
├── .gitignore                 # исключения из git
├── configs/
│   └── baseline.yaml          # конфиг baseline-эксперимента
├── src/
│   ├── __init__.py
│   ├── config.py              # загрузка конфига
│   ├── train.py               # обучение baseline
│   ├── eval.py                # оценка модели и метрики
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py         # датасет (аудио -> log-mel)
│   │   ├── manifest.py        # единый манифест CSV
│   │   └── download.py        # загрузчики датасетов
│   ├── eda/
│   │   └── __init__.py        # место для EDA-кода
│   └── models/
│       ├── __init__.py
│       └── baseline.py        # модель-классификатор
├── notebooks/                 # ноутбуки по задачам (читаемый слой)
│   ├── ctrsvdd/
│   │   ├── 01_dataset_manifest.ipynb
│   │   ├── 02_split.ipynb
│   │   ├── 03_eda.ipynb
│   │   ├── 04_baseline.ipynb
│   │   ├── 05_codec_benchmark.ipynb
│   │   ├── 06_improved_baseline.ipynb
│   │   ├── 07_generator_analysis.ipynb
│   │   ├── 08_generator_splits.ipynb
│   │   ├── 09_augmentation.ipynb
│   │   ├── 10_demucs.ipynb
│   │   └── 11_ablation.ipynb
│   ├── singfake/
│   │   ├── 01_singfake_prepare.ipynb
│   │   ├── 02_singfake_eda.ipynb
│   │   ├── 03_singfake_baseline.ipynb
│   │   └── 04_two_stream.ipynb
│   └── echoes/
│       ├── 01_echoes_prepare.ipynb
│       ├── 02_echoes_split.ipynb
│       ├── 03_echoes_eda.ipynb
│       ├── 04_echoes_baseline.ipynb
│       ├── 05_tta_vs_ata.ipynb
│       ├── 06_shortcut.ipynb
│       └── 07_lopo.ipynb
├── reports/
│   ├── main-report.md         # ГЛАВНЫЙ сводный отчёт по всем ключевым результатам
│   ├── checkpoint2/report.md  # детальный отчёт по baseline (чекпоинт 2)
│   ├── stage4/report.md       # детальный отчёт по этапу 4 и экспериментам CtrSVDD
│   ├── singfake/report.md     # детальный отчёт по SingFake
│   └── echoes/report.md       # детальный отчёт по Echoes
├── docs/                      # документация
└── decisions/                 # планы и наработки (в gitignore)
```

## Корневые файлы

| Файл | Назначение |
| :--- | :--- |
| `README.md` | Тема ВКР, команда, куратор, календарный план и этапы работ |
| `AGENTS.md` | Соглашения проекта и требования к работе (структура, ноутбуки, отчёты, decisions, стиль, git, окружение, workflow); локальный файл, не входит в git |
| `literature_review.md` | Обзор литературы, сравнительный анализ подходов, ожидаемые результаты |
| `requirements.txt` | Список зависимостей: PyTorch, torchaudio, librosa, pandas и др. |
| `.gitignore` | Исключает `data/`, `checkpoints/`, аудиофайлы, кэши Python/IDE, `decisions/` |

## configs/

### `baseline.yaml`
Конфигурация baseline-эксперимента, разбита на секции:
- `seed` — фиксированный seed для воспроизводимости
- `data` — пути к данным, манифест, частота дискретизации, длительность окна
- `features` — параметры Mel-спектрограммы (`n_mels`, `n_fft`, `hop_length`, `fmin`, `fmax`)
- `model` — имя backbone (`resnet18` и др.), число классов, pretrained
- `training` — batch size, число эпох, learning rate, num_workers, early stopping
- `evaluation` — список кодеков для замера устойчивости
- `paths` — каталоги для чекпоинтов и отчётов

## src/

### `config.py`

| Функция | Что делает |
| :--- | :--- |
| `load_config(path)` | Читает YAML-конфиг и возвращает словарь настроек |

### `data/manifest.py`

| Объект | Что делает |
| :--- | :--- |
| `MANIFEST_COLUMNS` | Единый набор колонок манифеста: `path, label, dataset, source, generator, artist, duration, sr, bitrate, split` |
| `build_manifest(root, out_path)` | Рекурсивно сканирует каталог с аудио, собирает CSV-манифест |
| `load_manifest(path)` | Читает манифест CSV в `pandas.DataFrame` |

### `data/dataset.py`

| Класс | Что делает |
| :--- | :--- |
| `AudioDataset(df, ...)` | PyTorch-датасет: загружает аудио из манифеста и превращает в тензор |
| `. __init__` | Настраивает частоту дискретизации, длину сегмента и Mel-трансформации |
| `. __len__` | Число примеров |
| `. __getitem__(idx)` | Читает файл, ресемплирует, моно, кадрирует/дополняет окно, считает log-mel, возвращает `(спектрограмма, метка)` |

### `data/download.py`

| Функция | Что делает |
| :--- | :--- |
| `download_singfake(out_dir)` | Загрузчик датасета SingFake (заглушка) |
| `download_ctrsvdd(out_dir)` | Загрузчик датасета CtrSVDD (заглушка) |
| `download_sonics_subset(out_dir)` | Загрузчик подвыборки SONICS (заглушка) |

### `models/baseline.py`

| Объект | Что делает |
| :--- | :--- |
| `BaselineResNet(num_classes, backbone, pretrained)` | Классификатор по спектрограммам: адаптирует первый свёрточный слой ResNet под 1 канал (log-mel) и заменяет `fc` на нужное число классов |
| `. forward(x)` | Прямой проход через backbone |
| `get_model(name, num_classes, pretrained)` | Фабрика: возвращает `BaselineResNet` с выбранным backbone (`resnet18/34/50`) |

### `train.py`

| Функция | Что делает |
| :--- | :--- |
| `build_loaders(config, manifest)` | Делит манифест на train/val и собирает `DataLoader` |
| `train_epoch(model, loader, criterion, optimizer, device)` | Одна эпоха обучения, возвращает средний loss |
| `evaluate(model, loader, criterion, device)` | Оценка на валидации, возвращает loss и accuracy |
| `main()` | Точка входа: загружает конфиг, обучает с early stopping, сохраняет `checkpoints/best.pt` |

Запуск: `python -m src.train --config configs/baseline.yaml`

### `eval.py`

| Функция | Что делает |
| :--- | :--- |
| `compute_eer(labels, scores)` | Считает EER и порог, где FAR = FRR |
| `predict(model, loader, device)` | Собирает вероятности класса «fake» и истинные метки |
| `main()` | Точка входа: грузит чекпоинт, считает EER / AUC / Accuracy / F1 на test |

Запуск: `python -m src.eval --config configs/baseline.yaml --checkpoint checkpoints/best.pt`

### `eda/`
Пакет для кода разведочного анализа (заполняется на этапе EDA).

## notebooks/, reports/, docs/, decisions/

| Каталог | Назначение |
| :--- | :--- |
| `notebooks/` | Ноутбуки по задачам в подпапках: `ctrsvdd/` (01–11), `singfake/` (01–04), `echoes/` (01–07) |
| `reports/main-report.md` | **Главный сводный отчёт**: ключевые результаты, выводы, ограничения, навигация |
| `reports/checkpoint2/` | Отчёт, графики и таблицы метрик по чекпоинту 2 |
| `reports/stage4/` | Отчёт по этапу 4: улучшенный baseline, LOGO, augmentation, Demucs, ablation |
| `reports/singfake/` | Отчёт по SingFake: сбор, EDA, baseline, mixtures, two-stream |
| `reports/echoes/` | Отчёт по Echoes: сбор, FMA bona fide, состав |
| `docs/` | Документация (включая этот файл и текст ВКР) |
| `decisions/` | Планы (`plans/`) и сделанное (`implemented/`) в `.md`; не входит в git |
