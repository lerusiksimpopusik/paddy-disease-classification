# Paddy Doctor — классификация болезней листьев риса

Абдылдаев Нуршат, Кравченко Егор, Чернодоля Валерия, Чернышева Арина.

## Постановка задачи

Система определяет состояние листа риса по фотографии. Задача — классификация
на десять классов, включающих девять заболеваний и здоровый лист `normal`.
Постановка и исходные данные взяты из
[соревнования Paddy Doctor](https://www.kaggle.com/competitions/paddy-disease-classification/overview).

## Формат входных и выходных данных

Пользователь передаёт одну фотографию JPEG или PNG. Изображение преобразуется
в RGB и нормализованный тензор float32 формы `[1, 3, H, W]`.
По умолчанию `H = W = 224`. Размер и нормализация закрепляются
в checkpoint и метаданных экспортированной модели.

Нейросеть выдаёт десять logits. API применяет softmax и возвращает JSON
с выбранным классом, его вероятностью и вероятностями всех классов.
Порядок выходов задаётся списком классов из checkpoint.

## Метрики

Основная метрика соревнования — accuracy. Дополнительно рассчитываются macro F1,
balanced accuracy, precision, recall и F1 по классам, строится матрица ошибок.
Лучший checkpoint и ранняя остановка выбираются по `val_macro_f1`.
Метрики считаются через
[scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html).

## Валидация

Используется стратифицированное разбиение размеченных данных 80/20 с seed 42.
Распределение изображений сохраняется в `splits/<split_id>.csv`.
Обе модели используют один файл разбиения. При повторном запуске проверяется,
что он соответствует `train.csv`.

Обучающие изображения аугментируются, валидационные проходят resize,
центральный crop и нормализацию. Тестовые изображения Kaggle не используются
при обучении и локальном выборе гиперпараметров.

## Данные

[Paddy Doctor](https://www.kaggle.com/competitions/paddy-disease-classification/data)
содержит 10 407 размеченных обучающих и 3 469 тестовых фотографий.
В `train.csv` находятся `image_id`, `label`, `variety` и `age`.
Модели используют изображение и метку, дополнительные метаданные не подаются
на вход.

```text
train.csv
sample_submission.csv
train_images/<label>/<image_id>.jpg
test_images/<image_id>.jpg
```

Данные версионируются через [DVC](https://dvc.org/doc) и исключены из Git.

## Моделирование

### Бейзлайн

CNN обучается с нуля. Она состоит из четырёх блоков
Conv–BatchNorm–ReLU–MaxPool, global average pooling, dropout и линейного слоя
на десять классов. Обучение использует CrossEntropyLoss и AdamW.

### Основная модель

[EfficientNet-B0](https://docs.pytorch.org/vision/stable/models/efficientnet.html)
по умолчанию инициализируется весами ImageNet, последний слой заменяется
классификатором на десять выходов. Все слои обучаются совместно.
Обе модели используют
[PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/),
[Hydra](https://hydra.cc/docs/intro/) и
[MLflow](https://mlflow.org/docs/latest/ml/tracking/).
Инструкции по сравнению находятся в [EXPERIMENTS.md](./EXPERIMENTS.md).

## Внедрение

Обученная модель экспортируется в ONNX. HTTP API на FastAPI выполняет
предсказание через ONNX Runtime. Предобработка выполняется через Pillow и NumPy. Для запуска нужны ONNX,
JSON с настройками и DVC-данные для проверки списка классов.

## Setup

Нужны Git, Python 3.11–3.13,
[uv](https://docs.astral.sh/uv/getting-started/installation/) и учётная запись
Kaggle с доступом к данным соревнования.
Клонируйте репозиторий и выполняйте команды из его корня.

```bash
git clone https://github.com/stakanmoloka/paddy-disease-classification.git
cd paddy-disease-classification
uv sync --frozen
uv run pre-commit install
uv run pre-commit run -a
```

Зависимости закреплены в `pyproject.toml` и `uv.lock`.

### Получение данных через DVC

Локальное хранилище DVC — `.dvc/local-remote/`.
Для загрузки датасета выполните

```bash
uv run kaggle auth login
uv run python -c 'from paddy_doctor.data import download_data; download_data()'
uv run dvc pull train.csv.dvc train_images.dvc test_images.dvc sample_submission.csv.dvc
```

Если данные уже скачаны вручную, распакуйте их в корень в структуре,
описанной выше, и выполните вторую и третью команды. Вход в Kaggle для
этого варианта не нужен. Функция проверяет состав данных и DVC-версию,
затем наполняет cache и локальное хранилище без повторного скачивания.
ZIP-архив можно передать в аргументе `archive` функции `download_data()`.

Обучение и запуск API вызывают DVC автоматически.
При пустом локальном хранилище датасет загружается с Kaggle.
Для первого запуска необходима авторизация Kaggle либо распакованные данные.

## Train

Запустите MLflow в отдельном терминале из корня проекта

```bash
uv run mlflow server --host 127.0.0.1 --port 8080
```

В другом терминале запустите одну модель или обе последовательно

```bash
uv run python -m paddy_doctor.train model=cnn
uv run python -m paddy_doctor.train model=efficientnet_b0
uv run python -m paddy_doctor.train --multirun model=cnn,efficientnet_b0
```

Конфиги находятся в `configs/model/`, `configs/data/`,
`configs/preprocessing/` и `configs/trainer/`.
Например, параметры запуска можно изменить так

```bash
uv run python -m paddy_doctor.train model=cnn trainer.max_epochs=20 data.batch_size=64 seed=123
uv run python -m paddy_doctor.train model=cnn preprocessing.image_size=160 preprocessing.resize_size=192
```

Для EfficientNet с нуля задайте `model.pretrained=false`.
При использовании ImageNet-весов первый запуск требует их загрузки.
Автоматический выбор устройства использует CUDA при наличии, иначе CPU.
Параметры обработки, включая crop, вероятности отражений и нормализацию,
сохраняются в checkpoint и MLflow.

Каждый запуск создаёт
`artifacts/<split_id>/<model>/<run_id>/`.
Внутри находятся лучший checkpoint по macro F1, последний checkpoint,
итоговые метрики и `summary.json`.
Файл `artifacts/<split_id>/<model>/summary.json` обновляется после успешного
завершения. Его поле `best_checkpoint` используется экспортом.
По умолчанию `split_id = seed42_val0.2`.

MLflow получает параметры, git commit ID, потери и метрики по эпохам,
итоговые метрики лучшей модели и артефакты.
Журналы и графики сохраняются в
`plots/<split_id>/<model>/<run_id>/`.

| Файл                     | Содержимое                                                                             |
| ------------------------ | -------------------------------------------------------------------------------------- |
| `run.yaml`               | Параметры запуска, git commit ID, чистота рабочей копии, хеш разбиения и MLflow run ID |
| `history.csv`            | Одна строка на эпоху с train loss, validation loss и validation-метриками              |
| `loss.png`               | Кривые train loss и validation loss                                                    |
| `validation_metrics.png` | Accuracy и macro F1 по эпохам                                                          |
| `confusion_matrix.png`   | Матрица ошибок лучшей модели                                                           |
| `class_metrics.png`      | Precision, recall и F1 по классам                                                      |
| `model_comparison.png`   | Итоговые метрики последних запусков моделей на том же разбиении                        |
| `summary.yaml`           | Итоговые метрики, путь к checkpoint и MLflow run ID                                    |

MLflow доступен по адресу `http://127.0.0.1:8080`.
Адрес задаётся параметром `tracking_uri` в `configs/config.yaml`.
Короткий запуск для проверки окружения

```bash
uv run python -m paddy_doctor.train model=cnn trainer.max_epochs=2 trainer.limit_train_batches=2 trainer.limit_val_batches=2
```

## Production preparation

После обучения экспортируйте нужную модель и проверьте численное совпадение
предсказаний PyTorch и ONNX

```bash
uv run python -m deployment.export --model cnn
uv run python -m deployment.validate --model cnn
```

Для EfficientNet замените значение `--model` на `efficientnet_b0`.
Обе команды по умолчанию используют разбиение `seed42_val0.2`.
Для другого разбиения укажите одинаковый `--split-id`, а для другого каталога
артефактов — `--artifacts-dir`.
При проверке изменённого разбиения передайте также `--seed` и
`--val-fraction` из обучения.

Конкретный checkpoint можно выбрать явно

```bash
uv run python -m deployment.export --model cnn --checkpoint /path/to/best.ckpt
uv run python -m deployment.validate --model cnn --checkpoint /path/to/best.ckpt
```

Экспорт создаёт `deployment/models/<model>.onnx` и
`deployment/models/<model>.json`.
JSON содержит настройки обработки и упорядоченный список классов.
Эти файлы передаются вместе, API сверяет список классов с DVC-версией
`train.csv`. Модель выдаёт logits, softmax применяется в API.

Если checkpoint не содержит параметры обработки, экспорт использует
`configs/preprocessing/default.yaml`. Его значения должны соответствовать
настройкам обучения выбранной модели.

### Хранение checkpoint через DVC

Checkpoint хранятся в `pretrained_checkpoints/cnn.ckpt` и
`pretrained_checkpoints/efficientnet_b0.ckpt`.
Их версия задаётся файлом `pretrained_checkpoints.dvc`.

На машине с заполненным локальным DVC-хранилищем восстановите веса и экспортируйте их

```bash
uv run dvc pull pretrained_checkpoints.dvc
uv run python -m deployment.export --model cnn --checkpoint pretrained_checkpoints/cnn.ckpt
uv run python -m deployment.validate --model cnn --checkpoint pretrained_checkpoints/cnn.ckpt
```

Для EfficientNet используйте `--model efficientnet_b0` и файл
`pretrained_checkpoints/efficientnet_b0.ckpt`.
При явной передаче отсутствующего файла из `pretrained_checkpoints/`
экспорт и проверка сами вызывают DVC pull.

Для восстановления весов на другой машине нужен доступ к DVC remote
с этими объектами или копия `.dvc/local-remote/`.
При отсутствии хранилища обучите модель по разделу Train.

Для сохранения checkpoint скопируйте его
в `pretrained_checkpoints/<model>.ckpt`, затем выполните

```bash
uv run dvc add pretrained_checkpoints
uv run dvc push pretrained_checkpoints.dvc
```

DVC-метаданные хранятся в Git. Файлы весов находятся в локальном хранилище.

## Infer

После подготовки ONNX и JSON запустите API

```bash
uv run uvicorn deployment.app:create_app --factory
```

При старте сервиса DVC подготавливает `train.csv`, `test_images/` и
`sample_submission.csv`, затем читается список классов.
ONNX-модель загружается при первом запросе к ней.
Адрес интерактивной документации — `http://127.0.0.1:8000/docs`.

### Вход

`POST /predict` принимает `multipart/form-data` с обязательным полем
`file`, содержащим одну фотографию JPEG или PNG.
Фотография может иметь произвольный размер, сервис преобразует её в RGB.
Query-параметр `model` принимает `cnn` или `efficientnet_b0`,
по умолчанию — `efficientnet_b0`. Указанная модель должна быть экспортирована.

Пример для macOS/Linux с изображением из DVC-датасета

```bash
curl -X POST "http://127.0.0.1:8000/predict?model=cnn" -F "file=@test_images/200001.jpg"
```

В Windows PowerShell используйте `curl.exe` с теми же аргументами.

### Выход

Ответ HTTP 200 содержит следующие поля

| Поле            | Тип    | Значение                                          |
| --------------- | ------ | ------------------------------------------------- |
| `model`         | string | Использованная архитектура                        |
| `prediction`    | string | Класс с максимальной вероятностью                 |
| `confidence`    | number | Вероятность выбранного класса после softmax       |
| `probabilities` | object | Вероятности всех десяти классов, сумма близка к 1 |

Пример ответа

```json
{
  "model": "cnn",
  "prediction": "normal",
  "confidence": 0.82,
  "probabilities": {
    "bacterial_leaf_blight": 0.02,
    "bacterial_leaf_streak": 0.02,
    "bacterial_panicle_blight": 0.02,
    "blast": 0.02,
    "brown_spot": 0.02,
    "dead_heart": 0.02,
    "downy_mildew": 0.02,
    "hispa": 0.02,
    "normal": 0.82,
    "tungro": 0.02
  }
}
```

API возвращает HTTP 400 для неизвестной модели или повреждённого изображения,
404 — если ONNX выбранной модели отсутствует, 503 — если отсутствует JSON.
Отсутствующее поле `file` приводит к HTTP 422.
`GET /` подтверждает запуск сервиса, но не проверяет наличие всех моделей.
