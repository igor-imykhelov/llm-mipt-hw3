# ДЗ 3. Вызов инструментов с LoRA

Имыхелов Игорь Сергеевич, М05-601а

Сравнил Qwen3.5-0.8B без дообучения, ту же модель с тремя примерами в промпте и четыре адаптера. На dev лучший результат у LoRA с рангом 16 — 224 верных ответа из 300 (74,67%).

[Отчёт](report.md) · [Результаты экспериментов](experiments.csv) · [Скачать адаптер r16](https://github.com/igor-imykhelov/llm-mipt-hw3/releases/download/v1/lora.zip)

## Запуск

Я запускал код в Colab на Tesla T4 с PyTorch 2.14.1. Все команды выполняются из корня репозитория. При первом запуске модель скачается с Hugging Face.

```bash
python -m pip install -r requirements.txt
python download.py
```

Скрипт загружает три файла из [репозитория курса](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools) в `data/` и проверяет их контрольные суммы.

## Предсказания

```bash
curl -fL https://github.com/igor-imykhelov/llm-mipt-hw3/releases/download/v1/lora.zip -o lora.zip
unzip -o lora.zip -d adapters/r16
python predict.py --adapter adapters/r16 --input data/test_inputs.jsonl --output test_answers.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
```

В обоих случаях используется жадная генерация. Для проверки на другом наборе достаточно заменить пути в `--input` и `--output`.

## Обучение и проверка на dev

Отдельный запуск для итоговой конфигурации с проверкой на dev

```bash
python train.py r16 --size 640
python evaluate.py r16
python score.py --pred runs/r16/dev.jsonl --ref data/dev.jsonl --errors runs/errors.jsonl
```

В `--size` указано число исходных запросов. Скрипт добавляет ещё 160 примеров без подходящей функции. Адаптер сохраняется в `runs/r16/adapter/`.

Для повтора всех шести экспериментов в чистой рабочей папке после установки зависимостей и загрузки данных достаточно одной команды.

```bash
python run.py --size 640
```

При повторном запуске скрипт использует готовые результаты из `runs/`. Для независимого эксперимента нужна новая папка без предыдущих результатов.

Данные взяты из разбиения курса на основе [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (CC BY 4.0). Скрипт `score.py` взят из задания, лицензия приведена в [LICENSE.course](LICENSE.course).
