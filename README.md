# 🐇 Rabbit vs Hare Classifier

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Timm](https://img.shields.io/badge/Timm-ResNet18-6C63FF)
![Dataset](https://img.shields.io/badge/Dataset-79_images-2EA44F)

Небольшой проект для классификации изображений на два класса:

| Класс | Название | Количество фото |
| :--- | :---: | ---: |
| 0 | `class_hare` | 31 |
| 1 | `class_rabbit` | 48 |

Модель определяет, изображен ли на фотографии **заяц** или **кролик**, и возвращает название класса с точностью (confidence).

---

## ✨ Возможности

- Дообучение предобученной архитектуры **ResNet18** на собственном датасете
- Автоматическое разделение данных на обучающую и валидационную выборки
- Инференс на CPU для удобного запуска на обычном компьютере
- Поддержка нескольких изображений в одной команде
- Вывод вероятностей по обоим классам

## 🧠 Как устроена модель

В качестве основы используется `resnet18` из библиотеки `timm`. Последний слой заменяется на слой с двумя выходами — для классов `class_hare` и `class_rabbit`.

1. Изображения масштабируются до `224 × 224`
2. Для обучения применяется горизонтальное отражение
3. Значения пикселей нормализуются по параметрам ImageNet
4. Выполняется обучение с помощью Adam и `CrossEntropyLoss`
5. Веса сохраняются в файл `rabbit_hare_classifier.pth`

## 📁 Структура проекта

```text
rabit-hare-ai/
├── dataset/
│   └── train/
│       ├── class_hare/
│       └── class_rabbit/
├── skript.py
├── predict.py
├── rabbit_hare_classifier.pth
└── README.md
```

## 🚀 Быстрый старт

### 1. Создайте виртуальное окружение

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Установите зависимости

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision timm pillow
```

> Для работы с датасетом и предсказаниями GPU не требуется — проект специально настроен на CPU.

## 🎓 Обучение модели

Запустите обучение из корня проекта:

```bash
python skript.py
```

По умолчанию скрипт:

- читает данные из `dataset/train`;
- использует 15% изображений для валидации;
- фиксирует seed генератора случайных чисел равным `42`;
- обучает модель в течение 10 эпох;
- сохраняет обученные веса в `rabbit_hare_classifier.pth`.

Пример вывода во время обучения:

```text
Классы: ['class_hare', 'class_rabbit']
Всего: 79, train: 68, val: 11
Эпоха 1 завершена: val_acc=0.7500
Готово! Модель сохранена в rabbit_hare_classifier.pth
```

## 🔍 Классификация изображения

Передайте скрипту один или несколько путей к изображениям:

```bash
python predict.py path/to/image.jpg
```

```bash
python predict.py image1.jpg image2.jpg image3.jpg
```

Пример результата:

```text
image1.jpg
  → class_rabbit  (уверенность 96.4%)
  class_hare: 3.6%
  class_rabbit: 96.4%
```

Порядок классов определяется автоматически по структуре папок датасета:

```text
dataset/train/class_hare
dataset/train/class_rabbit
```

## ⚖️ Лицензия

Проект распространяется на условиях **GNU Affero General Public License v3.0**.
Полный текст лицензии: [LICENSE](LICENSE).
