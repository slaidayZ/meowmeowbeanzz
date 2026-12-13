# Ками — полное решение Metrix

Актуальная модель: `nonlinear_transfer_ensemble` — CatBoost + XGBoost с историческим переносом между товарами. MAE(log1p) **0,4829**, второе разбиение **0,4817**. Это локальные оценки на одних и тех же 2000 размеченных парах; скрытый тест неизвестен.

- [Рапорт по проекту](RAPORT.md)
- [Исходники, зависимости и инструкция запуска](xcelerate-metrix/README.md)
- [Готовые файлы сдачи](xcelerate-metrix/submission/)
- [Сохранённые веса](xcelerate-metrix/models/)
- [Текущие метрики и ошибки](xcelerate-metrix/reports/models/)
- [Excel: ошибки по каждому товару](deliverables/Ошибки_по_товарам.xlsx)
- [Полный переносимый ZIP](deliverables/xcelerate-metrix-ready.zip)

## Запуск

Нужен Python 3.12. Из корня репозитория:

```bash
cd team/kami/xcelerate-metrix
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --stage all
```

В Windows PowerShell окружение активируется командой `.venv\Scripts\Activate.ps1`.

Прогноз рассчитывается для всех 120000 пар; после исключений доступно 70580 новых пар, из которых сформирован план из 450 поставок. В папке сохранены семь исходных CSV кейса, код, исследования, веса, проверки и отчёты. Промежуточные матрицы и виртуальное окружение создаются при запуске. Сайт и презентация отложены.

Проверки текущей версии: 28 тестов, совпадение прогнозов сохранённых моделей на всех 120000 парах, проверка состава сдачи и ограничений плана. Полный повтор обучения текущей версии не выполнялся; подробности — в `xcelerate-metrix/reports/delivery/verification.json`.
