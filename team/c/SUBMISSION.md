# Сдача команды meowmeowbeanzz — кейс metrix

Итоговая модель: смесь **Ками + В v4, 50/50 в ln(1+y)** — для прогноза, категорий и отбора `new`. Подробно: `method.md`, `FINAL_REPORT.md`, `FINAL_CHECK.md`.

## Запуск (Windows PowerShell, из корня репозитория)

Python 3.12, библиотеки: `team/c/requirements.txt` (В) и `team/kami/xcelerate-metrix/requirements.txt` (Ками).

```powershell
python -m pip install -r team/c/requirements.txt
python -m pip install -r team/kami/xcelerate-metrix/requirements.txt
$env:PYTHONIOENCODING = "utf-8"
# 1) модель Ками: исходные CSV кладутся в team/kami/xcelerate-metrix/data/raw из ОРИГИНАЛЬНОГО архива кейса (не из git: проверка контрольных сумм)
python team/kami/xcelerate-metrix/run.py --stage all
# 2) В + смесь + план + категории (~1 мин); DATA задаётся в одном месте — аргумент --data
python team/c/team_run.py --data data --kami team/kami/xcelerate-metrix --out team/c/team_submission
```

Ответ — в `team/c/team_submission/`: `forecast.csv`, `categories.csv`, `plan.csv`, `method.md` (+ `categories_desc.csv`, `supervisor_summary.csv`). Seed 42; два запуска шага 2 дают одинаковые md5.

Если прогнозов Ками нет, шаг 2 сам считает всё по модели В (`fallback_report.csv`): ошибка на val 1,646 вместо 1,611.

## Известные ограничения
- Полный `run.py --stage all` Ками на нашем ноутбуке идёт дольше 30 минут (одна из 5 частей обучения ~15 мин); на ноутбуке Ками — ~14 мин на обучение и прогноз. Запускать на её ноутбуке.
- Ошибки на val: смесь 1,611, Ками 1,621, В 1,646, стартер 2,555; на test, вероятно, на 0,01–0,02 выше.

Презентация: https://claude.ai/artifact/QaaPTewtCnBkrTmHRJt2H1
