#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Кейс 1. Поиск нетипичного поведения заявок на закупку.

Запуск:   python analysis.py   (журнал берётся из data/students.csv)
          или: python analysis.py путь_к_students.csv папка_результатов
Нужно:    Python 3.9+, pandas, numpy.
Результат: только файл results/anomalies.csv (список отклонений). Больше программа ничего не выводит.

Логика скрипта по шагам:
  1. Читаем журнал, переводим время в UTC+3 и считаем рабочие часы (пн-пт 09-18).
  2. Собираем таблицу заданий (создано -> закрыто) и таблицу процессов (маршрут).
  3. Считаем «обычное»: маршруты, длительности по паре «этап x тип заявки».
  4. Применяем 9 правил (маршрут, роли, длительность, возвраты, незавершённость).
  5. Пишем anomalies.csv и проверяем его формат.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.simplefilter("ignore") 

# Проект устроен так: рядом со скриптом лежат папка data (журнал students.csv) и папка results (сюда пишется результат).
# Пути считаются от места, где лежит сам скрипт, поэтому проект можно скачать куда угодно и запустить без правок.
# Другие пути можно передать аргументами: python analysis.py путь_к_csv папка_результатов
try:
    sys.stdout.reconfigure(encoding="utf-8")   
except Exception:
    pass
BASE = os.path.dirname(os.path.abspath(__file__))
DETAILS = "--details" in sys.argv                  
ARGS = [a for a in sys.argv[1:] if a != "--details"]
if len(ARGS) > 0:
    SRC = ARGS[0]
else:
    SRC = os.path.join(BASE, "data", "students.csv")
    if not os.path.exists(SRC):                  
        SRC = os.path.join(BASE, "students.csv")
OUT = ARGS[1] if len(ARGS) > 1 else os.path.join(BASE, "results")
DET = os.path.join(OUT, "details")
if not os.path.exists(SRC):
    sys.exit(f"Не найден файл журнала: {SRC}\nОн должен лежать в папке data рядом со скриптом (data/students.csv).")
os.makedirs(OUT, exist_ok=True)
if DETAILS:
    os.makedirs(DET, exist_ok=True)

CUTOFF = pd.Timestamp("2026-07-01 00:00:00")   # срез из описания журнала, UTC+03:00
Z_THR = 3.5                                    # порог модифицированного z-score (Iglewicz-Hoaglin)

CODE = {"Регистрация заявки": "REG", "Проверка заявки": "CHK", "Согласование руководителем": "MGR",
        "Согласование бюджета": "FIN", "Проверка договора": "LEG", "Исполнение заявки": "EXE",
        "Доработка заявки": "REW", "Внеплановая проверка": "AUD", "Завершение": "END"}
NAME = {v: k for k, v in CODE.items()}
EXPECTED_ROLE = {"CHK": "specialist", "MGR": "manager", "FIN": "finance", "LEG": "legal",
                 "EXE": "procurement", "REW": "requester", "AUD": "auditor"}

# форматирование
def n1(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")

def money(x):
    return f"{x:,.0f}".replace(",", " ")

def dt(ts, sec=False):
    return ts.strftime("%d.%m.%Y %H:%M:%S" if sec else "%d.%m.%Y %H:%M")

def short(uid):
    return str(uid)[:8]

def work_hours(a, b):
    """Часы между a и b, попавшие в рабочее время пн-пт 09:00-18:00 (без праздников и обеда)."""
    if pd.isna(a) or pd.isna(b) or b <= a:
        return 0.0
    total, day = 0.0, a.normalize()
    while day <= b:
        if day.weekday() < 5:
            s = max(a, day + pd.Timedelta(hours=9))
            e = min(b, day + pd.Timedelta(hours=18))
            if e > s:
                total += (e - s).total_seconds() / 3600
        day += pd.Timedelta(days=1)
    return total

# 1. чтение и проверка качества
ev = pd.read_csv(SRC, encoding="utf-8-sig")
ev["ts"] = pd.to_datetime(ev.Timestamp, utc=True).dt.tz_convert("Etc/GMT-3").dt.tz_localize(None)
ev["act"] = ev.ActivityName.map(CODE)
ev = ev.sort_values(["ProcessInstanceId", "EventIndex"]).reset_index(drop=True)

S = []   # строки сводки (записываются в файл и выводятся на экран только с --details)
def say(s=""):
    S.append(s)
    if DETAILS:
        print(s)

say("== Качество данных ==")
say(f"Событий: {len(ev)}, заявок: {ev.ProcessInstanceId.nunique()}, версий шаблона: {ev.TemplateVersion.nunique()}")
say(f"Дубли EventId: {ev.EventId.duplicated().sum()}; индекс без пропусков в каждой заявке: "
    f"{all(sorted(g.EventIndex) == list(range(1, len(g) + 1)) for _, g in ev.groupby('ProcessInstanceId'))}")
say(f"Время не убывает по EventIndex во всех заявках: "
    f"{all(g.ts.is_monotonic_increasing for _, g in ev.groupby('ProcessInstanceId'))}")
say(f"Тип заявки и сумма постоянны внутри заявки: "
    f"{(ev.groupby('ProcessInstanceId').Amount.nunique() == 1).all() and (ev.groupby('ProcessInstanceId').RequestType.nunique() == 1).all()}")
say(f"Часовые пояса во времени: {sorted(ev.Timestamp.str[-6:].unique())}")
off = ev[(ev.ts.dt.dayofweek >= 5) | (ev.ts.dt.hour < 9) | (ev.ts.dt.hour >= 18)]
say(f"События вне рабочего календаря (выходные/ночь): {len(off)}")
after = ev[ev.ts >= CUTOFF]
say(f"События после среза {CUTOFF:%d.%m.%Y}: {len(after)} в {after.ProcessInstanceId.nunique()} заявках "
    f"(последнее {dt(ev.ts.max(), True)}), хотя описание обещает их отсутствие")
init = ev[ev.EventType == "process_started"].set_index("ProcessInstanceId").UserId
say(f"Разных инициаторов заявок (UserId при старте): {init.nunique()} из {len(init)} заявок")
say(f"Пользователей с несколькими ролями: {(ev.dropna(subset=['UserId', 'Role']).groupby('UserId').Role.nunique() > 1).sum()}")

# 2. задания и процессы
proc = ev[ev.EventType == "process_started"].set_index("ProcessInstanceId")[["RequestType", "Amount", "ts"]]
proc = proc.rename(columns={"ts": "start"})
end = ev[ev.EventType == "process_completed"].set_index("ProcessInstanceId")[["Result", "ts"]]
proc["end_result"] = end.Result
proc["end_ts"] = end.ts
proc["initiator"] = init

cr = ev[ev.EventType == "task_created"][["ProcessInstanceId", "TaskId", "act", "ts", "EventIndex"]]
cr = cr.rename(columns={"ts": "t0", "EventIndex": "i0"})
cl = ev[ev.EventType == "task_completed"][["TaskId", "ts", "UserId", "Role", "Result"]].rename(columns={"ts": "t1"})
T = cr.merge(cl, on="TaskId", how="left").merge(proc[["RequestType", "Amount"]], left_on="ProcessInstanceId", right_index=True)
T = T.sort_values(["ProcessInstanceId", "i0"]).reset_index(drop=True)
T["closed"] = T.t1.notna()
T["cal_h"] = (T.t1 - T.t0).dt.total_seconds() / 3600
T["work_h"] = [work_hours(a, b) if pd.notna(b) else np.nan for a, b in zip(T.t0, T.t1)]
T["open_work_h"] = [work_hours(a, CUTOFF) if not c else np.nan for a, c in zip(T.t0, T.closed)]

LABEL = {"CHK": "проверка", "MGR": "руководитель", "FIN": "бюджет", "LEG": "юрист",
         "EXE": "исполнение", "REW": "доработка", "AUD": "внеплановая проверка"}

def route_token(r):
    s = LABEL[r.act]
    if not r.closed:
        return s + " [не закрыто]"
    if r.act == "MGR":
        s += {"accept": " (согласовал)", "return": " (вернул)", "reject": " (отклонил)"}[r.Result]
    if r.Role != EXPECTED_ROLE[r.act]:
        s += f" [роль {r.Role}]"
    return s

T["tok"] = T.apply(route_token, axis=1)
route = T.groupby("ProcessInstanceId").tok.agg(" → ".join)
proc["route"] = route
proc["n_ret"] = T[(T.act == "MGR") & (T.Result == "return")].groupby("ProcessInstanceId").size().reindex(proc.index).fillna(0).astype(int)
tasks_by_pid = {pid: g for pid, g in T.groupby("ProcessInstanceId")}

# 3. обычное поведение
say("\n== Обычное поведение ==")
stats = (T[T.closed].groupby(["act", "RequestType"]).work_h
         .agg(n="count", median="median", p90=lambda x: x.quantile(.9), p99=lambda x: x.quantile(.99), max="max").round(2))
if DETAILS:
    stats.to_csv(os.path.join(DET, "duration_stats.csv"), encoding="utf-8")
say("Рабочие часы между созданием и закрытием задания (медиана) по типам:")
say(stats["median"].unstack().to_string())

# модифицированный z-score по логарифму рабочих секунд внутри пары «этап x тип»
d = T[T.closed].copy()
d["lg"] = np.log((d.work_h * 3600).clip(lower=1))
key = [d.act, d.RequestType]
med = d.groupby(key).lg.transform("median")
mad = (d.lg - med).abs().groupby(key).transform("median")
d["M"] = 0.6745 * (d.lg - med) / mad
T = T.merge(d[["TaskId", "M"]], on="TaskId", how="left")
tasks_by_pid = {pid: g for pid, g in T.groupby("ProcessInstanceId")}   # обновляем: теперь в заданиях есть оценка M

normal = T[T.closed & (T.M.abs() <= Z_THR)]
say(f"Максимум |M| среди заданий, признанных обычными: {normal.M.abs().max():.2f}; "
    f"минимум M среди аномальных: {T[T.M.abs() > Z_THR].M.abs().min():.2f} (порог {Z_THR})")

# для сравнения: простое правило «Q3 + 3*IQR» по рабочим часам (без учёта формы распределения)
qg = T[T.closed].groupby(["act", "RequestType"]).work_h
fence = (qg.quantile(.75) + 3 * (qg.quantile(.75) - qg.quantile(.25))).rename("fence")
tk = T[T.closed].join(fence, on=["act", "RequestType"])
n_tk = int((tk.work_h > tk.fence).sum())
n_hi, n_lo = int((T.M > Z_THR).sum()), int((T.M < -Z_THR).sum())
extra = tk[(tk.work_h > tk.fence) & (tk.M.abs() <= Z_THR)]
say(f"Для сравнения: правило Q3+3*IQR отметило бы {n_tk} долгих заданий, из них {len(extra)} лишних (естественный верхний предел "
    f"распределения, значения {sorted(set(extra.work_h.round(2)))} раб. ч); робастная оценка M отмечает {n_hi} долгих и {n_lo} быстрых заданий")

variants = proc.groupby("route").size().sort_values(ascending=False).rename("n").to_frame()
variants["share_%"] = (variants.n / len(proc) * 100).round(1)
if DETAILS:
    variants.to_csv(os.path.join(DET, "route_variants.csv"), encoding="utf-8")
say(f"Вариантов маршрута: {len(variants)}; топ-5 покрывают {variants.n.head(5).sum()} заявок из {len(proc)}")
say(f"Число возвратов на доработку на заявку: {proc.n_ret.value_counts().sort_index().to_dict()}")

rows = []
def add(pid, typ, text):
    rows.append({"ProcessInstanceId": pid, "AnomalyType": typ, "Explanation": text})

# 4. правила
# R1. Нет согласования руководителем, хотя дальше идут бюджет/исполнение
TYPE1 = "Пропуск этапа: нет согласования руководителем"
with_mgr = sum(1 for pid, g in tasks_by_pid.items() if (g.act == "FIN").any() and (g.act == "MGR").any())
for pid, g in tasks_by_pid.items():
    if (g.act.isin(["FIN", "EXE"])).any() and not (g.act == "MGR").any():
        p = proc.loc[pid]
        chk = g[g.act == "CHK"].iloc[0]
        nxt = g[g.act == "FIN"].iloc[0]
        fin_txt = f"заявка завершена как {p.end_result}" if pd.notna(p.end_result) else "заявка не завершена"
        add(pid, TYPE1,
            f"Заявка {p.RequestType}, сумма {money(p.Amount)}. Проверка специалиста закрыта {dt(chk.t1)}, "
            f"следующим создано задание «Согласование бюджета» ({dt(nxt.t0)}), задания «Согласование руководителем» "
            f"в процессе нет совсем, при этом {fin_txt}. Обязательный этап «руководитель» пропущен; "
            f"у остальных {with_mgr} заявок, дошедших до бюджета, он есть. Маршрут: {p.route}."
            + (f" В этой же заявке проверка специалиста длилась {n1(chk.work_h)} раб. ч (отдельная строка про долгую проверку)."
               if chk.M > Z_THR else ""))

# R2. Исполнение закрыто раньше проверки бюджета (и юриста для договорной заявки)
TYPE2 = "Нарушение порядка: исполнение до проверки бюджета"
for pid, g in tasks_by_pid.items():
    ex = g[(g.act == "EXE") & g.closed]
    fi = g[(g.act == "FIN") & g.closed]
    if len(ex) and len(fi) and ex.t1.min() < fi.t1.max():
        e, f = ex.iloc[0], fi.iloc[0]
        lg = g[(g.act == "LEG") & g.closed]
        extra = ""
        if len(lg) and lg.iloc[0].t1 > e.t1:
            extra = f" Юридическая проверка договора закрыта ещё позже ({dt(lg.iloc[0].t1)})."
        p = proc.loc[pid]
        add(pid, TYPE2,
            f"Заявка {p.RequestType}, сумма {money(p.Amount)}. Закупщик закрыл «Исполнение заявки» {dt(e.t1)}, "
            f"а «Согласование бюджета» финансист закрыл только {dt(f.t1)}, то есть через {n1(work_hours(e.t1, f.t1))} раб. ч "
            f"после исполнения. По регламенту бюджет проверяется до исполнения.{extra} Маршрут: {p.route}.")

# R3. Этап закрыт ролью, которая не соответствует этапу (+ признак самосогласования)
TYPE3 = "Этап закрыт не той ролью: согласование выполнила роль requester"
for pid, g in tasks_by_pid.items():
    for _, r in g[g.closed].iterrows():
        exp = EXPECTED_ROLE.get(r.act)
        if exp and r.Role != exp:
            p = proc.loc[pid]
            n_ok = int(((T.act == r.act) & T.closed & (T.Role == exp)).sum())
            self_txt = (" Пользователь совпадает с инициатором заявки, то есть это самосогласование."
                        if r.UserId == p.initiator else
                        f" Пользователь {short(r.UserId)}… не является инициатором ({short(p.initiator)}…), но роль заявителя не вправе согласовывать.")
            dec = {"accept": "согласовал", "reject": "отклонил", "return": "вернул"}[r.Result]
            add(pid, TYPE3,
                f"Задание «{NAME[r.act]}» закрыто {dt(r.t1)} пользователем с ролью {r.Role} (а не {exp}), "
                f"результат: {r.Result} ({dec} заявку {p.RequestType} на {money(p.Amount)}). "
                f"В остальных {n_ok} закрытиях этого этапа роль всегда {exp}.{self_txt}")

# R4. Повторная проверка подряд без возврата и доработки
TYPE4 = "Повторная проверка без возврата на доработку"
n_normal_rechk = sum(1 for pid, g in tasks_by_pid.items() if (g.act == "CHK").sum() > 1 and (g.act == "REW").any())
for pid, g in tasks_by_pid.items():
    a = g.act.tolist()
    for i in range(len(a) - 1):
        if a[i] == "CHK" and a[i + 1] == "CHK":
            c1, c2 = g.iloc[i], g.iloc[i + 1]
            p = proc.loc[pid]
            add(pid, TYPE4,
                f"Задание «Проверка заявки» закрыто как accept {dt(c1.t1)}, и сразу создано второе такое же задание "
                f"({dt(c2.t0)}), закрытое {dt(c2.t1)}. Между ними нет ни возврата руководителем, ни доработки заявителем. "
                f"Во всех остальных {n_normal_rechk} заявках, где проверка повторяется, ей предшествуют возврат и доработка. "
                f"Заявка {p.RequestType}, сумма {money(p.Amount)}.")
            break

# R5. Внеплановая проверка аудитором: редкость сама по себе не нарушение, нужна ручная проверка
TYPE5 = "Внеплановая проверка аудитором (нужна ручная проверка)"
n_aud = sum(1 for g in tasks_by_pid.values() if (g.act == "AUD").any())
med_amt = proc.Amount.median()
for pid, g in tasks_by_pid.items():
    au = g[g.act == "AUD"]
    if len(au):
        p = proc.loc[pid]
        parts = []
        for _, r in au.iterrows():
            prev = LABEL[g[g.i0 < r.i0].iloc[-1].act]
            parts.append(f"после этапа «{prev}» (создана {dt(r.t0)}, длительность {n1(r.work_h)} раб. ч, auditor {short(r.UserId)}…)")
        add(pid, TYPE5,
            f"В заявке {len(au)} задания «Внеплановая проверка»: " + "; ".join(parts) + f". Такой этап есть только в {n_aud} заявках "
            f"из {len(proc)}. Тип {p.RequestType}, сумма {money(p.Amount)} (медиана по журналу {money(med_amt)}): по этим признакам заявка "
            f"не выделяется, поэтому причину проверки по данным установить нельзя, а редкость не доказывает ни нарушения, ни оправданности. "
            f"Нужна проверка документов контроля.")

# R6. Чрезмерное число возвратов
TYPE6 = "Чрезмерное число возвратов на доработку"
mx_norm = proc[proc.n_ret <= 1].n_ret.max()
med_tot = {}
for pid, p in proc[proc.end_result == "fulfilled"].iterrows():
    med_tot.setdefault(p.RequestType, []).append(work_hours(p.start, p.end_ts))
for pid, p in proc[proc.n_ret > mx_norm].iterrows():
    tot = work_hours(p.start, p.end_ts) if pd.notna(p.end_ts) else np.nan
    base = float(np.median(med_tot[p.RequestType]))
    fin = {"fulfilled": "в итоге исполнена", "rejected": "в итоге отклонена"}.get(p.end_result, "не завершена")
    add(pid, TYPE6,
        f"Руководитель возвращал заявку на доработку {p.n_ret} раз(а): цикл «возврат -> доработка -> проверка» повторён {p.n_ret} раз, {fin}. "
        f"В остальных заявках возвратов 0 ({(proc.n_ret == 0).sum()}) или 1 ({(proc.n_ret == 1).sum()}), значений 2-4 нет. "
        f"Рабочая длительность заявки {n1(tot)} ч против медианы {n1(base)} ч у исполненных заявок типа {p.RequestType}. "
        f"Сумма {money(p.Amount)}.")

# R7. Зависшая заявка: незакрытое задание ждёт дольше максимума закрытых заданий той же пары «этап x тип»
TYPE7 = "Зависшая заявка: нет решения руководителя"
closed_max = T[T.closed & (T.M.abs() <= Z_THR)].groupby(["act", "RequestType"]).work_h.max()
open_tasks = T[~T.closed]
ok_open = []
for _, r in open_tasks.iterrows():
    mx = closed_max[(r.act, r.RequestType)]
    if r.open_work_h > mx:
        add(r.ProcessInstanceId, TYPE7 if r.act == "MGR" else f"Зависшая заявка: нет закрытия этапа {r.act}",
            f"Задание «{NAME[r.act]}» создано {dt(r.t0)} и не закрыто на момент среза {CUTOFF:%d.%m.%Y}: ожидание "
            f"{(CUTOFF - r.t0).days} календарных дней ({n1(r.open_work_h, 0)} раб. ч). У закрытых заданий этого этапа для типа "
            f"{r.RequestType} максимум {n1(mx)} раб. ч, медиана {n1(stats.loc[(r.act, r.RequestType), 'median'])} раб. ч. "
            f"Сама открытость заявки не аномалия, но ожидание больше этого максимума в {n1(r.open_work_h / mx, 0)} раз. "
            f"Возможные причины (по данным не проверить): задание потеряно или назначено недоступному сотруднику. Сумма {money(r.Amount)}.")
    else:
        ok_open.append((r.ProcessInstanceId, r.act, dt(r.t0), n1(r.open_work_h, 1), n1(mx)))
say("\nОткрытые задания, НЕ признанные аномалией (ожидание не выше максимума закрытых): " + str(ok_open))

# R8. Аномально быстрые (все этапы за секунды) и аномально долгие проверки: |M| > порога
TYPE8 = "Мгновенное закрытие всех этапов"
TYPE9 = "Аномально долгая проверка заявки"
fast = T[T.closed & (T.M < -Z_THR)]
slow = T[T.closed & (T.M > Z_THR)]
fast_pids = set(fast.ProcessInstanceId)
_o = T[T.closed & ~T.ProcessInstanceId.isin(fast_pids)]
min_other = (_o.t1 - _o.t0).dt.total_seconds().min()
for pid in sorted(fast_pids):
    g = tasks_by_pid[pid]
    p = proc.loc[pid]
    secs = (g.t1 - g.t0).dt.total_seconds()
    parts = ", ".join(f"{a} {int(s)} с" for a, s in zip(g.act, secs))
    add(pid, TYPE8,
        f"Все {len(g)} человеческих задания закрыты за {int(secs.min())}-{int(secs.max())} секунд: {parts}. В остальных заявках "
        f"самое быстрое закрытие задания {int(min_other)} с, медианы этапов измеряются минутами и часами. "
        f"Модифицированный z-score по логарифму длительности у каждого из этих заданий не выше {n1(g.M.max())} "
        f"при пороге -{n1(Z_THR)}. Похоже на автоматическое или формальное закрытие без реальной проверки. "
        f"Заявка {p.RequestType}, сумма {money(p.Amount)}, завершена как {p.end_result}.")
for _, r in slow.iterrows():
    sub = T[(T.act == r.act) & (T.RequestType == r.RequestType) & T.closed & (T.M.abs() <= Z_THR)].work_h
    add(r.ProcessInstanceId, TYPE9,
        f"Задание «Проверка заявки» (тип {r.RequestType}) создано {dt(r.t0)}, закрыто {dt(r.t1)}: {n1(r.cal_h)} календарных ч = "
        f"{n1(r.work_h)} рабочих ч. Медиана для этого типа {n1(sub.median(), 2)} раб. ч, максимум среди обычных заданий {n1(sub.max(), 2)} раб. ч; "
        f"длительность больше этого максимума в {n1(r.work_h / sub.max(), 0)} раз, оценка M = {n1(r.M)} при пороге {n1(Z_THR)}. "
        f"Выходные и нерабочие часы уже вычтены, поэтому задержка остаётся необъяснённой."
        + (" В этой же заявке нет согласования руководителем (отдельная строка)." if not (tasks_by_pid[r.ProcessInstanceId].act == "MGR").any() else ""))

# 5. запись и проверка
res = pd.DataFrame(rows, columns=["ProcessInstanceId", "AnomalyType", "Explanation"]).drop_duplicates()
res = res.sort_values(["AnomalyType", "ProcessInstanceId"]).reset_index(drop=True)
path = os.path.join(OUT, "anomalies.csv")
res.to_csv(path, index=False, encoding="utf-8")

chk = pd.read_csv(path, encoding="utf-8")
assert list(chk.columns) == ["ProcessInstanceId", "AnomalyType", "Explanation"]
assert chk.ProcessInstanceId.isin(proc.index).all(), "есть несуществующие идентификаторы"
assert not chk.duplicated().sum(), "есть дубли строк"

say("\n== Результат ==")
say(f"Строк в anomalies.csv: {len(chk)}, различных заявок: {chk.ProcessInstanceId.nunique()} из {len(proc)}")
say(chk.groupby("AnomalyType").agg(строк=("ProcessInstanceId", "size"), заявок=("ProcessInstanceId", "nunique")).to_string())
multi = chk.groupby("ProcessInstanceId").size()
say(f"Заявок с двумя отклонениями: {(multi > 1).sum()}")

# связана ли сумма заявки с отклонениями
am = proc.Amount.groupby(proc.index.isin(chk.ProcessInstanceId)).mean()
say(f"\nСредняя сумма заявки: обычные {am[False]:,.0f}, с отклонением {am[True]:,.0f} (отношение {am[True] / am[False]:.2f})")

# проверки правил, которые ничего не нашли (нужны отчёту как «проверено, нарушений нет»)
say("\n== Правила без срабатываний ==")
say(f"Договорная заявка исполнена без юридической проверки: "
    f"{sum(1 for pid, g in tasks_by_pid.items() if proc.loc[pid].RequestType == 'contract' and (g.act == 'EXE').any() and not (g.act == 'LEG').any())}")
say(f"Юридическая проверка в недоговорной заявке: "
    f"{sum(1 for pid, g in tasks_by_pid.items() if proc.loc[pid].RequestType != 'contract' and (g.act == 'LEG').any())}")
say(f"Бюджет раньше руководителя (FIN до первого успешного MGR): "
    f"{sum(1 for pid, g in tasks_by_pid.items() if (g.act == 'FIN').any() and (g.act == 'MGR').any() and g[g.act == 'FIN'].t0.min() < g[(g.act == 'MGR') & (g.Result == 'accept')].t1.min())}")
say(f"Задания после process_completed: "
    f"{sum(1 for pid, g in tasks_by_pid.items() if pd.notna(proc.loc[pid].end_ts) and (g.t0 > proc.loc[pid].end_ts).any())}")
say(f"Крайние суммы (|z| по логарифму > 3): {int((((np.log(proc.Amount) - np.log(proc.Amount).mean()) / np.log(proc.Amount).std()).abs() > 3).sum())} "
    f"заявки, маршрут обычный, в список не включены")

if DETAILS:
    with open(os.path.join(DET, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(S))

# единственное, что программа сообщает по умолчанию
print(f"Готово: {len(chk)} отклонений в {chk.ProcessInstanceId.nunique()} заявках. Результат в: {path}")
