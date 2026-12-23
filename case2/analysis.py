#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Кейс 2. Восстановление процесса закупки по журналу событий.

Запуск:   python analysis.py   (журнал берётся из data/students.csv)
          или: python analysis.py путь_к_students.csv папка_результатов
Нужно:    Python 3.9+, pandas.
Результат: три файла в папке results:
           variants.csv            таблица полных вариантов выполнения
           student_transitions.csv пары непосредственно следующих активностей
           schema.svg              схема процесса


Как программа рассуждает:
  1. Читает журнал и упорядочивает события каждой заявки по числовому EventIndex.
  2. Каждая заявка даёт маршрут: список названий активностей. Одинаковые маршруты образуют варианты.
  3. Соседние активности маршрутов дают переходы; считаем, сколько заявок прошло по каждому.
  4. Для каждой развилки проверяет, чем она объясняется: результатом задания или суммой заявки.
  5. Раскладывает активности по слоям (сверху вниз) и рисует схему со стрелками и частотами.
"""
import math
import os
import sys
import warnings
from collections import Counter, defaultdict
from xml.sax.saxutils import escape

import pandas as pd

warnings.simplefilter("ignore")   # чтобы в консоли не появлялось ничего лишнего

try:
    sys.stdout.reconfigure(encoding="utf-8")   # чтобы русский текст не ломался в консоли Windows
except Exception:
    pass

# ---------------------------------------------------------------- пути и режим запуска
# Рядом со скриптом лежат папки data (журнал) и results (результат). Пути считаются от места скрипта,
# поэтому проект можно скачать куда угодно и запустить без правок.
DETAILS = "--details" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--details"]
BASE = os.path.dirname(os.path.abspath(__file__))
if ARGS:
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

S = []


def say(text=""):
    S.append(text)
    if DETAILS:
        print(text)


def pct(x, total):
    return f"{x / total * 100:.1f}".replace(".", ",") + " %"


# 1. чтение и проверка журнала
ev = pd.read_csv(SRC, encoding="utf-8-sig")
ev = ev.sort_values(["ProcessInstanceId", "EventIndex"]).reset_index(drop=True)
ev["ts"] = pd.to_datetime(ev.Timestamp, utc=True)

cases = ev.groupby("ProcessInstanceId", sort=True)
N = cases.ngroups

say("== Качество данных ==")
say(f"Событий: {len(ev)}, заявок: {N}, версий шаблона: {ev.TemplateVersion.nunique()}")
say(f"Дубли EventId: {ev.EventId.duplicated().sum()}")
say("Индекс событий идёт без пропусков в каждой заявке: "
    f"{all(list(g.EventIndex) == list(range(1, len(g) + 1)) for _, g in cases)}")
say(f"Время не убывает внутри заявки: {all(g.ts.is_monotonic_increasing for _, g in cases)}")
say(f"Сумма постоянна внутри заявки: {(cases.Amount.nunique() == 1).all()}")
say("Каждая активность соответствует одному ActivityId: "
    f"{(ev.groupby('ActivityName').ActivityId.nunique() == 1).all()}")
say("Типы событий: " + ", ".join(f"{k}={v}" for k, v in ev.EventType.value_counts().items()))

# 2. маршруты и варианты
routes = {pid: g.ActivityName.tolist() for pid, g in cases}
amount = cases.Amount.first()

variant_counts = Counter(" > ".join(r) for r in routes.values())
variants = pd.DataFrame(
    [(f"V{i}", route, n, round(n / N, 4)) for i, (route, n) in
     enumerate(sorted(variant_counts.items(), key=lambda kv: (-kv[1], kv[0])), 1)],
    columns=["Variant", "Route", "NumberOfCases", "Share"],
)
variants.to_csv(os.path.join(OUT, "variants.csv"), index=False, encoding="utf-8")

# 3. переходы между активностями
edge_cnt = Counter()
for r in routes.values():
    for a, b in zip(r, r[1:]):
        edge_cnt[(a, b)] += 1

order_seen = {}
for r in routes.values():
    for a in r:
        order_seen.setdefault(a, len(order_seen))
transitions = sorted(edge_cnt, key=lambda e: (-edge_cnt[e], order_seen[e[0]], order_seen[e[1]]))
pd.DataFrame(transitions, columns=["SourceActivity", "TargetActivity"]).to_csv(
    os.path.join(OUT, "student_transitions.csv"), index=False, encoding="utf-8")

# 4. что за активности
activities = sorted({a for e in edge_cnt for a in e} | {a for r in routes.values() for a in r},
                    key=lambda a: order_seen[a])
start_cnt = Counter(r[0] for r in routes.values())
end_cnt = Counter(r[-1] for r in routes.values())
succ = defaultdict(list)
for (a, b) in transitions:
    succ[a].append(b)
pred = defaultdict(list)
for (a, b) in transitions:
    pred[b].append(a)

role_of = ev.groupby("ActivityName").Role.agg(lambda s: s.value_counts().index[0]).to_dict()
cases_with = Counter(a for r in routes.values() for a in set(r))
runs = Counter(a for r in routes.values() for a in r)
results = ev.groupby("ActivityName").Result.agg(lambda s: s.dropna().value_counts().to_dict()).to_dict()
max_rep = {a: max(Counter(r)[a] for r in routes.values() if a in r) for a in activities}

say("\n== Активности ==")
act_table = pd.DataFrame({
    "Activity": activities,
    "Role": [role_of[a] for a in activities],
    "CasesWithActivity": [cases_with[a] for a in activities],
    "Share": [round(cases_with[a] / N, 4) for a in activities],
    "Executions": [runs[a] for a in activities],
    "MaxRepeatsInCase": [max_rep[a] for a in activities],
    "Starts": [start_cnt[a] for a in activities],
    "Ends": [end_cnt[a] for a in activities],
})
say(act_table.to_string(index=False))

say("\n== Начало и окончания ==")
say("Начинают: " + ", ".join(f"{a} ({n})" for a, n in start_cnt.items()))
say("Заканчивают: " + ", ".join(f"{a} ({n}, {pct(n, N)})" for a, n in end_cnt.most_common()))

say("\n== Переходы (сколько заявок прошло) ==")
for (a, b) in transitions:
    say(f"{a} -> {b}: {edge_cnt[(a, b)]}")

# результат источника на каждом переходе (accept / return / reject / cancel ...)
edge_result = defaultdict(Counter)
for pid, g in cases:
    names = g.ActivityName.tolist()
    res = g.Result.tolist()
    for i in range(len(names) - 1):
        edge_result[(names[i], names[i + 1])][res[i] if isinstance(res[i], str) else ""] += 1

# 5. развилки: чем объясняется выбор
def nice_between(lo, hi):
    """Самое «круглое» число в промежутке (lo, hi]."""
    for step in (100000, 50000, 10000, 5000, 1000, 500, 100, 10, 1):
        cand = math.floor(lo / step) * step + step
        if lo < cand <= hi:
            return cand
    return None


say("\n== Развилки ==")
amount_rule = {}      # (источник, цель) -> ("ge" | "lt", порог)
for a in activities:
    outs = succ.get(a, [])
    if len(outs) < 2:
        continue
    say(f"{a}: {len(outs)} исходов")
    by_target = {t: [amount[pid] for pid, r in routes.items()
                     if any(x == a and y == t for x, y in zip(r, r[1:]))] for t in outs}
    for t in outs:
        res_dist = dict(edge_result[(a, t)])
        say(f"   -> {t}: {edge_cnt[(a, t)]} заявок; результат источника: {res_dist}; "
            f"сумма {min(by_target[t]):,.0f}..{max(by_target[t]):,.0f}".replace(",", " "))
    for t1 in outs:
        for t2 in outs:
            if t1 == t2 or len(by_target[t1]) < 10 or len(by_target[t2]) < 10:
                continue
            if min(by_target[t1]) > max(by_target[t2]):       # суммы не пересекаются: есть порог
                thr = nice_between(max(by_target[t2]), min(by_target[t1]))
                if thr is not None:
                    amount_rule[(a, t1)] = ("ge", thr)
                    amount_rule[(a, t2)] = ("lt", thr)
                    exc = sum(1 for v in by_target[t1] if v < thr) + sum(1 for v in by_target[t2] if v >= thr)
                    say(f"   Порог по сумме для «{a}»: >= {thr:,.0f} -> {t1}; < {thr:,.0f} -> {t2}; "
                        f"исключений: {exc}".replace(",", " "))
big = amount[amount >= next(iter(amount_rule.values()))[1]] if amount_rule else None
if big is not None:
    say(f"Заявок с суммой не меньше порога: {len(big)}; из них дошли до дополнительного шага: "
        f"{sum(1 for pid in big.index if any(x == k[0] and y == k[1] for k, v in amount_rule.items() if v[0] == 'ge' for x, y in zip(routes[pid], routes[pid][1:])))}")

# 6. возвраты и повторы
say("\n== Возвраты и повторы ==")
loop_acts = [a for a in activities if max_rep[a] > 1]
say("Активности, которые повторяются внутри заявки (максимум раз): " +
    ", ".join(f"{a} ({max_rep[a]})" for a in loop_acts))
rework = [a for a in activities if any(b in loop_acts and order_seen[b] < order_seen[a] for b in succ.get(a, []))]
for a in rework:
    cnt = Counter(r.count(a) for r in routes.values())
    say(f"Число выполнений «{a}» в заявке: " + ", ".join(f"{k}: {v}" for k, v in sorted(cnt.items())))
rw_cases = [pid for pid, r in routes.items() if any(a in r for a in rework)]
say(f"Заявок с возвратом: {len(rw_cases)}; их итоги: "
    f"{dict(Counter(routes[pid][-1] for pid in rw_cases))}")

# 7. что допускает «граф следующих действий»
say("\n== Граф непосредственно следующих действий против журнала ==")
terminals = [a for a in activities if a not in succ]
start_act = start_cnt.most_common(1)[0][0]
paths = []


def dfs(path, cnt):
    last = path[-1]
    if last not in succ:
        paths.append(list(path))
        return
    for nxt in succ[last]:
        if cnt[nxt] + 1 <= max_rep[nxt]:
            cnt[nxt] += 1
            path.append(nxt)
            dfs(path, cnt)
            path.pop()
            cnt[nxt] -= 1


c0 = Counter()
c0[start_act] = 1
dfs([start_act], c0)
unobserved = [" > ".join(p) for p in paths if " > ".join(p) not in variant_counts]
say(f"Маршрутов, которые допускает граф при тех же пределах повторов: {len(paths)}; "
    f"в журнале встретилось: {len(variant_counts)}; не встретились: {len(unobserved)}")
for u in unobserved:
    say("   не наблюдался: " + u)

# 8. схема (SVG)
ROLE_FILL = {"system": "#ECEFF1", "specialist": "#DCEBFA", "manager": "#DDF3E3", "finance": "#FDEBD3",
             "director": "#EBDDF6", "procurement": "#D5F0EF", "requester": "#FFF6C9"}
ROLE_RU = {"system": "система", "specialist": "специалист", "manager": "руководитель", "finance": "финансист",
           "director": "директор", "procurement": "закупщик", "requester": "заявитель"}
END_FILL = {"fulfilled": "#C8E6C9", "rejected": "#FFCDD2", "cancelled": "#FFE0B2"}
RESULT_RU = {"accept": "принято", "return": "возврат", "reject": "отказ", "cancel": "отмена"}
FALLBACK_FILL = ["#E8EAF6", "#F3E5F5", "#E0F2F1", "#FBE9E7", "#F1F8E9"]

# 8.1. слои: длиннейший путь от начала без обратных рёбер
state = {}
back = set()


def find_back(u):
    state[u] = 1
    for v in sorted(succ.get(u, []), key=lambda x: -edge_cnt[(u, x)]):
        if state.get(v) == 1:
            back.add((u, v))
        elif v not in state:
            find_back(v)
    state[u] = 2


find_back(start_act)
rank = {a: 0 for a in activities}
for _ in range(len(activities)):
    for (a, b) in transitions:
        if (a, b) not in back and rank[b] < rank[a] + 1:
            rank[b] = rank[a] + 1

# 8.2. колонки: главный маршрут по центру, возвраты и допшаги слева, редкие исходы справа
main_route = []
for a in variants.iloc[0].Route.split(" > "):
    if a not in main_route:
        main_route.append(a)
col = {a: 0 for a in main_route}
occupied = {(rank[a], 0) for a in main_route}
side_terms = [a for a in activities if a not in col and a in terminals]
side_mid = [a for a in activities if a not in col and a not in terminals]
for a in sorted(side_mid, key=lambda x: rank[x]):
    c = -1
    while (rank[a], c) in occupied:
        c -= 1
    col[a] = c
    occupied.add((rank[a], c))
earliest_src = {a: min(rank[p] for p in pred[a]) for a in side_terms}
for i, a in enumerate(sorted(side_terms, key=lambda x: (-earliest_src[x], order_seen[x])), 1):
    col[a] = i
    occupied.add((rank[a], i))

# 8.3. размеры и координаты
BW, BH, GX, GY = 176, 96, 44, 62
LEFT_MARGIN, TOP = 40, 76
cmin, cmax = min(col.values()), max(col.values())
rmax = max(rank.values())
X0 = LEFT_MARGIN + 36
width = X0 + (cmax - cmin + 1) * BW + (cmax - cmin) * GX + 30
height = TOP + (rmax + 1) * BH + rmax * GY + 36


def cx(a):
    return X0 + (col[a] - cmin) * (BW + GX) + BW / 2


def ytop(a):
    return TOP + rank[a] * (BH + GY)


def wrap(text, limit):
    lines, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > limit:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    return lines


def fmt_int(n):
    return f"{n:,}".replace(",", " ")


svg = []
FONT = "Arial, 'Liberation Sans', 'DejaVu Sans', sans-serif"
svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           f'font-family="{FONT}">')
svg.append('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" '
           'markerWidth="12" markerHeight="12" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#37474F"/></marker></defs>')
svg.append(f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>')
svg.append(f'<text x="{LEFT_MARGIN}" y="34" font-size="20" font-weight="700" fill="#263238">'
           f'Восстановленный процесс закупки: {N} заявок, {len(variant_counts)} вариантов</text>')
svg.append(f'<text x="{LEFT_MARGIN}" y="56" font-size="12" fill="#546E7A">'
           f'Схема построена по журналу: блоки — активности, стрелки — наблюдаемые переходы, числа — сколько раз выполнен переход</text>')

edge_svg, label_svg = [], []
x_margin = LEFT_MARGIN - 12


def edge_label(a, b):
    """Подпись стрелки: условие и число заявок."""
    n = edge_cnt[(a, b)]
    rule = amount_rule.get((a, b))
    if rule:
        cond = ("≥ " if rule[0] == "ge" else "< ") + fmt_int(rule[1])
    else:
        res = edge_result[(a, b)]
        top = res.most_common(1)[0][0] if res else ""
        cond = RESULT_RU.get(top, "") if len(res) == 1 else ""
    return f"{cond} · {n}" if cond else f"{n}"


def add_label(x, y, text, anchor):
    w = len(text) * 6.6 + 8
    rx = x - w if anchor == "end" else x
    label_svg.append(f'<rect x="{rx - 2:.1f}" y="{y - 13:.1f}" width="{w:.1f}" height="17" fill="#FFFFFF" fill-opacity="0.9"/>')
    label_svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="12" text-anchor="{anchor}" fill="#263238">{escape(text)}</text>')


for (a, b) in transitions:
    n = edge_cnt[(a, b)]
    sw = 1.3 + 3.2 * math.sqrt(n / N)
    style = f'fill="none" stroke="#37474F" stroke-width="{sw:.1f}" marker-end="url(#arr)"'
    label = edge_label(a, b)
    if (a, b) in back:
        y_a = ytop(a) + BH / 2
        y_b = ytop(b) + BH / 2
        pts = [(cx(a) - BW / 2, y_a), (x_margin, y_a), (x_margin, y_b), (cx(b) - BW / 2, y_b)]
        add_label(cx(b) - BW / 2 - 8, y_b - 6, "после доработки · " + str(n), "end")
    elif col[a] == col[b]:
        pts = [(cx(a), ytop(a) + BH), (cx(b), ytop(b))]
        ly = ytop(a) + BH + GY * 0.74 if rank[b] - rank[a] == 1 else ytop(a) + BH + GY / 2 + 4
        add_label(cx(a) + 10, ly, label, "start")
    else:
        bus = ytop(a) + BH + GY / 2
        pts = [(cx(a), ytop(a) + BH), (cx(a), bus), (cx(b), bus), (cx(b), ytop(b))]
        if cx(b) > cx(a):
            add_label(cx(b) - 8, bus - 6, label, "end")
        else:
            add_label(cx(b) + 8, bus - 6, label, "start")
    d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    edge_svg.append(f'<path d="{d}" {style} stroke-linejoin="round"/>')
svg.extend(edge_svg)

# узлы
role_list = []
for a in activities:
    role = role_of[a]
    if role not in role_list:
        role_list.append(role)
fallback = {}
for a in activities:
    x0, y0 = cx(a) - BW / 2, ytop(a)
    is_end = a in terminals
    is_start = start_cnt.get(a, 0) == N
    res_vals = list(results.get(a, {}))
    if is_end and res_vals and res_vals[0] in END_FILL:
        fill = END_FILL[res_vals[0]]
    else:
        role = role_of[a]
        if role in ROLE_FILL:
            fill = ROLE_FILL[role]
        else:
            fallback.setdefault(role, FALLBACK_FILL[len(fallback) % len(FALLBACK_FILL)])
            fill = fallback[role]
    stroke = "#1B5E20" if is_start else "#455A64"
    sw = 2.6 if (is_start or is_end) else 1.4
    rx = 30 if (is_start or is_end) else 8
    svg.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{BW}" height="{BH}" rx="{rx}" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="{sw}"/>')
    lines = wrap(a, 17)[:2]
    extra = runs[a] > cases_with[a]
    block = 17 * len(lines) + 4 + 15 + 15 + (14 if extra else 0)
    ty = y0 + (BH - block) / 2 + 13
    for ln in lines:
        svg.append(f'<text x="{cx(a):.1f}" y="{ty:.1f}" font-size="14" font-weight="700" text-anchor="middle" fill="#212121">{escape(ln)}</text>')
        ty += 17
    ty += 4
    role_txt = ROLE_RU.get(role_of[a], role_of[a])
    if is_start:
        role_txt = "начало · " + role_txt
    elif is_end:
        role_txt = "окончание"
    svg.append(f'<text x="{cx(a):.1f}" y="{ty:.1f}" font-size="12" text-anchor="middle" fill="#455A64">{escape(role_txt)}</text>')
    ty += 15
    if is_end:
        info = f"{fmt_int(end_cnt[a])} заявок ({pct(end_cnt[a], N)})"
    else:
        info = f"в {fmt_int(cases_with[a])} заявках ({pct(cases_with[a], N)})"
    svg.append(f'<text x="{cx(a):.1f}" y="{ty:.1f}" font-size="12" text-anchor="middle" fill="#455A64">{escape(info)}</text>')
    if extra:
        ty += 14
        svg.append(f'<text x="{cx(a):.1f}" y="{ty:.1f}" font-size="12" text-anchor="middle" fill="#455A64">'
                   f'выполнений: {fmt_int(runs[a])}</text>')

svg.extend(label_svg)

# легенда: справа внизу, если там свободно, иначе под схемой
role_rows = [r for r in role_list if r in ROLE_FILL or r in fallback]
leg_h = 30 + 18 + 20 * len(role_rows) + 26 + 4 * 16 + 14
leg_w = 360
free_right = all(not (col[a] > 0 and rank[a] >= rmax - 2) for a in activities) and cmax > 0
leg_x = X0 + (cmax - cmin + 1) * BW + (cmax - cmin) * GX - leg_w
leg_y = TOP + (rmax + 1) * BH + rmax * GY - leg_h
if not free_right:
    leg_x, leg_y = LEFT_MARGIN, height
    height += leg_h + 20
    svg[0] = svg[0].replace(f'height="{height - leg_h - 20}"', f'height="{height}"').replace(
        f'viewBox="0 0 {width} {height - leg_h - 20}"', f'viewBox="0 0 {width} {height}"')
    svg[2] = f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>'
leg = [f'<g transform="translate({leg_x:.1f},{leg_y:.1f})">',
       f'<rect width="{leg_w}" height="{leg_h}" rx="8" fill="#FAFAFA" stroke="#B0BEC5"/>',
       '<text x="14" y="24" font-size="14" font-weight="700" fill="#263238">Обозначения</text>',
       '<text x="14" y="44" font-size="12" fill="#263238">Блок — действие, цвет — роль исполнителя:</text>']
yy = 64
for role in role_rows:
    fill = ROLE_FILL.get(role, fallback.get(role))
    leg.append(f'<rect x="14" y="{yy - 12}" width="22" height="14" rx="3" fill="{fill}" stroke="#455A64"/>')
    leg.append(f'<text x="46" y="{yy}" font-size="12" fill="#263238">{escape(ROLE_RU.get(role, role))}</text>')
    yy += 20
leg.append(f'<rect x="14" y="{yy - 12}" width="22" height="14" rx="7" fill="{END_FILL["fulfilled"]}" stroke="#1B5E20" stroke-width="2"/>')
leg.append(f'<text x="46" y="{yy}" font-size="12" fill="#263238">овал — начало или окончание процесса</text>')
yy += 26
for line in ("Число у стрелки — сколько раз выполнен переход,",
             "слово рядом — результат действия или условие по сумме.",
             "Чем толще стрелка, тем чаще переход. Несколько стрелок",
             "из одного блока — развилка: выбирается один исход."):
    leg.append(f'<text x="14" y="{yy}" font-size="12" fill="#263238">{escape(line)}</text>')
    yy += 16
leg.append("</g>")
svg.extend(leg)
svg.append("</svg>")
with open(os.path.join(OUT, "schema.svg"), "w", encoding="utf-8") as f:
    f.write("\n".join(svg))

# 9. подробности (только с --details)
if DETAILS:
    act_table.to_csv(os.path.join(DET, "activities.csv"), index=False, encoding="utf-8")
    pd.DataFrame([(a, b, edge_cnt[(a, b)]) for (a, b) in transitions],
                 columns=["Source", "Target", "Cases"]).to_csv(os.path.join(DET, "edges.csv"), index=False, encoding="utf-8")
    with open(os.path.join(DET, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(S))

# 10. проверка результата
chk = pd.read_csv(os.path.join(OUT, "variants.csv"), encoding="utf-8")
assert list(chk.columns) == ["Variant", "Route", "NumberOfCases", "Share"]
assert chk.NumberOfCases.sum() == N, "варианты должны охватывать все заявки"
assert abs(chk.Share.sum() - 1) < 1e-3
tr = pd.read_csv(os.path.join(OUT, "student_transitions.csv"), encoding="utf-8")
assert list(tr.columns) == ["SourceActivity", "TargetActivity"] and not tr.duplicated().any()

print(f"Готово: {len(chk)} вариантов, {len(tr)} переходов. "
      f"Результат в файлах variants.csv, student_transitions.csv и schema.svg в папке "
      f"{os.path.basename(os.path.abspath(OUT))}")
