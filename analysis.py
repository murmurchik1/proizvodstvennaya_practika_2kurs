#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Кейс 3. Продуктовые гипотезы по данным подписочного VPN-сервиса.

Запуск:   python analysis.py
Нужно:    Python 3.9+, pandas, numpy. Дамп базы лежит в папке data (см. README.md).
Результат: папка results:
           metrics.csv   все числа проверок гипотез (Hypothesis, Metric, Value, Note)
           tables/       таблицы к гипотезам
           charts/       графики (SVG)
Больше программа ничего не выводит.
Необязательно: python analysis.py --details выводит ход работы по этапам;
               python analysis.py --no-cache пересчитывает всё заново (иначе промежуточные
               результаты этапов хранятся в папке .cache и ускоряют повторный запуск).

Структура файла:
  1. доступ к данным (поиск файлов дампа, чтение без заголовков по описанию таблиц из папки schema)
  2. этапы чтения больших таблиц (каждый возвращает небольшой итог)
  3. проверка гипотез H1-H8
  4. запись результатов
"""
import hashlib
import io
import json
import math
import os
import pickle
import re
import sys
import time
import warnings
import zipfile
from collections import Counter, defaultdict
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ================================================================ 0. пути и режимы
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
SCHEMA = os.path.join(BASE, "schema")
OUT = os.path.join(BASE, "results")
CACHE = os.path.join(BASE, ".cache")
DETAILS = "--details" in sys.argv
USE_CACHE = "--no-cache" not in sys.argv
ONLY = None
for a in sys.argv[1:]:
    if a.startswith("--stages="):                 # служебный режим: посчитать только указанные этапы
        ONLY = a.split("=", 1)[1].split(",")
VERSION = "3"
T0 = time.time()


def log(text):
    if DETAILS:
        print(f"[{time.time() - T0:6.0f} с] {text}", flush=True)


class MissingData(Exception):
    pass


# ================================================================ 1. доступ к данным
def schema_cols(table):
    path = os.path.join(SCHEMA, table + ".csv")
    if not os.path.exists(path):
        raise MissingData(f"нет описания таблицы {table} в папке schema")
    with open(path, encoding="utf-8-sig") as f:
        return f.readline().strip().split(";")


_FILES = None


def all_files():
    global _FILES
    if _FILES is None:
        res = []
        if os.path.isdir(DATA):
            for root, dirs, files in os.walk(DATA):
                dirs[:] = sorted(d for d in dirs if d.lower() not in ("db_structure", "schema"))
                for f in sorted(files):
                    if f.lower().endswith((".csv", ".zip")):
                        res.append(os.path.join(root, f))
        _FILES = res
    return _FILES


def is_structure_file(path, table):
    """Файл описания таблицы: маленький, содержит только строку с названиями колонок."""
    try:
        if os.path.getsize(path) > 20000:
            return False
        with open(path, encoding="utf-8-sig") as f:
            first = f.readline().strip().split(";")
        return first == schema_cols(table)
    except Exception:
        return False


def table_sources(table):
    """Список (файл, имя внутри архива или None) с данными таблицы. Месячные файлы логов собираются вместе."""
    res, seen = [], set()
    for p in all_files():
        stem = os.path.splitext(os.path.basename(p))[0].lower()
        if not (stem == table or (table == "user_connection_logs" and stem.startswith("user_connection_logs_"))):
            continue
        if p.lower().endswith(".csv"):
            if is_structure_file(p, table):
                continue
            key = os.path.basename(p).lower()
            if key not in seen:
                seen.add(key)
                res.append((p, None))
        else:
            with zipfile.ZipFile(p) as z:
                for info in z.infolist():
                    if info.filename.lower().endswith(".csv"):
                        key = os.path.basename(info.filename).lower()
                        if key not in seen:
                            seen.add(key)
                            res.append((p, info.filename))
    return res


def source_signature(table):
    if table == "__zips__":
        return [(os.path.basename(p), os.path.getsize(p)) for p in all_files() if p.lower().endswith(".zip")]
    sig = []
    for p, m in table_sources(table):
        sig.append((os.path.basename(p), m, os.path.getsize(p)))
    return sig


class _Open:
    def __init__(self, path, member):
        self.path, self.member, self.z, self.f = path, member, None, None

    def __enter__(self):
        if self.member is None:
            self.f = open(self.path, "rb")
        else:
            self.z = zipfile.ZipFile(self.path)
            self.f = self.z.open(self.member)
        return self.f

    def __exit__(self, *a):
        self.f.close()
        if self.z:
            self.z.close()


def read_table(table, usecols=None, chunksize=1_000_000):
    cols = schema_cols(table)
    srcs = table_sources(table)
    if not srcs:
        raise MissingData(table)
    for path, member in srcs:
        with _Open(path, member) as f:
            first = f.readline().decode("utf-8-sig", "replace").strip().split(";")
        has_header = len(first) > 1 and first[0] == cols[0] and first[1] == cols[1]
        with _Open(path, member) as f:
            reader = pd.read_csv(f, sep=";", header=0 if has_header else None, names=cols, usecols=usecols,
                                 dtype=str, keep_default_na=False, quotechar='"', encoding="utf-8-sig",
                                 chunksize=chunksize)
            for ch in reader:
                yield ch


def read_small(table, usecols=None):
    parts = list(read_table(table, usecols=usecols))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=usecols or schema_cols(table))


# ----------------------------------------------------------------- кэш этапов
def stage(name, tables):
    def deco(fn):
        def wrapper(*args):
            sig = hashlib.md5(repr((VERSION, name, [source_signature(t) for t in tables])).encode()).hexdigest()
            path = os.path.join(CACHE, f"{name}.pkl")
            if USE_CACHE and os.path.exists(path):
                try:
                    with open(path, "rb") as f:
                        s, obj = pickle.load(f)
                    if s == sig:
                        log(f"этап {name}: из кэша")
                        return obj
                except Exception:
                    pass
            log(f"этап {name}: расчёт")
            obj = fn(*args)
            if USE_CACHE:
                os.makedirs(CACHE, exist_ok=True)
                with open(path, "wb") as f:
                    pickle.dump((sig, obj), f, protocol=4)
            log(f"этап {name}: готово")
            return obj
        wrapper.__name__ = fn.__name__
        return wrapper
    return deco


# ================================================================ 2. этапы чтения данных
BASE_DAY = pd.Timestamp("2025-01-01")


def to_int(s):
    return pd.to_numeric(s, errors="coerce")


@stage("users", ["users"])
def st_users():
    parts = []
    use = ["id", "email", "role", "created_at", "trial_used_at", "referrer_user_id", "deleted_at", "is_was_guest"]
    for ch in read_table("users", usecols=use, chunksize=500_000):
        uid = to_int(ch.id)
        ok = uid.notna()
        ch = ch[ok]
        parts.append(pd.DataFrame({
            "uid": uid[ok].astype("int64").values,
            "role": ch.role.values,
            "created": pd.to_datetime(ch.created_at.str[:19], errors="coerce").values,
            "trial": pd.to_datetime(ch.trial_used_at.str[:19], errors="coerce").values,
            "ref": to_int(ch.referrer_user_id).values,
            "deleted": (ch.deleted_at != "").values,
            "was_guest": (ch.is_was_guest == "t").values,
            "internal": ch.email.str.lower().str.endswith("@synaptik.ru").values,
        }))
    u = pd.concat(parts, ignore_index=True)
    u["role"] = u.role.astype("category")
    return u


@stage("orders", ["orders", "transactions", "subscribe", "product", "product_periods", "product_period_discounts",
                  "product_trial", "payment_providers"])
def st_orders():
    o = read_small("orders")
    o = pd.DataFrame({
        "oid": o.id.values, "uid": to_int(o.user_id).astype("int64").values, "product": to_int(o.product_id).values,
        "amount": to_int(o.amount).values, "status": o.status.values,
        "created": pd.to_datetime(o.created_at.str[:19], errors="coerce").values,
        "updated": pd.to_datetime(o.updated_at.str[:19], errors="coerce").values,
        "pre": (o.pre_payment == "t").values, "trial": (o.trial == "t").values,
        "period": to_int(o.period_id).values, "provider": to_int(o.provider_id).values,
    })
    t = read_small("transactions")
    inner, reason, party = [], [], []
    for s in t.raw_response_payment.values:
        st = rs = pt = ""
        try:
            d = json.loads(s)
            if isinstance(d, dict):
                low = {str(k).lower(): v for k, v in d.items()}
                st = str(low.get("status", "")).lower()
                cd = low.get("cancellation_details")
                if isinstance(cd, dict):
                    rs, pt = str(cd.get("reason", "")), str(cd.get("party", ""))
        except Exception:
            pass
        inner.append(st)
        reason.append(rs)
        party.append(pt)
    tx = pd.DataFrame({
        "oid": t.order_id.values, "status": t.status.values, "amount": to_int(t.amount).values,
        "created": pd.to_datetime(t.created_at.str[:19], errors="coerce").values,
        "updated": pd.to_datetime(t.updated_at.str[:19], errors="coerce").values,
        "inner": inner, "reason": reason, "party": party,
    })
    s = read_small("subscribe", usecols=["id", "user_id", "product_id", "expired_time", "created_at", "disabled_at"])
    subs = pd.DataFrame({
        "uid": to_int(s.user_id).values, "product": to_int(s.product_id).values,
        "created": pd.to_datetime(s.created_at.str[:19], errors="coerce").values,
        "expired": pd.to_datetime(s.expired_time.str[:19], errors="coerce").values,
        "disabled": (s.disabled_at != "").values,
    })
    cat = {
        "product": read_small("product", usecols=["id", "name", "amount", "currency"]),
        "periods": read_small("product_periods"),
        "discounts": read_small("product_period_discounts"),
        "trial": read_small("product_trial"),
        "providers": read_small("payment_providers", usecols=["id", "name", "base_currency", "provider_type", "is_active"]),
    }
    return {"orders": o, "tx": tx, "subs": subs, "cat": cat}


@stage("cards", ["saved_payment_methods", "external_accounts"])
def st_cards():
    sp = read_small("saved_payment_methods", usecols=["user_id", "created_at", "card_info", "provider_id"])
    fps = []
    for s in sp.card_info.values:
        fp = ""
        try:
            d = json.loads(s)
            if isinstance(d, dict) and d.get("first6") and d.get("last4"):
                fp = "|".join([str(d.get("first6")), str(d.get("last4")), str(d.get("expiry_month", "")), str(d.get("expiry_year", ""))])
        except Exception:
            pass
        fps.append(fp)
    cards = pd.DataFrame({"uid": to_int(sp.user_id).values, "fp": fps,
                          "created": pd.to_datetime(sp.created_at.str[:19], errors="coerce").values})
    cards = cards[cards.uid.notna()].astype({"uid": "int64"})
    ea = read_small("external_accounts", usecols=["account_id", "service_name", "user_id"])
    ext = {"rows": len(ea), "users": int(ea.user_id.nunique()), "services": ea.service_name.value_counts().to_dict(),
           "max_users_per_account": int(ea.groupby(["service_name", "account_id"]).user_id.nunique().max()) if len(ea) else 0}
    return {"cards": cards, "ext": ext}


@stage("devices", ["devices"])
def st_devices():
    first = {}
    idents = []
    rows = 0
    empty = 0
    os_cnt, brand_cnt = Counter(), Counter()
    for ch in read_table("devices", usecols=["user_id", "device_identifier", "os", "brand", "client_type"], chunksize=500_000):
        rows += len(ch)
        empty += (ch.os == "").sum()
        os_cnt.update(ch.os[ch.os != ""].str.lower().tolist())
        ch = ch.assign(uid=to_int(ch.user_id))
        full = ch[(ch.os != "") & ch.uid.notna()][["uid", "os", "brand", "client_type"]].drop_duplicates("uid")
        for r in full.itertuples(index=False):
            if r.uid not in first:
                first[r.uid] = (r.os, r.brand, r.client_type)
        idents.append(ch[(ch.device_identifier != "") & ch.uid.notna()][["uid", "device_identifier"]].drop_duplicates())
    pl = pd.DataFrame([(int(k), *v) for k, v in first.items()], columns=["uid", "os", "brand", "client_type"])
    idn = pd.concat(idents).drop_duplicates()
    g = idn.groupby("device_identifier").uid.nunique()
    shared = {"identifiers": int(len(g)), "ge2": int((g >= 2).sum()), "ge10": int((g >= 10).sum()), "max": int(g.max()),
              "top": g.sort_values(ascending=False).head(3).to_dict()}
    return {"platform": pl, "rows": rows, "empty_os": int(empty), "ident": shared, "os_cnt": dict(os_cnt.most_common(12))}


@stage("sessions", ["sessions"])
def st_sessions(trial_uids):
    trial_set = np.array(sorted(set(int(x) for x in trial_uids)), dtype="float64")
    pairs, trial_rows = [], []
    n = 0
    ua_app = 0
    dmin = dmax = None
    for ch in read_table("sessions", usecols=["user_id", "created_at", "ip_address", "user_agent"], chunksize=1_000_000):
        n += len(ch)
        ua_app += ch.user_agent.str.startswith("Dart/").sum()
        ch = ch.assign(uid=to_int(ch.user_id))
        pairs.append(ch.loc[ch.ip_address != "", ["ip_address", "uid"]].drop_duplicates())
        tr = ch[ch.uid.isin(trial_set) & (ch.ip_address != "")]
        trial_rows.append(tr[["uid", "ip_address"]].drop_duplicates())
        mn, mx = ch.created_at.min(), ch.created_at.max()
        dmin = mn if dmin is None or mn < dmin else dmin
        dmax = mx if dmax is None or mx > dmax else dmax
    p = pd.concat(pairs).drop_duplicates()
    ipn = p.groupby("ip_address").uid.nunique()
    tr = pd.concat(trial_rows).drop_duplicates()
    tr["uid"] = tr.uid.astype("int64")
    tr["ipn"] = tr.ip_address.map(ipn)
    stats = {"sessions": n, "users": int(p.uid.nunique()), "ips": int(len(ipn)), "ua_app_share": ua_app / n,
             "ip_ge2": int((ipn >= 2).sum()), "ip_ge10": int((ipn >= 10).sum()), "ip_max": int(ipn.max()),
             "first": dmin[:10], "last": dmax[:10]}
    return {"trial_ip": tr[["uid", "ip_address", "ipn"]], "stats": stats}


@stage("adv", ["adv_view_history"])
def st_adv():
    acc = []
    n = 0
    month = Counter()
    for ch in read_table("adv_view_history", usecols=["user_id", "created_at"], chunksize=1_500_000):
        n += len(ch)
        uid = to_int(ch.user_id).astype("int64")
        day = (pd.to_datetime(ch.created_at.str[:10], errors="coerce") - BASE_DAY).dt.days
        month.update(ch.created_at.str[:7].tolist())
        key = uid.values * 1024 + day.fillna(0).astype("int64").values
        acc.append(pd.Series(key).value_counts())
    s = pd.concat(acc)
    s = s.groupby(level=0).sum().sort_index()
    return {"ud": s, "rows": n, "month": dict(sorted(month.items()))}


@stage("conn", ["user_connection_logs", "adv_view_history"])
def st_conn():
    ad = st_adv()["ud"]
    ad_keys = ad.index.values
    ad_uid = ad_keys // 1024
    hist_free = np.zeros(501, dtype=np.int64)
    hist_paid = np.zeros(501, dtype=np.int64)
    rows = []
    total_events = 0
    srcs = table_sources("user_connection_logs")
    for path, member in srcs:
        # читаем файл целиком по частям и копим пользователя-день
        acc = []
        for ch in _read_one("user_connection_logs", path, member):
            total_events += len(ch)
            uid = to_int(ch.user_id).astype("int64")
            day = (pd.to_datetime(ch.created_at.str[:10], errors="coerce") - BASE_DAY).dt.days.fillna(0).astype("int64")
            key = uid.values * 1024 + day.values
            paid = (ch.subscribe_id != "").values
            df = pd.DataFrame({"key": key, "paid": paid})
            acc.append(df.groupby(["key", "paid"]).size().unstack(fill_value=0).rename(columns={False: "free", True: "paid"}))
        if not acc:
            continue
        d = pd.concat(acc).groupby(level=0).sum()
        for c in ("free", "paid"):
            if c not in d:
                d[c] = 0
        d[["free", "paid"]] = d[["free", "paid"]].fillna(0).astype("int64")
        d["day"] = d.index.values % 1024
        d["uid"] = d.index.values // 1024
        d["month"] = (BASE_DAY + pd.to_timedelta(d.day.values, unit="D")).strftime("%Y-%m")
        d["has_ad"] = np.isin(d.index.values, ad_keys)
        d["free_day"] = (d.free > 0) & (d.paid == 0)
        d["paid_day"] = d.paid > 0
        for m, g in d.groupby("month"):
            f = g[g.free_day]
            p = g[g.paid_day]
            ad_users_m = set(f.uid[f.has_ad].unique())
            rows.append({
                "month": m, "events": int(g.free.sum() + g.paid.sum()),
                "free_users": int(f.uid.nunique()), "paid_users": int(p.uid.nunique()),
                "free_user_days": int(len(f)), "paid_user_days": int(len(p)),
                "free_conn_mean": float(f.free.mean()) if len(f) else np.nan,
                "free_conn_p50": float(f.free.median()) if len(f) else np.nan,
                "free_conn_p90": float(f.free.quantile(.9)) if len(f) else np.nan,
                "paid_conn_mean": float(p.paid.mean()) if len(p) else np.nan,
                "paid_conn_p50": float(p.paid.median()) if len(p) else np.nan,
                "paid_conn_p90": float(p.paid.quantile(.9)) if len(p) else np.nan,
                "free_one_conn_share": float((f.free == 1).mean()) if len(f) else np.nan,
                "free_days_with_ad_share": float(f.has_ad.mean()) if len(f) else np.nan,
                "free_users_with_ad": len(ad_users_m),
            })
        hist_free += np.bincount(np.minimum(d.free[d.free_day].values, 500), minlength=501)
        hist_paid += np.bincount(np.minimum(d.paid[d.paid_day].values, 500), minlength=501)
        del d, acc
    return {"months": pd.DataFrame(rows).sort_values("month").reset_index(drop=True), "hist_free": hist_free,
            "hist_paid": hist_paid, "events": total_events}


def _read_one(table, path, member, chunksize=1_000_000):
    cols = schema_cols(table)
    with _Open(path, member) as f:
        first = f.readline().decode("utf-8-sig", "replace").strip().split(";")
    has_header = len(first) > 1 and first[0] == cols[0] and first[1] == cols[1]
    with _Open(path, member) as f:
        for ch in pd.read_csv(f, sep=";", header=0 if has_header else None, names=cols, dtype=str,
                              keep_default_na=False, quotechar='"', encoding="utf-8-sig", chunksize=chunksize):
            yield ch


# ----------------------------------------------------------------- логи инцидентов
APP_RE = re.compile(r"\s*\[(\w+)\]\s+\w+\s+(\d{4}-\d\d-\d\d)T[\d:.]+\s+\[(\w)\]\s+(.*)")
XRAY_RE = re.compile(r"(\d{4}/\d\d/\d\d) [\d:.]+ \[(\w+)\] (.*)")


def classify_app(msg):
    m = msg
    if "Failed host lookup" in m:
        return "Приложение: не находит адрес сервера API (DNS)"
    if "Timeout" in m or "timeout" in m:
        return "Приложение: таймаут соединения"
    if "WebSocket" in m:
        return "Приложение: сбой WebSocket-соединения"
    if "security result code" in m:
        return "Приложение: ошибка связки ключей macOS"
    if "Network exception" in m:
        return "Приложение: сетевая ошибка"
    return "Приложение: прочее"


def classify_xray(msg):
    m = msg
    if "REALITY" in m and "real certificate" in m:
        return "Ядро VPN: REALITY получил настоящий сертификат"
    if "dns-query" in m or "app/dns" in m:
        if "cannot find the pending request" in m:
            return "Ядро VPN: DNS по UDP, потерян ответ"
        return "Ядро VPN: сбой DNS через DoH"
    if "dial" in m or "connection" in m.lower():
        return "Ядро VPN: ошибка соединения"
    return "Ядро VPN: прочее"


def scan_incident(z, label):
    r = {"label": label, "app_lines": 0, "app_err": 0, "xray_err": 0, "access_lines": 0,
         "classes": Counter(), "os": Counter(), "ver": Counter(), "xday": Counter(), "has_vpn": False}
    for info in z.infolist():
        name = info.filename.strip()
        if name.endswith(".log"):
            with z.open(info) as f:
                for line in f:
                    m = APP_RE.match(line.decode("utf-8", "replace"))
                    if not m:
                        continue
                    r["app_lines"] += 1
                    if m.group(3) in "EF":
                        r["app_err"] += 1
                        r["classes"][classify_app(m.group(4))] += 1
                    elif "App version" in m.group(4):
                        mv = re.search(r"Running on (?:Os\.)?(\w+);.*?App version (\S+)", m.group(4))
                        if mv:
                            r["os"][mv.group(1)] += 1
                            r["ver"][mv.group(2)] += 1
        elif name.endswith("vpn_error_log.txt"):
            r["has_vpn"] = True
            with z.open(info) as f:
                for line in f:
                    m = XRAY_RE.match(line.decode("utf-8", "replace"))
                    if m and m.group(2) == "Error":
                        r["xray_err"] += 1
                        r["classes"][classify_xray(m.group(3))] += 1
                        r["xday"][m.group(1)] += 1
        elif name.endswith("vpn_access_log.txt"):
            r["has_vpn"] = True
            cnt = 0
            with z.open(info) as f:
                while True:
                    b = f.read(1 << 26)
                    if not b:
                        break
                    cnt += b.count(b"\n")
            r["access_lines"] = cnt
    return r


def walk_zip(z, label, out):
    names = [i.filename.strip() for i in z.infolist()]
    if any(n.endswith(".log") or n.endswith("vpn_error_log.txt") for n in names):
        out.append(scan_incident(z, label))
    for info in z.infolist():
        if info.filename.lower().endswith(".zip"):
            try:
                inner = zipfile.ZipFile(io.BytesIO(z.read(info)))
            except Exception:
                continue
            walk_zip(inner, label + "/" + os.path.basename(info.filename), out)


@stage("logs", ["__zips__"])
def st_logs():
    out = []
    for p in all_files():
        if not p.lower().endswith(".zip"):
            continue
        stem = os.path.splitext(os.path.basename(p))[0].lower()
        if stem in ("adv_view_history", "sessions") or stem.startswith("user_connection_logs"):
            continue
        try:
            with zipfile.ZipFile(p) as z:
                walk_zip(z, os.path.basename(p), out)
        except zipfile.BadZipFile:
            continue
    # одинаковые архивы (один и тот же инцидент в двух местах) считаем один раз
    uniq, seen = [], set()
    for r in out:
        key = (r["app_lines"], r["app_err"], r["xray_err"], r["access_lines"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    return uniq


# ================================================================ 3. вспомогательные функции
N_ARCH = 0
M = []          # строки metrics.csv
TABLES = {}     # имя -> DataFrame
CHARTS = {}     # имя -> функция рисования (путь)
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#9D755D", "#BAB0AC"]


def metric(h, name, value, note=""):
    if isinstance(value, (np.floating, float)):
        value = round(float(value), 4)
    elif isinstance(value, (np.integer,)):
        value = int(value)
    M.append((h, name, value, note))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def km_curve(durs, events, grid):
    """Оценка Каплана-Мейера: доля тех, кто не купил к моменту t (с учётом тех, за кем наблюдение ещё идёт)."""
    d = np.asarray(durs, dtype=float)
    e = np.asarray(events, dtype=bool)
    order = np.argsort(d)
    d, e = d[order], e[order]
    n = len(d)
    ut, dc = np.unique(d[e], return_counts=True)
    at_risk = n - np.searchsorted(d, ut, side="left")
    s = np.cumprod(1 - dc / at_risk)
    out = []
    for g in grid:
        i = np.searchsorted(ut, g, side="right") - 1
        out.append(1.0 if i < 0 else float(s[i]))
    return np.array(out)


class DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def hist_stats(h):
    """Среднее, медиана, p90, p99 и доля значения 1 по гистограмме (значения 0..500)."""
    n = h.sum()
    if n == 0:
        return {}
    vals = np.arange(len(h))
    cum = np.cumsum(h) / n
    q = lambda p: int(np.searchsorted(cum, p))
    return {"n": int(n), "mean": float((vals * h).sum() / n), "p50": q(.5), "p90": q(.9), "p99": q(.99),
            "one_share": float(h[1] / n)}


# ----------------------------------------------------------------- графики (SVG без внешних библиотек)
def _wrap(text, limit):
    lines, cur = [], ""
    for w in str(text).split():
        if cur and len(cur) + 1 + len(w) > limit:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    return lines


def _nice_max(v):
    """Верхняя граница оси так, чтобы шаг делений (пять интервалов) был «круглым»."""
    if v <= 0:
        return 1.0
    raw = v / 5
    e = 10 ** math.floor(math.log10(raw))
    for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if raw <= m * e:
            return m * e * 5
    return 10 * e * 5


FONT = "Arial, 'Liberation Sans', 'DejaVu Sans', sans-serif"


def svg_bars(path, title, labels, values, fmt="{:.1f} %", ylabel="", w=820, h=420, colors=None, wrap=14):
    n = len(labels)
    left, right, top = 78, 24, 58
    lab_lines = [_wrap(l, wrap) for l in labels]
    bottom = 28 + 15 * max(len(x) for x in lab_lines) + 16
    pw, ph = w - left - right, h - top - bottom
    ymax = _nice_max(max(values) * 1.12 if len(values) else 1)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="{FONT}">',
         f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
         f'<text x="{left}" y="28" font-size="17" font-weight="700" fill="#263238">{escape(title)}</text>']
    if ylabel:
        s.append(f'<text x="{left}" y="48" font-size="12" fill="#546E7A">{escape(ylabel)}</text>')
    for i in range(6):
        yv = ymax * i / 5
        y = top + ph - ph * i / 5
        s.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w - right}" y2="{y:.1f}" stroke="#E0E6EA"/>')
        s.append(f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="#546E7A">{yv:g}</text>')
    step = pw / max(n, 1)
    bw = step * 0.62
    for i, (lab, v) in enumerate(zip(lab_lines, values)):
        x = left + i * step + (step - bw) / 2
        bh = ph * (v / ymax) if ymax else 0
        col = (colors[i] if colors else PALETTE[0])
        s.append(f'<rect x="{x:.1f}" y="{top + ph - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
        s.append(f'<text x="{x + bw / 2:.1f}" y="{top + ph - bh - 6:.1f}" font-size="12" text-anchor="middle" fill="#263238">{escape(fmt.format(v))}</text>')
        for j, ln in enumerate(lab):
            s.append(f'<text x="{x + bw / 2:.1f}" y="{top + ph + 18 + 15 * j}" font-size="12" text-anchor="middle" fill="#263238">{escape(ln)}</text>')
    s.append(f'<line x1="{left}" y1="{top + ph}" x2="{w - right}" y2="{top + ph}" stroke="#90A4AE"/>')
    s.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(s))


def svg_hbars(path, title, labels, values, fmt="{:.0f} %", xlabel="", w=820, color=None, label_w=330):
    n = len(labels)
    top, bottom, right = 60, 20, 70
    row = 38
    h = top + bottom + row * n
    pw = w - label_w - right
    xmax = _nice_max(max(values) * 1.05 if len(values) else 1)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="{FONT}">',
         f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
         f'<text x="20" y="28" font-size="17" font-weight="700" fill="#263238">{escape(title)}</text>']
    if xlabel:
        s.append(f'<text x="20" y="48" font-size="12" fill="#546E7A">{escape(xlabel)}</text>')
    for i, (lab, v) in enumerate(zip(labels, values)):
        y = top + i * row
        bw = pw * v / xmax
        lines = _wrap(lab, 44)[:2]
        for j, ln in enumerate(lines):
            yy = y + 16 + (j * 14 - (len(lines) - 1) * 7)
            s.append(f'<text x="{label_w - 10}" y="{yy:.1f}" font-size="12" text-anchor="end" fill="#263238">{escape(ln)}</text>')
        s.append(f'<rect x="{label_w}" y="{y + 4}" width="{bw:.1f}" height="22" fill="{color or PALETTE[0]}" rx="2"/>')
        s.append(f'<text x="{label_w + bw + 6:.1f}" y="{y + 20}" font-size="12" fill="#263238">{escape(fmt.format(v))}</text>')
    s.append(f'<line x1="{label_w}" y1="{top}" x2="{label_w}" y2="{top + row * n}" stroke="#90A4AE"/>')
    s.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(s))


def svg_lines(path, title, xs, series, ylabel="", xlabel="", w=820, h=420, yfmt="{:g}", xticks=None, tick_labels=None, ymax=None):
    left, right, top, bottom = 78, 24, 58, 62
    pw, ph = w - left - right, h - top - bottom
    ymax = ymax or _nice_max(max(max(v) for v in series.values()) * 1.08)
    xmax = max(xs) or 1
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="{FONT}">',
         f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
         f'<text x="{left}" y="28" font-size="17" font-weight="700" fill="#263238">{escape(title)}</text>']
    if ylabel:
        s.append(f'<text x="{left}" y="48" font-size="12" fill="#546E7A">{escape(ylabel)}</text>')
    for i in range(6):
        yv = ymax * i / 5
        y = top + ph - ph * i / 5
        s.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w - right}" y2="{y:.1f}" stroke="#E0E6EA"/>')
        s.append(f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="#546E7A">{escape(yfmt.format(yv))}</text>')
    for t in (xticks or [0, xmax]):
        x = left + pw * t / xmax
        s.append(f'<line x1="{x:.1f}" y1="{top + ph}" x2="{x:.1f}" y2="{top + ph + 5}" stroke="#90A4AE"/>')
        lab = tick_labels[t] if tick_labels else f"{t:g}"
        s.append(f'<text x="{x:.1f}" y="{top + ph + 20}" font-size="11" text-anchor="middle" fill="#546E7A">{escape(lab)}</text>')
    if xlabel:
        s.append(f'<text x="{left + pw / 2:.1f}" y="{h - 14}" font-size="12" text-anchor="middle" fill="#546E7A">{escape(xlabel)}</text>')
    lx = left + 12
    for k, (name, vals) in enumerate(series.items()):
        col = PALETTE[k]
        pts = " ".join(f"{left + pw * x / xmax:.1f},{top + ph - ph * (v / ymax):.1f}" for x, v in zip(xs, vals))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.6" stroke-linejoin="round"/>')
        s.append(f'<rect x="{lx}" y="{top + 8 + 20 * k}" width="16" height="4" fill="{col}"/>')
        s.append(f'<text x="{lx + 24}" y="{top + 14 + 20 * k}" font-size="12" fill="#263238">{escape(name)}</text>')
    s.append(f'<line x1="{left}" y1="{top + ph}" x2="{w - right}" y2="{top + ph}" stroke="#90A4AE"/>')
    s.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(s))


def month_label(m):
    return m[5:7] + "." + m[2:4]


# ================================================================ 4. гипотезы
def prep_common(users, od):
    """Общие заготовки: покупатели (первая оплата обычного заказа) и дата конца наблюдений."""
    o = od["orders"]
    paid_reg = o[(o.status == "paid") & (~o.trial) & o.provider.notna()]
    buy = paid_reg.groupby("uid").created.min()
    end = max(o.created.max(), o.updated.max())
    return buy, end


def h_data(users, od, dev, ses, adv, conn, logs):
    """Сведения о данных: размеры, роли, регистрации, пробелы."""
    H = "Данные"
    metric(H, "Пользователей всего", len(users))
    rc = users.role.value_counts()
    for k, v in rc.items():
        metric(H, f"Пользователей с ролью {k}", int(v))
    metric(H, "Служебных аккаунтов (почта @synaptik.ru)", int(users.internal.sum()))
    metric(H, "Удалённых аккаунтов", int(users.deleted.sum()))
    metric(H, "Пользователей с использованным триалом", int(users.trial.notna().sum()))
    metric(H, "Первая регистрация", str(users.created.min())[:10])
    metric(H, "Последняя регистрация", str(users.created.max())[:10])
    u = users[users.created.notna()].copy()
    u["m"] = u.created.dt.strftime("%Y-%m")
    reg = u.groupby(["m", "role"]).size().unstack(fill_value=0)
    for c in ("client", "guest"):
        if c not in reg:
            reg[c] = 0
    reg = reg[["client", "guest"]].reset_index().rename(columns={"m": "month"})
    TABLES["data_registrations_by_month"] = reg
    metric(H, "Строк в таблице devices", dev["rows"])
    metric(H, "Доля строк devices без операционной системы, %", dev["empty_os"] / dev["rows"] * 100)
    metric(H, "Сессий в таблице sessions", ses["stats"]["sessions"])
    metric(H, "Просмотров рекламы всего", adv["rows"])
    metric(H, "Событий подключения всего", conn["events"])
    am = adv["month"]
    metric(H, "Первый месяц рекламы", min(am))
    metric(H, "Последний месяц рекламы", max(am))
    months_all = pd.period_range(min(am), max(am), freq="M").strftime("%Y-%m")
    missing = [m for m in months_all if m not in am]
    metric(H, "Месяцы без просмотров рекламы внутри периода", ", ".join(missing) if missing else "нет")
    metric(H, "Месяцы с данными подключений", ", ".join(conn["months"].month))
    return reg


def h1(users, od, cards, dev, ses, buy):
    H = "H1 мультиаккаунты"
    o = od["orders"]
    trial_users = users[users.trial.notna()]
    n_trial = len(trial_users)
    metric(H, "Пользователей с использованным триалом", n_trial)
    ptr = o[(o.status == "paid") & o.trial].groupby("uid").size()
    metric(H, "Пользователей с оплаченным триал-заказом", int(len(ptr)))
    metric(H, "Из них с двумя и более оплаченными триалами на одном аккаунте", int((ptr >= 2).sum()),
           "повторный триал на одном и том же аккаунте почти не встречается")

    # слабые и отброшенные признаки
    ext = cards["ext"]
    metric(H, "Внешних аккаунтов (Яндекс, Apple ID) всего", ext["rows"])
    metric(H, "Максимум пользователей на одном внешнем аккаунте", ext["max_users_per_account"], "признак не работает: связей нет")
    di = dev["ident"]
    metric(H, "Значений device_identifier у 2+ пользователей", di["ge2"], "это тег сборки Android, а не идентификатор устройства")
    metric(H, "Максимум пользователей на одном device_identifier", di["max"])

    # сильный признак: одна карта
    c = cards["cards"]
    c = c[c.fp != ""].drop_duplicates("uid")
    metric(H, "Пользователей с данными карты", int(len(c)))
    metric(H, "Различных карт", int(c.fp.nunique()))
    g = c.groupby("fp").uid.agg(list)
    groups = g[g.map(len) >= 2]
    metric(H, "Карт, которыми пользуются 2+ аккаунта", int(len(groups)))
    metric(H, "Аккаунтов на таких картах", int(groups.map(len).sum()))
    metric(H, "Максимум аккаунтов на одной карте", int(groups.map(len).max()) if len(groups) else 0)
    size_dist = groups.map(len).clip(upper=6).value_counts().sort_index()
    TABLES["h1_card_group_sizes"] = pd.DataFrame({"AccountsOnCard": [f"{k}+" if k == 6 else str(k) for k in size_dist.index],
                                                  "Cards": size_dist.values})

    # объединяем признаки в кластеры: карта (сильный) и IP (слабый)
    tset = set(trial_users.uid.astype("int64"))
    created = users.set_index("uid").created
    trial_date = users.set_index("uid").trial
    dsu_s = DSU()
    for lst in groups:
        for x in lst[1:]:
            dsu_s.union(lst[0], x)
    members_s = {u_ for lst in groups for u_ in lst}

    def summarize(dsu, members, tag):
        comp = defaultdict(list)
        for m in members:
            comp[dsu.find(m)].append(m)
        cl = [v for v in comp.values() if len(v) >= 2]
        trial_cl = [[u_ for u_ in v if u_ in tset] for v in cl]
        multi = [t for t in trial_cl if len(t) >= 2]
        in_cl = {u_ for t in trial_cl for u_ in t}
        extra = sum(len(t) - 1 for t in multi)
        metric(H, f"{tag}: кластеров из 2+ аккаунтов", len(cl))
        metric(H, f"{tag}: аккаунтов в кластерах", sum(len(v) for v in cl))
        metric(H, f"{tag}: кластеров с 2+ триал-аккаунтами", len(multi))
        metric(H, f"{tag}: триал-аккаунтов в кластерах", len(in_cl))
        metric(H, f"{tag}: доля триал-аккаунтов в кластерах от всех триалов, %", len(in_cl) / n_trial * 100)
        metric(H, f"{tag}: «лишних» триалов (сверх первого в кластере)", extra)
        # покупки
        trial_all = np.array(sorted(tset))
        bought_in = sum(1 for u_ in in_cl if u_ in buy.index)
        out = [u_ for u_ in trial_all if u_ not in in_cl]
        bought_out = int(pd.Series(out).isin(buy.index).sum())
        metric(H, f"{tag}: купили позже среди триал-аккаунтов в кластерах, %", bought_in / max(len(in_cl), 1) * 100)
        metric(H, f"{tag}: купили позже среди остальных триал-аккаунтов, %", bought_out / max(len(out), 1) * 100)
        return cl, multi

    cl_s, multi_s = summarize(dsu_s, members_s, "карта")
    # ложные склейки: разброс дат регистрации больше года
    spread = [(created.reindex(v).max() - created.reindex(v).min()).days for v in cl_s]
    metric(H, "карта: кластеров с разбросом регистраций больше года", int(sum(1 for d in spread if d > 365)),
           "возможные ложные склейки или семейная карта")
    # цепочки: новый аккаунт создан в течение 14 дней после триала другого
    chains = 0
    for v in multi_s:
        t = sorted(((trial_date.get(u_), created.get(u_)) for u_ in v if u_ in tset), key=lambda x: x[0])
        if any(0 <= (t[i + 1][1] - t[i][0]).days <= 14 for i in range(len(t) - 1)):
            chains += 1
    metric(H, "карта: кластеров-цепочек (новый аккаунт в течение 14 дней после триала другого)", chains)

    # слабый признак: общий IP (адреса с 2-5 пользователями; мобильные операторы с большими группами отброшены)
    tr = ses["trial_ip"]
    tr = tr[(tr.ipn >= 2) & (tr.ipn <= 5)]
    dsu_w = DSU()
    members_w = set()
    for ip, grp in tr.groupby("ip_address").uid:
        lst = [int(x) for x in grp.unique()]
        if len(lst) >= 2:
            for x in lst[1:]:
                dsu_w.union(lst[0], x)
            members_w.update(lst)
    metric(H, "IP: адресов с 2+ пользователями во всей базе", ses["stats"]["ip_ge2"])
    metric(H, "IP: адресов с 10+ пользователями (операторы, общие сети)", ses["stats"]["ip_ge10"])
    metric(H, "IP: максимум пользователей на одном адресе", ses["stats"]["ip_max"])
    summarize(dsu_w, members_w, "IP (2-5 пользователей на адрес)")
    # объединение двух признаков
    dsu_c = DSU()
    for lst in groups:
        for x in lst[1:]:
            dsu_c.union(lst[0], x)
    for ip, grp in tr.groupby("ip_address").uid:
        lst = [int(x) for x in grp.unique()]
        for x in lst[1:]:
            dsu_c.union(lst[0], x)
    summarize(dsu_c, members_s | members_w, "карта или IP вместе")
    TABLES["h1_summary"] = pd.DataFrame([(m[1], m[2]) for m in M if m[0] == H], columns=["Metric", "Value"])


def h2(users, adv, conn):
    H = "H2 лимиты бесплатного тарифа"
    ud = adv["ud"]
    metric(H, "Пользователь-дней с просмотрами рекламы", int(len(ud)))
    metric(H, "Просмотров рекламы за день на пользователя: медиана", float(ud.median()))
    metric(H, "Просмотров рекламы за день на пользователя: 90-й процентиль", float(ud.quantile(.9)))
    metric(H, "Просмотров рекламы за день на пользователя: 99-й процентиль", float(ud.quantile(.99)))
    metric(H, "Просмотров рекламы за день на пользователя: максимум", int(ud.max()), "вероятно, автоматические клиенты")
    metric(H, "Пользователь-дней с 100+ просмотрами рекламы", int((ud >= 100).sum()))
    uid = ud.index.values // 1024
    per_user = pd.Series(ud.values).groupby(uid).sum()
    metric(H, "Пользователей смотрели рекламу", int(len(per_user)))
    metric(H, "Просмотров рекламы на пользователя: медиана", float(per_user.median()))
    metric(H, "Просмотров рекламы на пользователя: 90-й процентиль", float(per_user.quantile(.9)))
    metric(H, "Доля пользователей, посмотревших рекламу 1-3 раза, %", float((per_user <= 3).mean() * 100))
    metric(H, "Доля пользователей, посмотревших рекламу 25+ раз, %", float((per_user >= 25).mean() * 100))

    m = conn["months"].copy()
    m["free_ad_user_share_%"] = m.free_users_with_ad / m.free_users * 100
    m["free_days_with_ad_%"] = m.free_days_with_ad_share * 100
    m["free_one_conn_%"] = m.free_one_conn_share * 100
    TABLES["h2_free_activity_by_month"] = m.round(3)
    ff, pp = hist_stats(conn["hist_free"]), hist_stats(conn["hist_paid"])
    metric(H, "Бесплатные: подключений за день, среднее", ff["mean"])
    metric(H, "Бесплатные: подключений за день, медиана", ff["p50"])
    metric(H, "Бесплатные: подключений за день, 90-й процентиль", ff["p90"])
    metric(H, "Бесплатные: доля дней с одним подключением, %", ff["one_share"] * 100)
    metric(H, "Платные: подключений за день, среднее", pp["mean"])
    metric(H, "Платные: подключений за день, медиана", pp["p50"])
    metric(H, "Платные: подключений за день, 90-й процентиль", pp["p90"])
    metric(H, "Платные: доля дней с одним подключением, %", pp["one_share"] * 100)
    metric(H, "Бесплатные подключаются в день реже платных, раз", pp["mean"] / ff["mean"])
    mm = m[m.month >= "2026-02"]
    metric(H, "Доля бесплатных пользователей, смотревших рекламу в месяце: минимум, %", float(mm["free_ad_user_share_%"].min()))
    metric(H, "Доля бесплатных пользователей, смотревших рекламу в месяце: максимум, %", float(mm["free_ad_user_share_%"].max()))
    metric(H, "Доля бесплатных дней с просмотром рекламы, всего, %",
           float((m.free_days_with_ad_share * m.free_user_days).sum() / m.free_user_days.sum() * 100))
    metric(H, "Объём трафика (МБ) в таблицах дампа", "отсутствует", "таблицы sub_limit нет, байтов в логах подключений нет")
    return m


def h3(users, od, buy, end):
    H = "H3 время до покупки"
    c = users[(users.role == "client") & (~users.internal) & users.created.notna()
              & (users.created >= "2025-05-01") & (users.created < "2026-08-01")].copy()
    c["buy"] = c.uid.map(buy)
    c["event"] = c.buy.notna() & (c.buy >= c.created - pd.Timedelta(days=1))
    c["dur"] = np.where(c.event, (c.buy - c.created).dt.total_seconds() / 86400, (end - c.created).dt.total_seconds() / 86400)
    c["dur"] = c.dur.clip(lower=0)
    c["has_trial"] = c.trial.notna()
    metric(H, "Когорта: зарегистрированных клиентов (май 2025 - июль 2026)", len(c))
    metric(H, "Когорта: из них брали триал", int(c.has_trial.sum()))
    metric(H, "Когорта: купили обычную подписку хотя бы раз", int(c.event.sum()))
    metric(H, "Конверсия в покупку без учёта цензурирования, %", float(c.event.mean() * 100))
    grid = np.arange(0, 181)
    curves = {}
    for name, mask in (("С триалом", c.has_trial), ("Без триала", ~c.has_trial)):
        sub = c[mask]
        s = km_curve(sub.dur.values, sub.event.values, grid)
        curves[name] = (1 - s) * 100
        metric(H, f"{name}: пользователей", int(len(sub)))
        metric(H, f"{name}: купили, %", float(sub.event.mean() * 100))
        for t in (7, 30, 90, 180):
            metric(H, f"{name}: купили к {t}-му дню (оценка Каплана-Мейера), %", float(curves[name][t]))
        ev = sub[sub.event]
        metric(H, f"{name}: медиана дней от регистрации до покупки (среди купивших)", float(ev.dur.median()) if len(ev) else np.nan)
    TABLES["h3_conversion_curve"] = pd.DataFrame({"Day": grid, **{k: np.round(v, 3) for k, v in curves.items()}})
    buyers = c[c.event]
    metric(H, "Среди купивших: доля с триалом до первой покупки, %", float((buyers.has_trial & (buyers.trial <= buyers.buy)).mean() * 100))
    metric(H, "Среди купивших: доля без триала, %", float((~buyers.has_trial).mean() * 100))
    tb = buyers[buyers.has_trial & (buyers.trial <= buyers.buy)]
    delay = (tb.buy - tb.trial).dt.total_seconds() / 86400
    bins = [(-1, 3, "0-3 дня"), (3, 7, "4-7 дней"), (7, 30, "8-30 дней"), (30, 1e9, "дольше 30 дней")]
    rows = []
    for lo, hi, lab in bins:
        k = int(((delay > lo) & (delay <= hi)).sum())
        rows.append((lab, k, k / max(len(delay), 1) * 100))
        metric(H, f"Покупка через {lab} после начала триала, % от купивших после триала", k / max(len(delay), 1) * 100)
    TABLES["h3_delay_after_trial"] = pd.DataFrame(rows, columns=["DelayFromTrialStart", "Buyers", "Share_%"])
    metric(H, "Медиана дней от начала триала до покупки", float(delay.median()))
    return curves, grid


def h4(od, buy):
    H = "H4 неудачные платежи"
    o, tx = od["orders"], od["tx"]
    n = len(o)
    metric(H, "Заказов всего", n)
    for st in ("paid", "failed", "pending"):
        metric(H, f"Заказов со статусом {st}", int((o.status == st).sum()))
        metric(H, f"Доля заказов со статусом {st}, %", float((o.status == st).mean() * 100))
    for flag, name in ((True, "триал-заказы"), (False, "обычные заказы")):
        s = o[o.trial == flag]
        metric(H, f"Доля неуспешных среди: {name}, %", float((s.status == "failed").mean() * 100))
    for flag, name in ((True, "автопродления (pre_payment)"), (False, "первичные платежи")):
        s = o[o.pre == flag]
        metric(H, f"Доля неуспешных среди: {name}, %", float((s.status == "failed").mean() * 100), f"заказов {len(s)}")
    # транзакции
    metric(H, "Транзакций всего", len(tx))
    metric(H, "Заказов без единой транзакции", int((~o.oid.isin(tx.oid)).sum()))
    f = tx[tx.status == "failed"]
    metric(H, "Неуспешных транзакций", len(f))
    metric(H, "Из них с причиной отказа в ответе платёжной системы", int((f.reason != "").sum()))
    metric(H, "Доля неуспешных транзакций с причиной, %", float((f.reason != "").mean() * 100))
    metric(H, "Неуспешных транзакций с внутренним статусом pending (оплату не завершили)", int((f.inner == "pending").sum()))
    mins = (f.updated - f.created).dt.total_seconds() / 60
    metric(H, "Неуспешная транзакция закрывается через, минут (медиана)", float(mins.median()), "совпадает со временем жизни платёжной сессии")
    reasons = f[f.reason != ""].reason.value_counts()
    rt = pd.DataFrame({"Reason": reasons.index.astype(str), "Transactions": reasons.values})
    rt["Share_%"] = (rt.Transactions / rt.Transactions.sum() * 100).round(2)
    TABLES["h4_decline_reasons"] = rt
    if len(rt):
        metric(H, "Главная причина отказа", rt.iloc[0, 0])
        metric(H, "Доля главной причины среди известных, %", float(rt["Share_%"].iloc[0]))
    # динамика по месяцам
    o2 = o[o.created.notna()].copy()
    o2["m"] = o2.created.dt.strftime("%Y-%m")
    by = o2.groupby("m").agg(orders=("oid", "size"), failed=("status", lambda s: (s == "failed").sum()),
                             paid=("status", lambda s: (s == "paid").sum()),
                             pending=("status", lambda s: (s == "pending").sum()))
    by["failed_%"] = (by.failed / by.orders * 100).round(2)
    by["paid_%"] = (by.paid / by.orders * 100).round(2)
    by["pending_%"] = (by.pending / by.orders * 100).round(2)
    TABLES["h4_orders_by_month"] = by.reset_index().rename(columns={"m": "month"})
    big = by[by.orders >= 1000]
    if len(big):
        metric(H, "Месяцев с 1000+ заказов", int(len(big)))
        metric(H, "Доля неуспешных по месяцам: минимум, %", float(big["failed_%"].min()))
        metric(H, "Доля неуспешных по месяцам: максимум, %", float(big["failed_%"].max()))
        metric(H, "Доля заказов в ожидании по месяцам: максимум, %", float(big["pending_%"].max()))
        metric(H, "Месяц с наибольшей долей заказов в ожидании", str(big["pending_%"].idxmax()))
    # по тарифам
    p = o.groupby("product").agg(orders=("oid", "size"), failed=("status", lambda s: (s == "failed").sum()))
    p["failed_%"] = (p.failed / p.orders * 100).round(2)
    TABLES["h4_failed_by_product"] = p.reset_index()
    # повторная попытка: после первого неуспешного заказа купил ли пользователь в течение 7 дней
    fo = o[o.status == "failed"].groupby("uid").created.min()
    paid = o[o.status == "paid"][["uid", "created"]]
    j = paid.merge(fo.rename("f").reset_index(), on="uid")
    ok = j[(j.created > j.f) & (j.created <= j.f + pd.Timedelta(days=7))].uid.nunique()
    metric(H, "Пользователей хотя бы с одним неуспешным заказом", int(len(fo)))
    metric(H, "Из них оплатили любой заказ в течение 7 дней после первого отказа", int(ok))
    metric(H, "Доля вернувшихся к оплате за 7 дней, %", float(ok / len(fo) * 100))
    old_pending = o[(o.status == "pending") & (o.created < o.created.max() - pd.Timedelta(days=7))]
    metric(H, "Заказов в статусе pending старше 7 дней", int(len(old_pending)),
           "статус, вероятно, не обновляется (у части провайдеров)")
    prov = o.groupby("provider").agg(orders=("oid", "size"), paid=("status", lambda s: (s == "paid").mean() * 100),
                                     failed=("status", lambda s: (s == "failed").mean() * 100),
                                     pending=("status", lambda s: (s == "pending").mean() * 100)).round(1)
    TABLES["h4_status_by_provider"] = prov.reset_index()
    return by.reset_index().rename(columns={"m": "month"}), rt


def h5(users, buy, end):
    H = "H5 рефералы"
    rcu = read_small("referral_code_used")
    rh = read_small("referral_history")
    rcfg = read_small("referral_config")
    metric(H, "Использований реферального кода", len(rcu))
    metric(H, "Различных приглашающих", int(rcu.referer_user_id.nunique()))
    metric(H, "Ставка вознаграждения, %", float(to_int(rcfg.percentage).iloc[0]) if len(rcfg) else np.nan)
    acc = to_int(rh.accrual)
    metric(H, "Начислений вознаграждения", len(rh))
    metric(H, "Сумма начислений", float(acc.sum()))
    metric(H, "Приглашающих с начислениями", int(rh.referrer_id.nunique()))
    ref = users[users.ref.notna()]
    metric(H, "Пользователей с referrer_user_id", len(ref))
    top = ref.ref.value_counts()
    metric(H, "Доля приглашённых у 10 самых активных приглашающих, %", float(top.head(10).sum() / top.sum() * 100))
    start = ref.created.min()
    lim = end - pd.Timedelta(days=30)
    base = users[(users.role == "client") & (~users.internal) & users.ref.isna() & (users.created >= start) & (users.created <= lim)]
    refc = ref[(ref.created <= lim)]
    rows = []
    for name, grp in (("Пришли по реферальной ссылке", refc), ("Остальные клиенты за тот же период", base)):
        k = int(grp.uid.isin(buy.index).sum())
        n = len(grp)
        lo, hi = wilson(k, n)
        kt = int(grp.trial.notna().sum())
        rows.append((name, n, kt, kt / n * 100, k, k / n * 100, lo * 100, hi * 100))
        metric(H, f"{name}: пользователей", n)
        metric(H, f"{name}: взяли триал, %", kt / n * 100)
        metric(H, f"{name}: купили подписку, %", k / n * 100, f"доверительный интервал {lo * 100:.1f}-{hi * 100:.1f} %")
    t = pd.DataFrame(rows, columns=["Group", "Users", "Trial", "Trial_%", "Bought", "Bought_%", "CI_low_%", "CI_high_%"])
    TABLES["h5_referrals"] = t.round(2)
    if rows[1][5] > 0:
        metric(H, "Во сколько раз чаще покупают приглашённые", rows[0][5] / rows[1][5])
    m = rcu.copy()
    m["m"] = m.created_at.str[:7]
    TABLES["h5_referral_codes_by_month"] = m.groupby("m").size().rename("Uses").reset_index().rename(columns={"m": "month"})


def plat_class(os_, brand, ct):
    o = str(os_).lower()
    b = str(brand).lower()
    if str(ct) in ("web", "web-extension"):
        return "Веб и расширения браузера"
    if o == "ios":
        return "iOS"
    if o == "androidtv" or ct == "tv":
        return "Android TV"
    if o == "android":
        return "Huawei/Honor" if b in ("huawei", "honor") else "Android"
    if o.startswith("windows") or o in ("mac os", "macos", "macintosh") or "linux" in o:
        return "Компьютер"
    return "Прочее"


def h6(users, dev, buy, end):
    H = "H6 платформы"
    pl = dev["platform"].copy()
    pl["platform"] = [plat_class(a, b, c) for a, b, c in zip(pl.os, pl.brand, pl.client_type)]
    lim = end - pd.Timedelta(days=30)
    c = users[(users.role == "client") & (~users.internal) & (users.created >= "2025-05-01") & (users.created <= lim)]
    j = c.merge(pl[["uid", "platform"]], on="uid", how="left")
    metric(H, "Клиентов в выборке", len(j))
    metric(H, "Из них с известной платформой", int(j.platform.notna().sum()))
    metric(H, "Доля клиентов с известной платформой, %", float(j.platform.notna().mean() * 100))
    rows = []
    for name, g in j[j.platform.notna()].groupby("platform"):
        n = len(g)
        k = int(g.uid.isin(buy.index).sum())
        kt = int(g.trial.notna().sum())
        lo, hi = wilson(k, n)
        rows.append((name, n, kt / n * 100, k, k / n * 100, lo * 100, hi * 100))
    t = pd.DataFrame(rows, columns=["Platform", "Clients", "Trial_%", "Bought", "Bought_%", "CI_low_%", "CI_high_%"])
    t = t[t.Clients >= 100].sort_values("Clients", ascending=False).round(2)
    TABLES["h6_platforms"] = t
    for _, r in t.iterrows():
        metric(H, f"{r['Platform']}: клиентов", int(r["Clients"]))
        metric(H, f"{r['Platform']}: взяли триал, %", float(r["Trial_%"]))
        metric(H, f"{r['Platform']}: купили подписку, %", float(r["Bought_%"]), f"интервал {r['CI_low_%']:.1f}-{r['CI_high_%']:.1f} %")
    metric(H, "Токенов hms (Huawei) в таблице devices", 0, "по токену Huawei определить нельзя, только по бренду")
    metric(H, "Операционные системы в devices (топ)", "; ".join(f"{k}: {v}" for k, v in list(dev["os_cnt"].items())[:6]))
    return t


def h7(od):
    H = "H7 тарифы и периоды"
    o, cat = od["orders"], od["cat"]
    prod = cat["product"].copy()
    prod["id"] = to_int(prod.id)
    names = dict(zip(prod.id, prod.name))
    metric(H, "Тарифов в каталоге", len(prod))
    metric(H, "Тарифы", "; ".join(f"{r.name} {r.amount} {r.currency}" for r in prod.itertuples()))
    disc = cat["discounts"].copy()
    disc["product_id"] = to_int(disc.product_id)
    has_disc = sorted(set(disc.product_id))
    metric(H, "Тарифы со скидками за длинные периоды", ", ".join(names.get(i, str(i)) for i in has_disc))
    metric(H, "Тарифы без скидок за периоды", ", ".join(names.get(i, str(i)) for i in prod.id if i not in has_disc))
    per = cat["periods"].copy()
    per["id"] = to_int(per.id)
    pname = dict(zip(per.id, to_int(per.duration_months)))
    p = o[(o.status == "paid") & (~o.trial) & o.provider.notna()].copy()
    metric(H, "Оплаченных обычных заказов", len(p))
    p["product_name"] = p["product"].map(names)
    p["months"] = p.period.map(lambda x: pname.get(x, np.nan))
    g = p.groupby(["product_name", "months"]).size().rename("PaidOrders").reset_index()
    g["Share_%"] = (g.PaidOrders / g.PaidOrders.sum() * 100).round(2)
    TABLES["h7_paid_orders_by_product_period"] = g.sort_values("PaidOrders", ascending=False)
    metric(H, "Доля оплаченных заказов на 1 месяц, %", float((p.months == 1).mean() * 100))
    metric(H, "Доля оплаченных заказов на 6+ месяцев, %", float((p.months >= 6).mean() * 100))
    metric(H, "Доля заказов самого дешёвого платного тарифа (id 5), %", float((p["product"] == 5).mean() * 100))
    prov = cat["providers"].copy()
    prov["id"] = to_int(prov.id)
    rub = set(prov[prov.base_currency == "RUB"].id)
    pr = p[p.provider.isin(rub)]
    metric(H, "Средний чек оплаченного заказа в рублях", float(pr.amount.mean()))
    t = cat["trial"]
    if len(t):
        metric(H, "Триал: тариф, цена, срок", f"тариф {t.product_id.iloc[0]}, {t.amount.iloc[0]} {t.currency.iloc[0]}, {t.duration_days.iloc[0]} дн.")
    tr = o[o.trial & (o.status == "paid")]
    metric(H, "Средняя сумма оплаченного триал-заказа в рублях", float(tr[tr.provider.isin(rub)].amount.mean()))
    return g


def h8(logs):
    global N_ARCH
    H = "H8 ошибки в логах"
    n = len(logs)
    N_ARCH = n
    metric(H, "Архивов логов инцидентов", n)
    metric(H, "Архивов с журналами VPN-ядра", int(sum(1 for r in logs if r["has_vpn"])))
    metric(H, "Строк журнала приложения", int(sum(r["app_lines"] for r in logs)))
    metric(H, "Ошибок приложения (уровни E и F)", int(sum(r["app_err"] for r in logs)))
    metric(H, "Ошибок ядра VPN (уровень Error)", int(sum(r["xray_err"] for r in logs)))
    metric(H, "Строк журнала доступа VPN", int(sum(r["access_lines"] for r in logs)))
    os_c = Counter()
    for r in logs:
        os_c.update(r["os"])
    tot_os = sum(os_c.values()) or 1
    for k, v in os_c.most_common(4):
        metric(H, f"Запусков приложения на ОС {k}, %", v / tot_os * 100)
    cls = Counter()
    arch = Counter()
    for r in logs:
        cls.update(r["classes"])
        arch.update(set(r["classes"]))
    total_err = sum(cls.values()) or 1
    rows = []
    for k, v in cls.most_common():
        rows.append((k, v, v / total_err * 100, arch[k], arch[k] / n * 100))
    ct = pd.DataFrame(rows, columns=["ErrorClass", "Events", "Share_of_all_errors_%", "Archives", "Archives_share_%"]).round(2)
    TABLES["h8_error_classes"] = ct
    for _, r in ct.iterrows():
        metric(H, f"{r['ErrorClass']}: событий", int(r["Events"]))
        metric(H, f"{r['ErrorClass']}: доля всех ошибок, %", float(r["Share_of_all_errors_%"]))
        metric(H, f"{r['ErrorClass']}: в скольких архивах", int(r["Archives"]))
    # концентрация и волны
    xs = sorted((r["xray_err"] for r in logs), reverse=True)
    if sum(xs):
        metric(H, "Доля ошибок ядра VPN в 3 самых «шумных» архивах, %", sum(xs[:3]) / sum(xs) * 100)
    days = Counter()
    for r in logs:
        days.update(r["xday"])
    if days:
        top = days.most_common(1)[0]
        metric(H, "День с наибольшим числом ошибок ядра VPN", top[0])
        metric(H, "Доля ошибок за 5 самых «плохих» дней, %", sum(v for _, v in days.most_common(5)) / sum(days.values()) * 100)
        dd = pd.DataFrame(sorted(days.items()), columns=["Day", "XrayErrors"])
        dd["month"] = dd.Day.str[:7]
        TABLES["h8_xray_errors_by_month"] = dd.groupby("month").XrayErrors.sum().reset_index()
    arows = []
    for r in logs:
        row = {"Archive": os.path.basename(r["label"]), "OS": (r["os"].most_common(1) or [("", 0)])[0][0],
               "AppVersion": (r["ver"].most_common(1) or [("", 0)])[0][0], "AppLines": r["app_lines"],
               "AppErrors": r["app_err"], "XrayErrors": r["xray_err"], "AccessLines": r["access_lines"]}
        arows.append(row)
    TABLES["h8_archives"] = pd.DataFrame(arows)
    return ct


# ================================================================ 5. рисуем графики
def draw_charts(reg, curves, grid, by, rt, m2, plat, ct):
    os.makedirs(os.path.join(OUT, "charts"), exist_ok=True)
    cp = lambda n: os.path.join(OUT, "charts", n)
    r = reg[reg.month >= "2025-06"]
    svg_bars(cp("data_registrations_by_month.svg"), "Регистрации по месяцам: клиенты и гости",
             [month_label(m) for m in r.month], [(a + b) / 1000 for a, b in zip(r.client, r.guest)],
             fmt="{:.0f}", ylabel="Новых аккаунтов, тыс.", colors=[PALETTE[0]] * len(r), wrap=6)
    svg_lines(cp("h3_conversion_curve.svg"), "Доля купивших подписку после регистрации", list(grid),
              {k: list(v) for k, v in curves.items()}, ylabel="% зарегистрированных, оценка Каплана-Мейера",
              xlabel="Дней после регистрации", yfmt="{:g} %", xticks=[0, 30, 60, 90, 120, 150, 180])
    b = by[(by.orders >= 1000) & (by.month >= "2025-07")].reset_index(drop=True)
    svg_lines(cp("h4_orders_status_by_month.svg"), "Статусы заказов по месяцам", list(range(len(b))),
              {"Оплачены": list(b["paid_%"]), "Неуспешны": list(b["failed_%"]), "В ожидании": list(b["pending_%"])},
              ylabel="% заказов месяца", yfmt="{:g} %", xticks=list(range(len(b))), ymax=80,
              tick_labels={i: month_label(m) for i, m in enumerate(b.month)})
    if len(rt):
        top = rt.head(7)
        svg_hbars(cp("h4_decline_reasons.svg"), "Причины отказа платёжной системы", list(top.Reason),
                  list(top["Share_%"]), fmt="{:.1f} %", xlabel="% транзакций с известной причиной", color=PALETTE[3], label_w=250)
    mm = m2[m2.month >= "2026-02"]
    svg_bars(cp("h2_free_users_with_ads.svg"), "Бесплатные пользователи, смотревшие рекламу",
             [month_label(m) for m in mm.month], list(mm["free_ad_user_share_%"]), fmt="{:.1f} %",
             ylabel="% бесплатных пользователей месяца", wrap=6, colors=[PALETTE[1]] * len(mm))
    if len(plat):
        svg_bars(cp("h6_platforms.svg"), "Доля купивших подписку по платформам", list(plat.Platform),
                 list(plat["Bought_%"]), fmt="{:.1f} %", ylabel="% клиентов платформы", wrap=12,
                 colors=PALETTE[:len(plat)])
    top = ct[~ct.ErrorClass.str.contains("прочее")].sort_values("Archives_share_%", ascending=False).head(8)
    svg_hbars(cp("h8_error_classes.svg"), "Классы ошибок: в скольких архивах логов встречаются", list(top.ErrorClass),
              list(top["Archives_share_%"]), fmt="{:.0f} %", xlabel=f"% архивов логов (всего {N_ARCH})", label_w=340)


# ================================================================ 6. главная функция
def main():
    needed = ["users", "orders", "transactions", "saved_payment_methods", "devices", "sessions", "adv_view_history",
              "user_connection_logs", "referral_code_used", "referral_history", "referral_config", "product",
              "product_periods", "product_period_discounts", "product_trial", "payment_providers", "external_accounts",
              "subscribe"]
    missing = [t for t in needed if not table_sources(t)]
    if missing:
        raise MissingData(", ".join(missing))
    if ONLY:                                    # служебный режим: только указанные этапы, без результатов
        stages = {"users": st_users, "orders": st_orders, "cards": st_cards, "devices": st_devices,
                  "adv": st_adv, "conn": st_conn, "logs": st_logs}
        for name in ONLY:
            if name == "sessions":
                st_sessions(st_users().pipe(lambda u_: u_.uid[u_.trial.notna()]).values)
            else:
                stages[name]()
        return
    users = st_users()
    od = st_orders()
    cards, dev = st_cards(), st_devices()
    ses = st_sessions(users.uid[users.trial.notna()].values)
    adv, conn, logs = st_adv(), st_conn(), st_logs()
    buy, end = prep_common(users, od)
    log("считаю гипотезы")
    reg = h_data(users, od, dev, ses, adv, conn, logs)
    h1(users, od, cards, dev, ses, buy)
    m2 = h2(users, adv, conn)
    curves, grid = h3(users, od, buy, end)
    by, rt = h4(od, buy)
    h5(users, buy, end)
    plat = h6(users, dev, buy, end)
    h7(od)
    ct = h8(logs)
    # запись результатов
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    pd.DataFrame(M, columns=["Hypothesis", "Metric", "Value", "Note"]).to_csv(
        os.path.join(OUT, "metrics.csv"), index=False, encoding="utf-8")
    for name, df in TABLES.items():
        df.to_csv(os.path.join(OUT, "tables", name + ".csv"), index=False, encoding="utf-8")
    draw_charts(reg, curves, grid, by, rt, m2, plat, ct)
    print(f"Готово: {len(M)} показателей, {len(TABLES)} таблиц, графики. Результат в папке {os.path.basename(OUT)}")


if __name__ == "__main__":
    try:
        main()
    except MissingData as e:
        sys.exit("Не найдены данные: " + str(e) + "\nФайлы дампа должны лежать в папке data (см. README.md, скрипт download_data.py).")
