from bisect import bisect_right
from datetime import date
from hashlib import sha256
import csv
import http.client
import json
import math
import os
from pathlib import Path
import tempfile

import exchange_calendars as xc

os.umask(0o077)
repo=Path.cwd()
parent=repo/"data/licencie"
multi=parent/"multi_asset_20261205"
dest=parent/"spy_cash_20261205"
if dest.exists():
    raise SystemExit("Capture SPY–cash déjà présente. Lire ses preuves avant toute acquisition.")
capture=json.loads((multi/"manifest.json").read_text())
controls=json.loads((multi/"source_receipt.json").read_text())
config=repo/"configs/portfolio.json"
assert controls["controls"]["SPY"]["splits_in_export"]==0
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
assert digest(multi/"SPY.csv")==capture["prices"]["SPY"]["sha256"]
assert digest(multi/"predictions_local.csv")==capture["forecasts"]["sha256"]
start,end="2021-01-04","2026-11-16"
cal=xc.get_calendar("XNYS", start=start, end=end)
dates=[t.date() for t in cal.sessions_in_range(start,end)]
assert len(dates)==1475
with (multi/"SPY.csv").open() as stream:
    quotes={date.fromisoformat(r["date"][:10]):r for r in csv.DictReader(stream)
            if start<=r["date"][:10]<=end}
assert list(quotes)==dates and all(float(row["splitFactor"])==1 for row in quotes.values())

def fetch(series,key,folder):
    connection=http.client.HTTPSConnection("markets.newyorkfed.org",timeout=15)
    try:
        connection.request("GET",f"/api/rates/secured/{series}/search.json?startDate={start}&endDate={end}",
                           headers={"Accept":"application/json"})
        response=connection.getresponse()
        if response.status!=200:
            raise ValueError(f"{series} : Fed de New York HTTP {response.status}")
        raw=response.read(2_000_001)
    finally:
        connection.close()
    assert 0<len(raw)<=2_000_000
    rows=json.loads(raw)["refRates"]
    output={date.fromisoformat(row["effectiveDate"]):float(row[key]) for row in rows}
    assert len(output)==len(rows) and all(math.isfinite(x) for x in output.values())
    (folder/f"nyfed_{series}.json").write_bytes(raw)
    return output,sha256(raw).hexdigest()

with tempfile.TemporaryDirectory(prefix=".cash-20261205-",dir=parent) as tmp:
    staging=Path(tmp)/"bundle"
    staging.mkdir()
    level, index_hash=fetch("sofrai","index",staging)
    rates, rates_hash=fetch("sofr","percentRate",staging)
    fixings=sorted(level)
    assert level.keys()==rates.keys() and min(level.values())>0
    assert fixings[0]==dates[0] and fixings[-1]==dates[-1]
    assert max((b-a).days for a,b in zip(fixings,fixings[1:]))<=5
    def accrue(a,b):
        return level[a]*(1+rates[a]*(b-a).days/36000)
    err=max(abs(accrue(a,b)-level[b]) for a,b in zip(fixings,fixings[1:]))
    assert err<=1.6e-8
    levels={}
    for d in dates:
        if d in level:
            levels[d]=level[d]
        else:
            a=fixings[bisect_right(fixings,d)-1]
            levels[d]=accrue(a,d)
    execution=staging/"execution.csv"
    with execution.open("w",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(["session","open_usd","spy_gross","cash_gross"])
        for a,b in zip(dates,dates[1:]):
            px=float(quotes[a]["open"])
            spy=(float(quotes[b]["open"])+float(quotes[b]["divCash"]))/px
            cash=levels[b]/levels[a]
            assert min(px,spy,cash)>0 and all(math.isfinite(x) for x in (px,spy,cash))
            writer.writerow([a,quotes[a]["open"],repr(spy),repr(cash)])
        writer.writerow([dates[-1],quotes[dates[-1]]["open"],"",""])
    auth=controls["authorization"]
    manifest={
        "scope":"spx_forecast_spy_cash_economic_research",
        "execution_contract":"SPY_USD_open_to_open_total_return_and_USD_cash_gross",
        "config_sha256":digest(config),
        "cash_definition":"USD, proxy Fed de New York SOFR Index / SOFR, dates de valeur, ACT/360, dernier fixing sur jours sans fixing, aucune information utilisée pour fixer les poids.",
        "rights":{"forecasts":auth,"spy_execution":auth,
                  "cash":"NY Fed, publication officielle des taux de référence, utilisée comme proxy dans le backtest local",
                  "derived_aggregates":"Restitution locale sous la confirmation écrite de l’utilisateur."},
        "forecasts":dict(capture["forecasts"],path="../multi_asset_20261205/predictions_local.csv"),
        "execution":{"path":execution.name,"sha256":digest(execution),
                     "source":"SPY Tiingo rapproché, distribution à l’ouverture ex-date réinvestie par convention, SOFR Index et SOFR NY Fed"},
    }
    receipt={"status":"PAIRED","source_spy_sha256":digest(multi/"SPY.csv"),
             "multi_source_receipt_sha256":digest(multi/"source_receipt.json"),
             "nyfed_sofrai_sha256":index_hash,"nyfed_sofr_sha256":rates_hash,
             "fixings":len(fixings),"sessions":len(dates),"factors":len(dates)-1,
             "missing_fixing_sessions_bridged":sum(d not in level for d in dates),
             "max_index_reconciliation_error":err}
    for filename,obj in (("manifest.json",manifest),("source_receipt.json",receipt)):
        (staging/filename).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")
    staging.rename(dest)
print(f"SPY–cash : {receipt['sessions']} séances de prix, {receipt['factors']} intervalles, cash rapproché avec la Fed de New York.")
