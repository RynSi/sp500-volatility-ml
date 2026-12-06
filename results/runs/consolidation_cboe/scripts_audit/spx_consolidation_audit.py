"""Audit the recorded Cboe migration without rerunning a fitted estimator."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

import run
from course_research.evidence import aggregate_differences, key_proof
from volatility_ml.models import qlike

ROOT=Path.cwd()
folder=ROOT/"results/runs/consolidation_cboe"
calculation=folder/"calcul_4"
data=json.loads((calculation/"resultat.json").read_text())
baseline=json.loads((folder/"etat_initial.json").read_text())
old=run.archived()
forecasts=pd.read_csv(calculation/"predictions_cboe.csv",index_col="origin",
                      parse_dates=["origin","label_end"],float_precision="round_trip")
assert key_proof(forecasts)==data["forecast"]["keys"]
assert sha256((calculation/"predictions_cboe.csv").read_bytes()).hexdigest()==data["forecast"]["forecasts_sha256"]
legacy=ROOT/"data/licencie/reproduction_20261205/multi_asset_20261205/predictions_local.csv"
assert run.digest(legacy)==run.archived_keys(old)["source_sha256"]["predictions_local.csv"]
fred=pd.read_csv(legacy,index_col="origin",parse_dates=["origin","label_end"],float_precision="round_trip")
assert key_proof(fred)==key_proof(forecasts)
assert forecasts.index.equals(fred.index)
results=json.loads((ROOT/"results/etudes_finales.json").read_text())["cboe"]
for field in ("ridge","rf","hgb"):
 assert data["forecast"]["selection"]["selected"][field]==old["selected"][field]
matching=[]
for study,item in results["resultats"].items():
 for grid,values in item["scores"].items():
  frame=forecasts.loc[forecasts.main] if grid=="principale" else forecasts
  for model,expected in values.items():
   if model not in frame or study=="garch" and model in {"ridge_ewma_vix_commun","ridge_garch_vix"}:continue
   from volatility_ml.models import metrics
   actual=metrics(frame.y,frame[model],frame.ewma)
   compare={k:v for k,v in expected.items() if k in actual}
   drift=aggregate_differences(compare,{k:actual[k] for k in compare},f"{study}.{grid}.{model}")
   assert not drift, drift
   matching.append(f"{study}.{grid}.{model}")
# Reuse of depth requires unchanged source definitions and explicit settings.
science_files=["src/volatility_ml/data.py","src/volatility_ml/models.py","src/volatility_ml/pipeline.py",
 "src/volatility_ml/garch.py","src/course_research/model_studies.py","src/course_research/garch_box.py",
 "src/course_research/depth.py","src/course_research/depth_qlike.py",
 "src/course_research/depth_stats.py","src/course_research/depth_input.py",
 "src/course_research/depth_reuse.py","src/course_research/depth_retrospective.py"]
unchanged=[]
for file in science_files:
 original=subprocess.check_output(["git","show",baseline["base"]+":"+file],text=True)
 def executable(s):
  tree=ast.parse(s)
  if tree.body and isinstance(tree.body[0],ast.Expr) and isinstance(tree.body[0].value,ast.Constant) and isinstance(tree.body[0].value.value,str):
   tree.body.pop(0)
  return ast.dump(tree,include_attributes=False)
 assert executable(original)==executable((ROOT/file).read_text()),file
 unchanged.append(file)
for cfg in ("configs/experiment.json","configs/profondeur.json","configs/profondeur_retrospective.json","results/protocole.json"):
 assert run.digest(ROOT/cfg)==baseline["sha256"][cfg]
depth=json.loads((ROOT/"results/profondeur_cboe.json").read_text())
assert depth["noyau"]["etat"]==depth["etendu"]["etat"]==depth["retrospectif_vix"]["resultat"]["etat"]=="VALIDE"
source=data["source_audit"]["intersection"]
assert source["spx"]["different"]==30 and source["vix"]["different"]==0
comp={}
for name in data["forecast"]["evaluation"]["main_metrics"]:
 for grid in ("main_metrics","daily_metrics"):
  current=data["forecast"]["evaluation"][grid][name]
  previous=old["main"][grid][name] if grid=="main_metrics" else json.loads((ROOT/"results/grille_dense_historique.json").read_text())[grid][name]
  comp[f"{grid}.{name}"]={
   k:{"old":previous[k],"current":v,"absolute":v-previous[k],
      "relative":(v-previous[k])/abs(previous[k]) if previous[k] else None}
   for k,v in current.items() if isinstance(v,(int,float)) and previous[k] is not None}
ranking={}
for grid in ("main_metrics","daily_metrics"):
 new=data["forecast"]["evaluation"][grid]
 original=old["main"][grid] if grid=="main_metrics" else json.loads((ROOT/"results/grille_dense_historique.json").read_text())[grid]
 ranking[grid]={"old":sorted(original,key=lambda k:original[k]["QLIKE"]),
                "current":sorted(new,key=lambda k:new[k]["QLIKE"])}
effects={}
for name in forecasts.select_dtypes(include="number").columns.intersection(fred.columns):
 delta=forecasts[name]-fred[name]
 denom=fred[name].abs().replace(0,np.nan)
 effects[name]={"changed":int(delta.ne(0).sum()),"max_absolute":float(delta.abs().max()),
                "mean_absolute":float(delta.abs().mean()),"max_relative":float((delta.abs()/denom).max())}
output={"status":"PARTIAL_AUDIT","reference_base":baseline["base"],
 "matched_cboe_reference_scores":matching,"unchanged_scientific_sources":unchanged,
 "depth_reuse":{"contrats":1034,"status":"INPUTS_SETTINGS_AND_SCIENTIFIC_CODE_UNCHANGED",
               "provenance":"retained original execution, not rerun by this audit"},
 "metrics_before_after":comp,"rankings":ranking,"forecasts_before_after":effects,
 "main_keys":key_proof(forecasts),
 "solver_comparability":"ML: source changed, same estimator. GARCH: source and numerical solver changed, effects confounded.",
 "remaining":["economic paths and parameter differences","notebooks and CLI alignment","course and slides","independent final review"]}
(folder/"audit_migration.json").write_text(json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
print("Références Cboe appariées:",len(matching))
print("Noyaux scientifiques inchangés:",len(unchanged))
print("Origines:",output["main_keys"])
print("Restant:",output["remaining"])
