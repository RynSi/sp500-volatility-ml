import json,shutil,hashlib
from pathlib import Path
import pandas as pd,numpy as np
import run
from course_research.evidence import aggregate_differences
r=Path.cwd(); snap=Path((r/'results/runs/consolidation_cboe/livrables_figes.txt').read_text().strip());dest=r/'results/runs/consolidation_cboe/validation_livrables'
if not dest.exists():
 shutil.copytree(snap/'results/runs/cli_cboe_sans_FRED',dest/'cli')
 audit_path=snap/'results/runs/notebook_v2_xb2q01zc/audit_local.json'
 shutil.copytree(audit_path.parent,dest/'notebook')
 a=json.loads(audit_path.read_text());shutil.copytree(snap/a['profondeur_chemin'],dest/'profondeur')
 shutil.copy('/tmp/spx_livrables_local.ipynb',dest/'local_execute.ipynb')
a=json.loads((dest/'notebook/audit_local.json').read_text());cli=json.loads((dest/'cli/resultat.json').read_text())
report={}
def science(x):
 if isinstance(x,dict):return {k:science(v) for k,v in x.items() if k not in ['seconds','runtime','private_first_decision']}
 if isinstance(x,list):return [science(v) for v in x]
 return x
def equal(key,x,y):
 dif=aggregate_differences(science(x),science(y));assert not dif,(key,dif[:15]);report[key]={'divergences':0}
equal('principal_cli_notebook',cli['forecast'],a['forecast'])
equal('budget_cli_notebook',cli['economic']['risk_budget'],a['risk_budget']['risk_budget'])
for k,field in [('spy_cash','portfolio'),('multi_asset','comparison')]:equal(k+'_cli_notebook',cli['economic'][k][field],a[k][field])
for prefix in ['spy_cash','multi_asset']:
 paths=list((dest/'cli').glob(prefix+'_*.csv'));assert paths
 # actual paths in notebook runtime are returned to plotting, not persisted as separate CSV;
 # results include every block and same economic engine, compare its full JSON above.
 report[prefix+'_saved_paths']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
final=json.loads((r/'results/cboe_principal.json').read_text());equal('reference_principale',final['main'],cli['forecast']['evaluation']);equal('reference_budget',final['risk_budget'],cli['economic']['risk_budget'])
all_d=json.loads((r/'results/profondeur_cboe.json').read_text())
for name,archive,key in [('noyau','cli_noyau','noyau'),('etendu','cli_etendu','etendu'),('vix_reconstruit','cli_vix_reconstruit','retrospectif_vix')]:
 folder=dest/'profondeur'/name;v=json.loads((folder/'resultat.json').read_text());assert v['etat']=='VALIDE'
 expected=all_d[key]['resultat'] if key=='retrospectif_vix' else all_d[key]
 equal(name+'_scores',expected['scores'],v['scores'])
 for fname in ['previsions_locales.csv','validation_locale.csv','matrice_avant_fit.json','validation_avant_evaluation.json']:
  old=r/'results/runs/20261206_refonte_v2'/archive/fname
  assert old.read_bytes()==(folder/fname).read_bytes(),(name,fname)
 report[name+'_outputs_identiques']={f:hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in ['previsions_locales.csv','validation_locale.csv']}
 assert v['provenance']['sources_stables'] and v['provenance']['captures_stables']
# independently verify scalar Y20 and scaler moments; no estimator or gradient re-evaluated.
p=run.prepare_cboe_comparisons(r/'data/licencie/cboe_20261205');frame=p['panel'];prices=p['prices'] if 'prices' in p else None
csv=pd.read_csv(dest/'cli/predictions_cboe.csv',index_col='origin',parse_dates=['origin','label_end'],float_precision='round_trip')
from volatility_ml.data import read_series,annual_folds
raw=run.cboe_prices(r/'data/licencie/cboe_20261205',p['config']['end'])[0]['spx'].loc['2016-12-01':]
errs=[]
for date,row in csv.iterrows():
 i=raw.index.get_loc(date);re=np.log(raw.iloc[i+1:i+21].to_numpy()/raw.iloc[i:i+20].to_numpy());errs.append(abs(float(re@re/20)-row.y))
assert max(errs)<1e-14
report['y20_scalaire']={'origines':len(errs),'erreur_max':max(errs)}
folds={cut.date().isoformat():train for _,cut,train,_ in annual_folds(frame,p['config']['test_start'],p['config']['end'],p['config']['horizon'],spacing=1)}
scaler=0
for row in cli['model_details']:
 if 'mean' not in row:continue
 train=folds[row['cutoff']]
 for col,m in row['mean'].items():
  x=train[col].to_numpy();assert np.isclose(x.mean(),m,rtol=1e-12,atol=1e-14);assert np.isclose(x.std(),row['scale'][col],rtol=1e-12,atol=1e-14);scaler+=1
report['moments_train_only']={'colonnes_controlees':scaler}
# old vs new annual coefficients, GARCH, counters and economic aggregates; absence of old smearing is explicit.
old=json.loads((r/'results/runs/20261206_refonte_v2/cli_historique_final.json').read_text())
report['annees_avant_apres']={'FRED':old['forecast']['evaluation']['annual_fit_audit'],'Cboe':cli['forecast']['evaluation']['annual_fit_audit']}
report['ancien_smearing_et_scalers']='Pas de vecteur de smearing ancien conservé dans le reçu CLI. Moments Cboe vérifiés indépendamment sur le train; coefficients annuels et prévisions FRED archivés comparés. Aucune identité des smearing anciens/nouveaux prétendue.'
report['economies_avant_apres']={k:{'ancien':old[k][field],'Cboe':cli['economic'][k][field]} for k,field in [('spy_cash','portfolio'),('multi_asset','comparison')]}
report['cli_sans_FRED']={'raw_absent':not (snap/'data/licencie/reproduction_20261205/raw').exists(),'ancien_csv_absent':not (snap/'data/licencie/reproduction_20261205/multi_asset_20261205/predictions_local.csv').exists()}
assert all(report['cli_sans_FRED'].values());assert not a['incidents'];assert all(v in ['VÉRIFIÉ','CALCULÉ'] for v in a['etats'].values())
report['etats_notebook']=a['etats'];report['status']='SCIENTIFIC_PARITY_VERIFIED_DOCUMENTS_PENDING'
(r/'results/runs/consolidation_cboe/parite_finale.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
print(report['status'],report['y20_scalaire'],report['moments_train_only'])
