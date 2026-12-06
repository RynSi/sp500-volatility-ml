import json,hashlib
from pathlib import Path
import run
from threadpoolctl import threadpool_limits
r=Path.cwd();folder=r/'results/runs/consolidation_cboe';out=folder/'parametres_avant_apres';out.mkdir(exist_ok=True)
h=run.archived();data=r/'data/licencie/reproduction_20261205'
prices,cfg,_=run.historical_prices(data/'raw',h,permission=data/'autorisation.json');panel=run.make_panel(prices,cfg);keys=run.archived_keys(h);plan=run.historical_plan(panel,cfg,keys);details=[]
with threadpool_limits(limits=1):
 pred,folds=run.predict_folds(cfg,panel,h['selected'],validated_plan=plan,model_details=details)
raw=pred.to_csv(index_label='origin').encode();sha=hashlib.sha256(raw).hexdigest();assert sha==keys['source_sha256']['predictions_local.csv'],sha
pred.to_csv(out/'previsions_FRED_reconstruites.csv',index_label='origin')
old=[{**a,'cutoff':a['cutoff'].date().isoformat()} for a in details]
new=json.loads((folder/'validation_livrables/cli/resultat.json').read_text())['model_details']
assert [(a['model'],a['cutoff']) for a in old]==[(a['model'],a['cutoff']) for a in new]
report=[]
for a,b in zip(old,new):
 row={'model':a['model'],'cutoff':a['cutoff'],'smearing_FRED':a['smearing'],'smearing_Cboe':b['smearing'],'difference_smearing':b['smearing']-a['smearing']}
 for field in ['mean','scale','coefficients']:
  if field in a:
   assert a[field].keys()==b[field].keys();row[field]={'FRED':a[field],'Cboe':b[field],'difference':{k:b[field][k]-a[field][k] for k in a[field]}}
 report.append(row)
result={'statut':'RECONSTRUCTION_HISTORIQUE_CONFORME_ET_COMPARAISON_CONTROLEE','previsions_FRED_sha256':sha,'nombre_contrats_modele_annee':len(report),'portee':'Reconstruction nécessaire des diagnostics absents du reçu historique; aucun changement au protocole et identité exacte des anciennes prévisions. Ce sont des diagnostics reconstruits, pas une trace prétendument conservée depuis le premier fit.','comparaisons':report,'parametres_FRED':old}
(out/'comparaison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
print(result['statut'],len(report),sha)
