import json
from pathlib import Path
import pandas as pd,numpy as np
import run
from threadpoolctl import threadpool_limits
from course_research.evidence import aggregate_differences
from course_research.portfolio_input import load_portfolio_inputs
from course_research.multi_asset_input import load_multi_asset_inputs
from course_research.portfolio import portfolio_comparison
from course_research.multi_asset import compare_allocations
r=Path.cwd();folder=r/'results/runs/consolidation_cboe';out=folder/'comparaison_trajectoires';out.mkdir(exist_ok=True)
h=run.archived();keys=run.archived_keys(h);root=r/'data/licencie/reproduction_20261205';old=json.loads((r/'results/runs/20261206_refonte_v2/cli_historique_final.json').read_text())
report={}
for name,loader,cfg,filename in [('spy_cash',load_portfolio_inputs,'portfolio.json','portfolio'),('multi_asset',load_multi_asset_inputs,'multi_asset.json','comparison')]:
 sub='spy_cash_20261205' if name=='spy_cash' else 'multi_asset_20261205'
 raw=(r/'configs'/cfg).read_bytes();pred,prices,sessions,proof=loader(root/sub/'manifest.json',raw,h,keys)
 paths={}
 with threadpool_limits(limits=1):
  res=(portfolio_comparison if name=='spy_cash' else compare_allocations)(pred,prices,sessions,json.loads(raw),paths_out=paths)
 dif=aggregate_differences(old[name][filename],res);assert not dif,(name,dif[:5])
 reports={}
 for key,path in paths.items():
  f=out/f'{name}_FRED_{key}.csv';path.to_csv(f)
  new=pd.read_csv(folder/'calcul_4'/f'{name}_{key}.csv',index_col=0)
  prev=pd.read_csv(f,index_col=0);assert new.index.equals(prev.index) and set(new.columns)==set(prev.columns)
  numeric=new.select_dtypes(include='number').columns
  reports[key]={col:{'maximum_absolute':float((new[col]-prev[col]).abs().max()),'rows_changed':int(((new[col]-prev[col]).abs()>1e-14).sum())} for col in numeric}
 report[name]={'historical_aggregates_reproduced':True,'paths_before_after':reports}
(folder/'impact_economique.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
print('Anciennes valorisations et comparaison des poids/frais/richesses vérifiées. Aucun fit ni prévision nouvelle.')
