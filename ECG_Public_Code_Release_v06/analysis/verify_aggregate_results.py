import pandas as pd,numpy as np,json,hashlib
from pathlib import Path
import argparse
cli=argparse.ArgumentParser(description='Verify exported aggregate result tables.')
cli.add_argument('results_dir',type=Path)
R=cli.parse_args().results_dir
def read(name):return pd.read_csv(R/name)
v=read('MultiSeed_Architecture_Study/recovery_all_runs.csv')
vs=read('MultiSeed_Architecture_Study/recovery_multiseed_summary.csv')
t=read('Final_Evaluation/native_test_results.csv')
ts=read('Final_Evaluation/native_test_multiseed_summary.csv')
p=read('Final_Evaluation/native_test_per_class.csv')
ci=read('Final_Evaluation/final_bootstrap_intervals.csv')
pair=read('Final_Evaluation/final_paired_bootstrap.csv')
noise=read('Final_Evaluation/Robustness_And_Latency/noise_robustness_results.csv')
npc=read('Final_Evaluation/Robustness_And_Latency/noise_per_class.csv')
lat=read('Final_Evaluation/Robustness_And_Latency/latency_results.csv')
rawlat=read('Final_Evaluation/Robustness_And_Latency/latency_raw_timings.csv')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
assert len(v)==18 and set(v.Seed)=={42,123,2026} and not v.duplicated(['ID','Seed']).any()
assert len(t)==46 and len(p)==230 and set(t.Subset)=={'pilot_unexposed','full_fold10'}
for row in vs.itertuples():
 g=v[v.ID==row.ID]
 assert len(g)==row.Seeds==3
 for col,m in [('AUROC','AUROC'),('AUPRC','AP'),('F1','F1')]:
  eq(g[col].mean(),getattr(row,m+'_Mean'));eq(g[col].std(ddof=1),getattr(row,m+'_SD'))
for row in ts.itertuples():
 g=t[(t.Subset==row.Subset)&(t.ID==row.ID)]
 assert len(g)==row.Seeds==3
 for col in ['AUROC','AP','F1']:
  eq(g[col].mean(),getattr(row,col+'_Mean'));eq(g[col].std(ddof=1),getattr(row,col+'_SD'))
for row in t.itertuples():
 g=p[(p.Subset==row.Subset)&(p.Model==row.Model)]
 assert len(g)==5
 for col in ['AUROC','AP','F1']:eq(g[col].mean(),getattr(row,col))
tindex=t.set_index(['Subset','Model'])
for row in ci.itertuples():
 eq(row.AUROC,tindex.loc[(row.Subset,row.Model),'AUROC'])
 assert row.Valid_Bootstraps==2000 and row.CI95_Lower<row.CI95_Upper
for row in pair.itertuples():
 a,b=row.Comparison.split(' vs ')
 eq(row.Difference_pp,100*(tindex.loc[(row.Subset,a),'AUROC']-tindex.loc[(row.Subset,b),'AUROC']))
 assert row.Valid_Bootstraps==2000
assert len(noise)==63 and len(npc)==315
for row in noise.itertuples():
 n=npc[(npc.Model==row.Model)&(npc.Noise==row.Noise)&(npc.SNR_dB==row.SNR_dB)]
 assert len(n)==5
 for m in ['AUROC','AP','F1']:
  eq(n[m].mean(),getattr(row,m))
  eq(100*(tindex.loc[('pilot_unexposed',row.Model),m]-getattr(row,m)),getattr(row,m+'_Drop_pp'))
assert len(lat)==14 and len(rawlat)==700
for row in lat.itertuples():
 a=rawlat[(rawlat.Model==row.Model)&(rawlat.Batch_Size==row.Batch_Size)].Latency_ms.to_numpy()
 assert len(a)==50
 eq(np.mean(a),row.Mean_ms);eq(np.median(a),row.Median_ms);eq(np.percentile(a,95),row.P95_ms);eq(np.std(a,ddof=1),row.SD_ms);eq(row.Batch_Size/(np.mean(a)/1000),row.Records_per_second)
checks=read('Final_Evaluation/checkpoint_validation_check.csv')
assert len(checks)==21 and (checks.Status=='PASS').all() and (checks.ValidationMaxAbsError==0).all()
protocol=R/'Final_Evaluation/locked_native_test_protocol.json'
env=json.loads((R/'Final_Evaluation/Robustness_And_Latency/implementation_and_environment.json').read_text())
assert hashlib.sha256(protocol.read_bytes()).hexdigest()==env['protocol_sha256']
pa=json.loads(protocol.read_text())
assert len(pa['model_manifest'])==21 and pa['primary_subset']['records']==2045 and pa['primary_subset']['patients']==1789
wa=json.loads((R/'Final_Evaluation/waveform_audit.json').read_text())
assert wa['records_checked']=={'train':12,'val':12,'test':2158} and all(x==0 for x in wa['max_abs_error'].values())
snr=read('Final_Evaluation/Robustness_And_Latency/noise_snr_audit.csv')
assert len(snr)==9 and (snr.Record_Leads_With_Measurable_SNR==2045*12).all()
np.testing.assert_allclose(snr.SNR_dB,snr.Median_Achieved_SNR_dB,rtol=0,atol=1e-5)
print('All aggregate checks passed: 18 validation runs, 46 native test rows, 230 class rows, 14 patient-bootstrap intervals, 6 paired intervals, 63 corruption rows, 315 class rows, 14 latency summaries, 700 timings, 21 checkpoint checks, linked protocol hash')
for k in ['pilot_unexposed','full_fold10']:
  st=ts[ts.Subset==k].set_index('ID')
  print(k, 'A01 minus A00 mean AUROC pp', 100*(st.loc['A01','AUROC_Mean']-st.loc['A00','AUROC_Mean']), 'A04 minus A00',100*(st.loc['A04','AUROC_Mean']-st.loc['A00','AUROC_Mean']))
print('Parameter reduction',100*(1-1110191/2505141))
for b in [1,64]:
 l=lat[lat.Batch_Size==b].set_index('Model')
 print('Latency reduction batch',b, 'mean',100*(1-l.loc['M09+M11','Mean_ms']/l.loc['M12','Mean_ms']),'median',100*(1-l.loc['M09+M11','Median_ms']/l.loc['M12','Median_ms']))
