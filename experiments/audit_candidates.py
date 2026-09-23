"""Read-only record audit. No market backtest or invariance certification."""
import csv,json,hashlib
from pathlib import Path
from decimal import Decimal as D
from collections import Counter,defaultdict
from datetime import datetime

import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sic import evaluate_history, ORIGINAL_STATISTICS
BASE=ROOT/'inputs/candidates'
OUT=ROOT/'results/candidates'
OUT.mkdir(exist_ok=True)
def dt(s):return datetime.fromisoformat(s.replace('Z','+00:00'))
reports={}
for n in (1,2,3,4,5):
 folder=BASE/f'N{n}'
 path=folder/'result.json'
 data=json.loads(path.read_text(encoding='utf-8-sig'),parse_float=D)
 trades=data['totalPerformance']['closedTrades'];orders=data['orders']
 issues=[];durations=[];used=Counter();tags=Counter()
 for i,t in enumerate(trades):
  dur=(dt(t['exitTime'])-dt(t['entryTime'])).total_seconds()/86400;durations.append(dur)
  if dur<0:issues.append([i,'negative_duration'])
  sign=1 if t['direction']==0 else -1
  if abs(sign*(t['exitPrice']-t['entryPrice'])*t['quantity']-t['profitLoss'])>D('.011'):issues.append([i,'pnl_arithmetic'])
  if t['quantity']<=0 or t['totalFees']<0:issues.append([i,'quantity_or_fee'])
  for oid in t['orderIds']:
   used[oid]+=1
   if str(oid) not in orders:issues.append([i,'missing_order',oid])
  if t['orderIds']:tags[orders.get(str(t['orderIds'][-1]),{}).get('tag','')]+=1
 gross=sum((t['profitLoss'] for t in trades),D(0));fees=sum((t['totalFees'] for t in trades),D(0))
 stats=data['totalPerformance']['tradeStatistics']
 if abs(gross-D(stats['totalProfitLoss']))>D('.011'):issues.append(['aggregate_pnl'])
 if abs(fees-D(stats['totalFees']))>D('.011'):issues.append(['aggregate_fees'])
 # Union of active completed lots by symbol. Lots are not separate positions.
 events=defaultdict(list)
 for t in trades:
  if t['entryTime']==t['exitTime']:continue
  sym=t['symbols'][0]['value']
  events[t['entryTime']].append((sym,1));events[t['exitTime']].append((sym,-1))
 active=Counter();peak=0;peaklots=0;witness=None
 for time in sorted(events):
  for sym,change in events[time]:active[sym]+=change
  symbols=sorted(s for s,v in active.items() if v>0)
  peaklots=max(peaklots,sum(active.values()))
  if len(symbols)>peak:peak=len(symbols);witness={'time':time,'symbols':symbols}
 # Filled-order net quantity reconstruction; no invented order for equal times.
 ev=defaultdict(list)
 for o in orders.values():
  if o['status']==3:ev[o['lastFillTime']].append(o)
 qty=defaultdict(D);op=0;ow=None
 for time in sorted(ev):
  for o in ev[time]:qty[o['symbol']['value']]+=o['quantity']
  syms=sorted(s for s,q in qty.items() if abs(q)>D('0.00000001'))
  if len(syms)>op:op=len(syms);ow={'time':time,'symbols':syms}
 # Compare multisets, avoiding silent overwrites of repeated trade keys.
 csvpath=folder/'earlier_trades.csv'
 with csvpath.open(encoding='utf-8-sig',newline='') as f:old=list(csv.DictReader(f))
 def key(t):return (t['symbols'][0]['value'],t['entryTime'],t['exitTime'])
 oldkeys=Counter((t['Symbols'],t['Entry Time'],t['Exit Time']) for t in old)
 newkeys=Counter(key(t) for t in trades)
 fullold=Counter((t['Symbols'],t['Entry Time'],t['Exit Time'],*(D(t[k]) for k in ['Entry Price','Exit Price','Quantity','P&L','Fees'])) for t in old)
 fullnew=Counter((*key(t),*(t[k] for k in ['entryPrice','exitPrice','quantity','profitLoss','totalFees'])) for t in trades)
 code=folder/'main.py'
 report=dict(candidate=n,input=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),code_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),status=data['state']['Status'],runtime_error=data['state']['RuntimeError'],dates=data['algorithmConfiguration'],closed_lots=len(trades),order_count=len(orders),order_statuses=dict(Counter(o['status'] for o in orders.values())),consistency_issues=issues,closed_gross_pnl=gross,closed_fees=fees,closed_net_pnl=gross-fees,max_closed_lot_days=max(durations),closed_lots_above_8_elapsed_days=sum(v>8 for v in durations),closed_lots_above_8_calendar_days=sum((dt(t['exitTime']).date()-dt(t['entryTime']).date()).days>8 for t in trades),max_symbols_closed_lot_union=peak,max_simultaneous_closed_lots=peaklots,closed_union_witness=witness,max_symbols_filled_order_reconstruction=op,order_witness=ow,final_net_order_quantities=dict(qty),reused_order_ids=sum(v>1 for v in used.values()),exit_tags=dict(tags),csv_rows=len(old),matching_symbol_times=sum((oldkeys&newkeys).values()),matching_full_numeric_rows=sum((fullold&fullnew).values()),csv_only_symbol_times=sum((oldkeys-newkeys).values()),json_only_symbol_times=sum((newkeys-oldkeys).values()),initial_risk='Not reconstructed from P&L; no fabricated R denominator',caveats=['Completed lots may be partial exits, not independent position histories.','Filled-order reconstruction assumes complete fills and no unrecorded quantity adjustments; corporate actions require separate reconciliation.','Source/executed-version correspondence is not authenticated.'],backtest_reexecuted=False)
 returns=np.array([float(t['profitLoss']/(t['entryPrice']*t['quantity'])) for t in trades])
 report['history_readings']=evaluate_history(returns, {'mean_gross_entry_notional_return':ORIGINAL_STATISTICS['mean'], 't_descriptive':ORIGINAL_STATISTICS['t'], 'skewness_original_formula':ORIGINAL_STATISTICS['skewness'], 'positive_gross_share':lambda x:float(np.mean(x>0))},unit='gross P&L / entry notional; NOT R')
 report['history_readings']['inference']='No t-test p-value: closed lots are dependent and may be partial exits.'
 report['geometry_status']='NOT_IDENTIFIED: no verified initial-risk denominator per position in the supplied export'
 reports[str(n)]=report
 (OUT/f'N{n}.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
 print(json.dumps({k:v for k,v in report.items() if k not in ['dates','exit_tags','caveats']},default=str))
(OUT/'all.json').write_text(json.dumps(reports,indent=2,default=str),encoding='utf-8')
