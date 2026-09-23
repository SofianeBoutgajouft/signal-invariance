"""N2-only consistency checks of a supplied result JSON; no LEAN execution.

python experiments/audit_n2_json.py RESULT.json --output results/n2_reference
The checks assume N2's single-symbol, fully filled, two-order closed trades.
"""
import argparse
from collections import Counter
from datetime import datetime
from decimal import Decimal
import hashlib
import json
from pathlib import Path


def audit(path):
    d=json.loads(path.read_text(encoding='utf-8-sig'),parse_float=Decimal)
    ts=d['totalPerformance']['closedTrades']; orders=d['orders']
    trade_stats=d['totalPerformance']['tradeStatistics']
    config=d['algorithmConfiguration']; checks=[]
    def check(name,ok,detail):
        checks.append(dict(check=name,status='PASS' if ok else 'FAIL',detail=detail))
    dt=lambda s: datetime.fromisoformat(s.replace('Z','+00:00'))
    dec=lambda x: Decimal(str(x))
    check('reported_completed',d['state']['Status']=='Completed' and not d['state']['RuntimeError'],d['state']['Status'])
    check('closed_trade_count',len(ts)==int(trade_stats['totalNumberOfTrades']),len(ts))
    check('order_count',len(orders)==int(d['statistics']['Total Orders']),len(orders))
    check('unique_trade_ids',len({t['id'] for t in ts})==len(ts),len(ts))
    check('order_ids_match_keys',all(str(o['id'])==k for k,o in orders.items()),len(orders))
    check('btc_only',all([s['value'] for s in t['symbols']]==['BTCUSD'] for t in ts)
          and all(o['symbol']['value']=='BTCUSD' for o in orders.values()),'BTCUSD')
    check('all_orders_filled',all(o['status']==3 for o in orders.values()),dict(Counter(o['status'] for o in orders.values())))
    check('long_trades',all(t['direction']==0 for t in ts),len(ts))
    check('positive_durations',all(dt(t['exitTime'])>dt(t['entryTime']) for t in ts),len(ts))
    check('within_configured_period',all(dt(config['startDate'])<=dt(t['entryTime'])<dt(t['exitTime'])<=dt(config['endDate']) for t in ts),[config['startDate'],config['endDate']])
    check('positive_prices_quantities_nonnegative_fees',all(all(dec(t[k]).is_finite() and dec(t[k])>0 for k in ['entryPrice','exitPrice','quantity']) and dec(t['totalFees']).is_finite() and dec(t['totalFees'])>=0 for t in ts),len(ts))
    pnl_errors=[];matching_errors=[];exit_tags=Counter();refs=[]
    for i,t in enumerate(ts):
        expected=(dec(t['exitPrice'])-dec(t['entryPrice']))*dec(t['quantity'])
        if abs(expected-dec(t['profitLoss']))>Decimal('.011'):pnl_errors.append(i)
        ids=t['orderIds'];refs.extend(str(x) for x in ids)
        if len(ids)!=2 or any(str(x) not in orders for x in ids):
            matching_errors.append(i);continue
        a,b=[orders[str(x)] for x in ids]
        ok=(a['lastFillTime']==t['entryTime'] and b['lastFillTime']==t['exitTime']
            and dec(a['price'])==dec(t['entryPrice']) and dec(b['price'])==dec(t['exitPrice'])
            and dec(a['quantity'])==dec(t['quantity']) and dec(b['quantity'])==-dec(t['quantity']))
        if not ok:matching_errors.append(i)
        exit_tags[b.get('tag','')]+=1
    check('trade_gross_pnl_arithmetic',not pnl_errors,{'bad_trade_indices':pnl_errors,'usd_tolerance':'0.011'})
    check('entry_exit_order_reconciliation',not matching_errors,{'bad_trade_indices':matching_errors})
    check('no_order_reused_across_closed_trades',len(refs)==len(set(refs)),len(refs))
    gross=sum(dec(t['profitLoss']) for t in ts)
    fees=sum(dec(t['totalFees']) for t in ts)
    wins=sum(dec(t['profitLoss'])>0 for t in ts)
    netwins=sum(dec(t['profitLoss'])-dec(t['totalFees'])>0 for t in ts)
    check('gross_pnl_total',abs(gross-dec(trade_stats['totalProfitLoss']))<=Decimal('.01'),gross)
    check('closed_fee_total',abs(fees-dec(trade_stats['totalFees']))<=Decimal('.0001'),fees)
    check('win_flags_match_gross_pnl',all(t['isWin']==(dec(t['profitLoss'])>0) for t in ts),wins)
    check('gross_winning_trade_count',wins==int(trade_stats['numberOfWinningTrades']),wins)
    chronological=sorted(orders.values(),key=lambda o:(dt(o['lastFillTime']),o['id']))
    quantity=Decimal(0);pyramiding=[];negative=[];active_intervals=[];entered=None
    for o in chronological:
        q=dec(o['quantity'])
        if q>0 and quantity>Decimal('.00000001'):pyramiding.append(o['id'])
        if quantity==0 and q>0:entered=o['lastFillTime']
        quantity+=q
        if quantity<Decimal('-.00000001'):negative.append(o['id'])
        if quantity==0 and entered:
            active_intervals.append((entered,o['lastFillTime']));entered=None
    check('no_observed_pyramiding',not pyramiding,pyramiding)
    check('no_observed_short_exposure',not negative,negative)
    check('flat_to_flat_count',len(active_intervals)==len(ts),len(active_intervals))
    check('recorded_exit_tag_vocabulary',set(exit_tags)<= {'ATR stop hit','Exit threshold'},dict(exit_tags))
    portfolio=d['totalPerformance']['portfolioStatistics']
    rate=(dec(portfolio['endEquity'])-dec(portfolio['startEquity']))/dec(portfolio['startEquity'])
    check('reported_return_arithmetic',abs(rate-dec(portfolio['totalNetProfit']))<=Decimal('.00005'),rate)
    all_fees=dec(d['statistics']['Total Fees'].replace('$','').replace(',',''))
    check('global_fees_not_below_closed_fees',all_fees>=fees,all_fees-fees)
    return dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                scope='N2 supplied JSON only; all checks are record-level consistency checks, not authentication.',
                checks=checks,passed=sum(c['status']=='PASS' for c in checks),failed=sum(c['status']=='FAIL' for c in checks),
                closed_trades=len(ts),orders=len(orders),closed_gross_pnl=gross,closed_fees=fees,closed_net_pnl=gross-fees,
                gross_wins=wins,net_wins=netwins,gross_win_fraction=Decimal(wins)/len(ts),net_win_fraction=Decimal(netwins)/len(ts),
                exit_tags=dict(exit_tags),max_observed_instruments=1 if chronological else 0,
                max_closed_holding_days=max((dt(t['exitTime'])-dt(t['entryTime'])).total_seconds()/86400 for t in ts),
                final_quantity_from_filled_orders=quantity,unclosed_entry_time=entered,
                initial_risk_recovery='NOT_IDENTIFIED: entry-time stop and risk history absent',
                atr_execution_rule='NOT_TESTED: no market bars or ATR/stop trajectory',
                signal_invariance='NOT_TESTED: no alternative signals at fixed architecture',
                configured_limit_identification='NOT_IDENTIFIED from observed maximum',
                backtest_reexecuted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.input);a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'audit.json').write_text(json.dumps(result,indent=2,default=str)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,default=str))
    if result['failed']:raise SystemExit(1)


if __name__=='__main__':main()
