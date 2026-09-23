"""Attempt the SIC diagnostic on the actual N2 design, without invented signals.

Usage: python experiments/n2_signal_invariance.py RESULT.json --output REPORT.json
Gross returns on entry notional are observable here; they are NOT R-multiples.
Only custom return statistics are specified. Default R-level estimators must not
be applied without independently recorded initial risk.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import sic


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    raw=args.input.read_bytes()
    data=json.loads(raw.decode('utf-8-sig'))
    trades=data['totalPerformance']['closedTrades']
    returns=np.array([t['profitLoss']/(t['entryPrice']*t['quantity']) for t in trades])
    # One supplied algorithm/run: do not relabel years, individual trades, or
    # adaptive thresholds as independently generated alternative entry signals.
    sequences={('N2_observed_entry_rule','N2_observed_exit_policy'):[returns]}
    report={
        'module':'sic','version':sic.__version__,
        'input_sha256':hashlib.sha256(raw).hexdigest(),
        'signals':1,'architectures':1,'histories':1,'closed_trades':len(trades),
        'input_unit':'gross P&L divided by entry notional; NOT R-multiples',
        'default_r_statistics_used':False,
        'scope':'Test feasibility on the supplied N2 history, not a LEAN backtest',
    }
    try:
        design=sic.Design(sequences)
        report['diagnostic']=sic.measure(design,{
            'mean_gross_return':lambda x:float(np.mean(x)),
            'positive_gross_return_share':lambda x:float(np.mean(x>0)),
        },independent_replicates=False)
    except ValueError as e:
        report['status']='NOT_TESTABLE_ON_SUPPLIED_DESIGN'
        report['module_message']=str(e)
        report['measure_executed']=False
    report['invariance_established']=False
    report['signal_leakage_established']=False
    report['missing_for_conditional_test']=[
        'Alternative entry rules evaluated under the same fixed exit architecture.',
        'A sampling/replication plan that justifies the conditional diagnostic; trades are not replicate histories.',
        'Initial-risk records if testing stop/target/reward-risk statistics in R units.',
    ]
    report['n2_specific_design_note']='N2 also uses a signal-dependent threshold exit. Hold that exit rule and its information inputs fixed when changing entry rules, or explicitly define and cross the changed exit architectures.'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
