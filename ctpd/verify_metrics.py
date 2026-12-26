import csv
from pathlib import Path
for row in csv.DictReader((Path(__file__).parent/'paired_summary.csv').open()):
    if row['method']!='projected' or row['comparator']!='fixed':
        continue
    old,new=int(row['comparator_harm']),int(row['method_harm'])
    rate=100*(old-new)/old
    assert abs(rate-float(row['net_suppression_pct']))<1e-8
    print(row['condition'], f'{float(row["comparator_accuracy_pct"]):.3f}% -> {float(row["method_accuracy_pct"]):.3f}%', f'{old} -> {new}', f'{rate:.2f}% reduction')
