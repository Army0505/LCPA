#!/usr/bin/env python3
"""Merge evaluation records from JSONL or JSON-array files and remove duplicates.

Records are keyed by (method, seed, protocol, run); later inputs replace earlier
ones with the same key. Outputs separate JSONL files for the last and best
protocols, matching the archived detection_eval_{last,best}.jsonl layout.
"""
import argparse
import json
import os


def load_records(path):
    if path.endswith('.json'):
        with open(path) as fh:
            data = json.load(fh)
        return data if isinstance(data, list) else [data]
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+', help='JSONL or JSON-array evaluation files')
    ap.add_argument('--out-last', required=True)
    ap.add_argument('--out-best', required=True)
    a = ap.parse_args()

    records = {}
    for path in a.inputs:
        for row in load_records(path):
            key = (row['method'], int(row['seed']), row['protocol'], row['run'])
            records[key] = row

    by_protocol = {'last': [], 'best': []}
    for row in records.values():
        if row['protocol'] in by_protocol:
            by_protocol[row['protocol']].append(row)
    for protocol, out_path in (('last', a.out_last), ('best', a.out_best)):
        rows = sorted(by_protocol[protocol],
                      key=lambda r: (r['method'], int(r['seed']), r['run']))
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, 'w') as fh:
            for row in rows:
                fh.write(json.dumps(row) + '\n')
        print(f'{protocol}: {len(rows)} -> {out_path}')


if __name__ == '__main__':
    main()
