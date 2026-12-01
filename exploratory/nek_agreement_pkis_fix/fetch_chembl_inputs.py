"""Rebuild the ChEMBL input files used by the five ChEMBL-related exploratory scripts.

The original exports were saved in a cloud session (ChEMBL MCP tool pulls, plus one ChEMBL web-UI download) and
are not in the repo. This script re-pulls them with chembl_webresource_client and writes them to inputs/ (gitignored)
next to this file. It was written without access to the original pulls; see the caveats below.

What it writes (inputs/):
    NEK2_inhibition_chembl.json, NEK9_inhibition_chembl.json
        {"activities": [...], "count": n, "total": n}; used by binding_agreement/inhibition_chembl_match.py and
        nek9_inhibition_vs_pkis.py. Rows: standard_type "Inhibition" (the PKIS % inhibition assays at 0.1 and 1 uM).
    NEK2_Kd_chembl.json, NEK3_Kd_chembl.json, NEK5_Kd_chembl.json, NEK9_Kd_chembl.json
        same layout, standard_type "Kd"; used by inhibition_fix/binding_kd_check.py (reads standard_units,
        standard_relation, standard_value, canonical_smiles, assay_chembl_id).
    nek2_chembl_export.csv
        semicolon-separated, all NEK2 activities with the ChEMBL web-UI column names (Smiles, Standard Type,
        Standard Relation, Standard Value, Standard Units, Assay ChEMBL ID, Assay Description, Document ChEMBL ID,
        Document Year, ...); used by nek2_chembl_source_match.py and nek2_reconstruct_values.py.
    pull_log.json
        ChEMBL release, target IDs, filters and count/total for every pull.

Differences from the original pulls that can change downstream numbers:
    * The original JSON came from the ChEMBL MCP tool (ChEMBL 34, 1,000-row cap per call, so large pulls may have
      been truncated). This script pages through everything.
    * The web services serve the current ChEMBL release; the datasets were built from ChEMBL33. Check
      pull_log.json and expect small differences.
    * The exact standard_type filters of the original MCP calls were not recorded; "Inhibition" and "Kd" are the
      reconstruction. Use --inhibition-types to widen the inhibition pull (e.g. "Inhibition IC50 Ki").

Usage:
    pip install chembl_webresource_client pandas requests
    python fetch_chembl_inputs.py                      # all pulls
    python fetch_chembl_inputs.py --only kd            # only the four Kd files
    python fetch_chembl_inputs.py --target NEK2=CHEMBLxxxx   # override target resolution
"""
import argparse
import datetime
import json
from pathlib import Path

import pandas as pd
import requests
from chembl_webresource_client.new_client import new_client

HERE = Path(__file__).resolve().parent
OUT = HERE / 'inputs'
GENES = ['NEK2', 'NEK3', 'NEK5', 'NEK9']

# fields the scripts read; the others are kept for traceability
JSON_FIELDS = ['activity_id', 'molecule_chembl_id', 'canonical_smiles', 'assay_chembl_id', 'assay_description',
               'assay_type', 'standard_type', 'standard_relation', 'standard_value', 'standard_units',
               'target_chembl_id', 'document_chembl_id', 'document_year', 'pchembl_value']

# ChEMBL web-UI download column name <- API field
UI_COLUMNS = {
    'Molecule ChEMBL ID': 'molecule_chembl_id', 'Smiles': 'canonical_smiles',
    'Standard Type': 'standard_type', 'Standard Relation': 'standard_relation',
    'Standard Value': 'standard_value', 'Standard Units': 'standard_units',
    'pChEMBL Value': 'pchembl_value', 'Assay ChEMBL ID': 'assay_chembl_id',
    'Assay Description': 'assay_description', 'Assay Type': 'assay_type',
    'Target ChEMBL ID': 'target_chembl_id', 'Document ChEMBL ID': 'document_chembl_id',
    'Document Year': 'document_year',
}


def chembl_release():
    try:
        r = requests.get('https://www.ebi.ac.uk/chembl/api/data/status.json', timeout=30)
        return r.json().get('chembl_db_version')
    except Exception as exc:  # noqa: BLE001
        return f'unknown ({exc})'


def resolve_target(gene, overrides):
    """Human single-protein target whose gene symbol is exactly `gene`; refuses to guess."""
    if gene in overrides:
        return overrides[gene]
    hits = []
    for t in new_client.target.search(gene):
        if t.get('organism') != 'Homo sapiens' or t.get('target_type') != 'SINGLE PROTEIN':
            continue
        symbols = {s['component_synonym'].upper()
                   for c in t.get('target_components') or []
                   for s in c.get('target_component_synonyms') or []
                   if s.get('syn_type') == 'GENE_SYMBOL'}
        if gene in symbols:
            hits.append(t['target_chembl_id'])
    if len(hits) != 1:
        raise SystemExit(f'{gene}: expected exactly one human single-protein target, got {hits}; '
                         f'pass --target {gene}=CHEMBL...')
    return hits[0]


def pull(target_id, standard_types=None):
    """All activities for a target (optionally restricted to standard types) as a list of dicts."""
    qs = new_client.activity.filter(target_chembl_id=target_id)
    if standard_types:
        qs = qs.filter(standard_type__in=list(standard_types))
    total = len(qs)
    rows = [{k: a.get(k) for k in JSON_FIELDS} for a in qs]
    return rows, total


def write_json(path, rows, total):
    path.write_text(json.dumps({'activities': rows, 'count': len(rows), 'total': total}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', choices=['inhibition', 'kd', 'nek2_export'], action='append',
                    help='restrict to some pulls (repeatable); default all')
    ap.add_argument('--target', action='append', default=[], metavar='GENE=CHEMBLID')
    ap.add_argument('--inhibition-types', default='Inhibition',
                    help='space-separated standard_type values for the inhibition pulls')
    args = ap.parse_args()
    overrides = dict(t.split('=', 1) for t in args.target)
    todo = set(args.only or ['inhibition', 'kd', 'nek2_export'])

    OUT.mkdir(exist_ok=True)
    log = {'run_at': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
           'chembl_release': chembl_release(), 'pulls': []}
    print('ChEMBL release:', log['chembl_release'])

    targets = {g: resolve_target(g, overrides) for g in GENES}
    log['targets'] = targets
    print('targets:', targets)

    def record(name, gene, types, rows, total):
        entry = {'file': name, 'gene': gene, 'target': targets[gene], 'standard_types': types,
                 'count': len(rows), 'total': total}
        log['pulls'].append(entry)
        print(entry)

    if 'inhibition' in todo:
        types = args.inhibition_types.split()
        for gene in ('NEK2', 'NEK9'):
            rows, total = pull(targets[gene], types)
            name = f'{gene}_inhibition_chembl.json'
            write_json(OUT / name, rows, total)
            record(name, gene, types, rows, total)
    if 'kd' in todo:
        for gene in GENES:
            rows, total = pull(targets[gene], ['Kd'])
            name = f'{gene}_Kd_chembl.json'
            write_json(OUT / name, rows, total)
            record(name, gene, ['Kd'], rows, total)
    if 'nek2_export' in todo:
        rows, total = pull(targets['NEK2'])
        df = pd.DataFrame(rows).rename(columns={v: k for k, v in UI_COLUMNS.items()})
        df = df[[c for c in UI_COLUMNS if c in df.columns]]
        df.to_csv(OUT / 'nek2_chembl_export.csv', sep=';', index=False)
        record('nek2_chembl_export.csv', 'NEK2', None, rows, total)

    (OUT / 'pull_log.json').write_text(json.dumps(log, indent=2))


if __name__ == '__main__':
    main()
