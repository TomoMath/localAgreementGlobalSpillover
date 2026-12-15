"""Treaty membership from the DESTA dyadic list of treaties (Dur, Baccini and Elsig 2014; version 02.03).
Input : data/raw/desta_list_of_treaties_02_03_dyads.xlsx, data/inputs/economies80.csv, data/inputs/uk_withdrawals.csv
Output: data/derived/treaty_membership.csv (base_treaty, iso3, first_year_in_force, exit_year)
Dyads whose two parties are among the 80 economies; consolidated entries dropped. A country is a member of a base treaty from
the earliest entry-into-force year of any dyad, original or accession, that contains it. The United Kingdom leaves EU
agreements in 2020 (uk_withdrawals.csv). Appendix E: 2,465 memberships of 421 base treaties."""
import glob, sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *

f = sorted(glob.glob(str(RAW/'*desta*dyads*.xlsx')))
if not f: sys.exit('Place the DESTA dyadic file in data/raw/ (see README).')
d = pd.read_excel(f[0], sheet_name='data')
d = d[d.entry_type != 'consolidated'].copy()
e = pd.read_csv(INP/'economies80.csv'); inv = dict(zip(e.iso_numeric, e.iso3))
d['a'] = d.iso1.map(inv); d['b'] = d.iso2.map(inv)
d = d.dropna(subset=['a', 'b', 'entryforceyear']); d['t0'] = d.entryforceyear.astype(int)
long = pd.concat([d[['base_treaty', 'a', 't0']].rename(columns={'a': 'iso3'}),
                  d[['base_treaty', 'b', 't0']].rename(columns={'b': 'iso3'})])
m = long.groupby(['base_treaty', 'iso3']).t0.min().reset_index().rename(columns={'t0': 'first_year_in_force'})
w = pd.read_csv(INP/'uk_withdrawals.csv')
m = m.merge(w, on=['base_treaty', 'iso3'], how='left'); m['exit_year'] = m.exit_year.fillna(9999).astype(int)
m = m[['base_treaty', 'iso3', 'first_year_in_force', 'exit_year']].sort_values(['base_treaty', 'iso3'])
m.to_csv(DER/'treaty_membership.csv', index=False)
print(len(m), 'memberships of', m.base_treaty.nunique(), 'base treaties;', m.iso3.nunique(), 'economies')
