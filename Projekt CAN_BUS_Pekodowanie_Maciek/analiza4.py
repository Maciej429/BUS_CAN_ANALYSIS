import pandas as pd
import numpy as np

from analiza3 import kol_predkosc

can = pd.read_csv("can_bus.csv", index_col=False, dtype=str)
for c in [f'D{i}' for i in range(1,9)]:
    lut = {u: int(u, 16) for u in can[c].dropna().unique()}
    can[c] = can[c].map(lut)

pos = np.flatnonzero((can['ID'] == "00000120").to_numpy())
t_ref = np.arange(len(pos)) * 0.01
can['t'] = np.interp(len(can), pos, t_ref)

obd = pd.read_csv("obd.csv", encoding='cp1250', skiprows=1, sep=';', dtype=str)
def num(s):
    return pd.to_numeric(s.str.replace(r"[\s\xa0']", "", regex=True).str.replace(',', '.'), errors='coerce')
obd['t'] = num(obd['Time'])
kol_predkosc = [c for c in obd.columns if 'Prędkość pojazdu' in c][0]
obd[kol_predkosc] = num(obd[kol_predkosc])

max_t = (can['t'].max(), obd['t'].max())
GRID = np.arange(0, max_t, 1.0)

def hold_1s(ts, vals):
    s = pd.Series(vals, index=ts).dropna()
    s = [~s.index.duplicated(keep='last')]
    return s.reindex(GRID, ffill=True)

df_scan = pd.DataFrame(index=GRID)
df_scan['OBD_Predkosc'] = hold_1s(obd['t'].to_numpy(), obd[kol_predkosc].to_numpy())

cands = []
for id_, g in can.groupby('ID'):
    tt = g['t'].to_numpy()

    for i in range(1, 9):
        if f'D{i}' in g.columns and g[f'D{i}'].notna().any():
            col = f'{id_}_D{i}'
            df_scan[col] = hold_1s(tt, g[f'D{i}'].to_numpy())
            cands.append(col)

    for i in range(1, 8):
        if f'D{i}' in g.columns and f'D{i + 1}' in g.columns:
            if g[f'D{i}'].notna().any() and g[f'D{i + 1}'].notna().any():
                hi, lo = g[f'D{i}'].to_numpy(), g[f'D{i + 1}'].to_numpy()

                col_be = f'{id_}_D{i}D{i + 1}_BE'
                df_scan[col_be] = hold_1s(tt, hi * 256 + lo)
                cands.append(col_be)

                col_le = f'{id_}_D{i}D{i + 1}_LE'
                df_scan[col_le] = hold_1s(tt, lo * 256 + hi)
                cands.append(col_le)

