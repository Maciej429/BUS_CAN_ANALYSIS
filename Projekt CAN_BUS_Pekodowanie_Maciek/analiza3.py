import numpy as np
import pandas as pd

print("==================================================")
print("1. ŁADOWANIE I ZEGAR (100 Hz)")
print("==================================================")
can = pd.read_csv('can_bus.csv', dtype=str, index_col=False)
for c in [f'D{i}' for i in range(1, 9)]:
    lut = {u: int(u, 16) for u in can[c].dropna().unique()}
    can[c] = can[c].map(lut)

pos = np.flatnonzero((can['ID'] == '00000120').to_numpy())
t_ref = np.arange(len(pos)) * 0.010
can['t'] = np.interp(np.arange(len(can)), pos, t_ref)

obd = pd.read_csv('OBD_edited.csv', encoding='cp1250', sep=';', skiprows=[1], dtype=str)


def num(s):
    return pd.to_numeric(s.str.replace(r"[\s\xa0']", '', regex=True).str.replace(',', '.'), errors='coerce')


obd['t'] = num(obd['Time'])
kol_predkosc = [c for c in obd.columns if 'Prędkość pojazdu' in c][0]
obd[kol_predkosc] = num(obd[kol_predkosc])

print("==================================================")
print("2. BUDOWA KANDYDATÓW (SIATKA 1 SEKUNDA)")
print("==================================================")
# Siatka 1-sekundowa (znacznie przyspieszy szukanie)
max_t = max(can['t'].max(), obd['t'].max())
GRID = np.arange(0, max_t, 1.0)


def hold_1s(ts, vals):
    s = pd.Series(vals, index=ts).dropna()
    s = s[~s.index.duplicated(keep='last')]
    return s.reindex(GRID, method='ffill')


df_scan = pd.DataFrame(index=GRID)
df_scan['OBD_Predkosc'] = hold_1s(obd['t'].to_numpy(), obd[kol_predkosc].to_numpy())

cands = []
print("Generowanie pojedynczych bajtów i par 16-bitowych...")
for id_, g in can.groupby('ID'):
    tt = g['t'].to_numpy()

    # Pojedyncze bajty
    for i in range(1, 9):
        if f'D{i}' in g.columns and g[f'D{i}'].notna().any():
            col = f'{id_}_D{i}'
            df_scan[col] = hold_1s(tt, g[f'D{i}'].to_numpy())
            cands.append(col)

    # Pary 16-bitowe (Big Endian i Little Endian)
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

print(f"Wygenerowano {len(cands)} potencjalnych sygnałów CAN.")

print("==================================================")
print("3. MASOWY SKAN KORELACJI (OFFSET OD -1000s DO +1000s)")
print("==================================================")
# Wycinamy tylko "żywy" kawałek OBD (do 1929 sekundy), żeby płaska linia na końcu nie psuła wyników
obd_aktywne = df_scan['OBD_Predkosc'].loc[0:1929]
df_can = df_scan[cands]

best_corrs = pd.Series(0.0, index=cands)
best_lags = pd.Series(0, index=cands)

print("Rozpoczęto skanowanie (może potrwać kilkanaście sekund)...")

# Skanujemy wektoryzowanie (wszystkie sygnały naraz) w zakresie +/- 1000s
for lag in range(-1000, 1001):
    shifted_can = df_can.shift(lag).loc[0:1929]
    corrs = shifted_can.corrwith(obd_aktywne)

    mask = corrs.abs() > best_corrs.abs()
    best_corrs.loc[mask] = corrs.loc[mask]
    best_lags.loc[mask] = lag

wyniki = pd.DataFrame({'Korelacja': best_corrs, 'Lag_sekundy': best_lags})
wyniki['Abs_Kor'] = wyniki['Korelacja'].abs()
wyniki = wyniki.sort_values('Abs_Kor', ascending=False)

print("\n🏆 TOP 5 SYGNAŁÓW PRĘDKOŚCI W CAŁYM CAN:")
print(wyniki[['Korelacja', 'Lag_sekundy']].head(5).to_string())