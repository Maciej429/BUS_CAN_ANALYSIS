import numpy as np
import pandas as pd

print("==================================================")
print("OSTATECZNE SZUKANIE OBROTÓW SILNIKA (OFFSET: 21s)")
print("==================================================")

# 1. ZEGAR CAN (100 Hz)
can = pd.read_csv('can_bus.csv', dtype=str, index_col=False)
for c in [f'D{i}' for i in range(1, 9)]:
    lut = {u: int(u, 16) for u in can[c].dropna().unique()}
    can[c] = can[c].map(lut)

pos = np.flatnonzero((can['ID'] == '00000120').to_numpy())
t_ref = np.arange(len(pos)) * 0.010
can['t'] = np.interp(np.arange(len(can)), pos, t_ref)

# 2. DANE OBD
obd = pd.read_csv('OBD_edited.csv', encoding='cp1250', sep=';', skiprows=[1], dtype=str)
def num(s):
    return pd.to_numeric(s.str.replace(r"[\s\xa0']", '', regex=True).str.replace(',', '.'), errors='coerce')
obd['t'] = num(obd['Time'])
kol_obroty = [c for c in obd.columns if 'Prędkość silnika' in c][0]
obd[kol_obroty] = num(obd[kol_obroty])

# 3. PRECYZYJNA SIATKA (100 ms)
max_t = max(can['t'].max(), obd['t'].max())
GRID = np.arange(0, max_t, 0.1)

def hold(ts, vals):
    s = pd.Series(vals, index=ts).dropna()
    s = s[~s.index.duplicated(keep='last')]
    return s.reindex(GRID, method='ffill')

print("Generowanie siatki sygnałów i par 16-bitowych...")
obd_obroty = hold(obd['t'].to_numpy(), obd[kol_obroty].to_numpy())

# Generujemy sygnały CAN do słownika (najszybsza i najbezpieczniejsza metoda dla pamięci RAM)
cands_dict = {}
for id_, g in can.groupby('ID'):
    tt = g['t'].to_numpy()
    for i in range(1, 9):
        if f'D{i}' in g.columns and g[f'D{i}'].notna().any():
            cands_dict[f'{id_}_D{i}'] = hold(tt, g[f'D{i}'].to_numpy())
    for i in range(1, 8):
        if f'D{i}' in g.columns and f'D{i+1}' in g.columns:
            if g[f'D{i}'].notna().any() and g[f'D{i+1}'].notna().any():
                hi, lo = g[f'D{i}'].to_numpy(), g[f'D{i+1}'].to_numpy()
                cands_dict[f'{id_}_D{i}D{i+1}_BE'] = hold(tt, hi * 256 + lo)
                cands_dict[f'{id_}_D{i}D{i+1}_LE'] = hold(tt, lo * 256 + hi)

df_can = pd.DataFrame(cands_dict)

print("==================================================")
print("SZUKANIE SERCA SILNIKA...")
print("==================================================")

# Aplikujemy udowodniony offset 21 sekund
# 21 sekund przy rozdzielczości 100ms (0.1s) to dokładnie 210 próbek przesunięcia
OFFSET_PROBEK = 210
df_can_shifted = df_can.shift(OFFSET_PROBEK)

# Ograniczamy analizę do "żywego" fragmentu OBD (żeby zignorować martwą końcówkę logu)
maska_aktywna = GRID <= 1929
obd_aktywne = obd_obroty[maska_aktywna]
can_aktywne = df_can_shifted[maska_aktywna]

# Liczymy korelacje dla wszystkich 500+ sygnałów błyskawicznie (wektoryzacja)
korelacje = can_aktywne.corrwith(obd_aktywne).dropna()
wyniki = pd.DataFrame({'Korelacja': korelacje})
wyniki['Abs_Kor'] = wyniki['Korelacja'].abs()
wyniki = wyniki.sort_values('Abs_Kor', ascending=False)

print("\n🏆 TOP 5 SYGNAŁÓW OBROTÓW SILNIKA W CAŁYM CAN:")
print(wyniki[['Korelacja']].head(5).to_string())

# Wizualizacja zwycięzcy
import matplotlib.pyplot as plt
from scipy.stats import zscore

najlepszy_sygnal = wyniki.index[0]
korelacja_zwyciezcy = wyniki['Korelacja'].iloc[0]

plt.figure(figsize=(14, 6))
# Standaryzacja do wyrysowania na jednej osi
plt.plot(GRID[maska_aktywna], zscore(obd_aktywne.values), label='Prawdziwe Obroty (OBD)', color='blue', alpha=0.8, linewidth=2)
plt.plot(GRID[maska_aktywna], zscore(can_aktywne[najlepszy_sygnal].values), label=f'Najlepszy CAN: {najlepszy_sygnal}', color='red', linestyle='--', alpha=0.9, linewidth=1.5)

plt.title(f'Detekcja RPM | Znaleziony sygnał: {najlepszy_sygnal} | Korelacja: {korelacja_zwyciezcy:.4f}')
plt.xlabel('Upływ czasu (sekundy)')
plt.ylabel('Kształt ustandaryzowany (Z-Score)')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.show()
from sklearn.linear_model import LinearRegression

print("\n==================================================")
print("WYCIĄGANIE OSTATECZNEGO WZORU NA RPM")
print("==================================================")

# Tworzymy tymczasową tabelę, żeby bezpiecznie usunąć puste wiersze (NaN) po przesunięciu czasu
df_math = pd.DataFrame({
    'CAN': can_aktywne[najlepszy_sygnal],
    'OBD': obd_aktywne
}).dropna()

surowy_can = df_math[['CAN']]
prawdziwe_obd = df_math['OBD']

# Regresja liniowa policzy dla nas dokładny mnożnik (skalę)
model_rpm = LinearRegression()
model_rpm.fit(surowy_can, prawdziwe_obd)

mnoznik = model_rpm.coef_[0]
offset_staly = model_rpm.intercept_

print(f"Znaleziony mnożnik: {mnoznik:.4f}")
print(f"Znaleziony offset stały: {offset_staly:.4f}")

# Przeliczenie mnożnika na klasyczny dzielnik (jeśli mnożnik to ok. 0.25, to dzielnik wynosi 4)
dzielnik = 1 / mnoznik if mnoznik != 0 else 1
print(f"\nGOTOWY WZÓR INŻYNIERSKI DO TWOJEGO PROJEKTU:")
print(f"RPM = ((Bajt_2 * 256) + Bajt_3) / {dzielnik:.2f}")

# Ostateczna wizualizacja na rzeczywistych wartościach
import matplotlib.pyplot as plt

plt.figure(figsize=(14, 6))
plt.plot(df_math.index, prawdziwe_obd.values, label='RPM z OBD (Prawda)', color='blue', alpha=0.6, linewidth=4)

# Aplikujemy wyliczony wzór
can_rpm_ostateczne = (surowy_can['CAN'] * mnoznik) + offset_staly
plt.plot(df_math.index, can_rpm_ostateczne.values, label=f'RPM odkodowane z CAN (Ramka 0110)', color='red', linestyle='--', linewidth=1.5)

plt.title('Ostateczny sukces: Surowy CAN przeliczony na rzeczywiste obroty silnika')
plt.xlabel('Czas logu (sekundy)')
plt.ylabel('Prędkość silnika (RPM)')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.show()