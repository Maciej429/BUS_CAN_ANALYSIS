"""
Porównanie dwóch wariantów odtwarzania sygnałów OBD z ramek CAN (Saab 9-3 1.9 TiD).

WARIANT A: znamy typowe złożenia bajtów (u8, u16 big-endian, u16 little-endian)
WARIANT B: nie znamy złożeń - tylko surowe bajty D1..D8
   B_topK: ranking korelacji -> TOPK bajtów -> modele (tak samo jak w A)
   B_full: wszystkie bajty -> modele (modele same muszą odkryć złożenia)

Jedyne założenie a priori: ramka nadawana ~100 Hz jest cykliczna (stały okres).
Wszystko inne (zegar, offset, bajty, skale) wyznaczamy z danych.
"""
import os
import re
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ============================ USTAWIENIA ============================
PLIK_CAN = 'can_bus.csv'
PLIK_OBD = 'OBD_edited.csv'
WYNIKI = 'wyniki'

DT = 0.1                 # krok siatki czasu [s]
OKRES_ZEGARA = 0.010     # okres ramki cyklicznej (100 Hz)
ID_ZEGARA = None         # None = wybór automatyczny, można wymusić np. '00000120'
TOPK = 10                # ile najlepszych kandydatów bierzemy do modeli
UDZIAL_TRENINGU = 0.7
PRZERWA = int(30 / DT)   # przerwa między treningiem a testem (30 s)

# 10 sygnałów OBD (nazwy jak w pliku). Grupa to tylko nasza HIPOTEZA.
SYGNALY = {
    'Prędkość silnika': 'wielobajtowy',
    'Prędkość pojazdu': 'wielobajtowy',
    'Common Rail ciśnienie paliwa': 'wielobajtowy',
    'Ciśniemnie ładowania': 'wielobajtowy',
    'Temperatura cieczy chłodzącej': 'offset',
    'Temperatura powietrza zasilanego': 'offset',
    'Temperatura paliwa': 'offset',
    'Napięcie akumulatora': 'inny',
    'Wartosc kalkulowana pozycji pedalu gazu': 'inny',
    'Obliczany przepływ powietrza': 'inny',
}
SYGNAL_DO_OFFSETU = 'Prędkość pojazdu'
# ===================================================================

os.makedirs(WYNIKI, exist_ok=True)
np.random.seed(42)
pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_colwidth', 70)
miesiace = {'sty': '1', 'lut': '2', 'mar': '3', 'kwi': '4', 'maj': '5', 'cze': '6',
            'lip': '7', 'sie': '8', 'wrz': '9', 'paź': '10', 'lis': '11', 'gru': '12'}


# ---------------------------- funkcje pomocnicze ----------------------------
def hex_na_liczbe(x):
    try:
        return float(int(str(x).strip(), 16))
    except ValueError:
        return np.nan


def tekst_na_liczby(serie):
    """Czyści tekst z OBD (spacje, apostrofy, 'daty' z Excela, przecinki) i zamienia na liczby."""
    t = serie.astype(str).str.replace(r"[\s\xa0']", '', regex=True)
    for skrot, cyfra in miesiace.items():
        t = t.str.replace(f'.{skrot}', f'.{cyfra}', regex=False).str.replace(f'{skrot}.', f'{cyfra}.', regex=False)
    return pd.to_numeric(t.str.replace(',', '.', regex=False), errors='coerce')


def na_siatke(czas, wartosci, n):
    """Zero-order hold: na siatce 100 ms trzymamy ostatnią znaną wartość."""
    s = pd.Series(np.asarray(wartosci, dtype=float), index=np.round(np.asarray(czas) / DT).astype(int)).dropna()
    s = s[~s.index.duplicated(keep='last')].sort_index()
    return s.reindex(range(n), method='ffill').bfill()


def znajdz_kolumne(nazwy, nazwa):
    """Szuka kolumny OBD ignorując podwójne spacje (np. 'Common Rail  ciśnienie')."""
    czysta = lambda s: re.sub(r'\s+', ' ', str(s)).strip()
    for c in nazwy:
        if czysta(c) == czysta(nazwa):
            return c
    return None


def podziel(dane):
    """Podział czasowy (nie losowy): pierwsze 70% trening, przerwa, reszta test."""
    n_tr = int(len(dane) * UDZIAL_TRENINGU)
    return dane.iloc[:n_tr], dane.iloc[n_tr + PRZERWA:]


def r2_lin(train, test, kolumny):
    reg = LinearRegression().fit(train[kolumny], train['y'])
    return r2_score(test['y'], reg.predict(test[kolumny])), reg


# ------------------------------------------------------------------
# 1. CAN: wczytanie i odtworzenie czasu
# ------------------------------------------------------------------
print('1. Wczytywanie CAN i odtwarzanie czasu...')
can = pd.read_csv(PLIK_CAN, dtype=str, index_col=False)
for kol in [f'D{i}' for i in range(1, 9)]:
    can[kol] = can[kol].map({u: hex_na_liczbe(u) for u in can[kol].dropna().unique()})

# Zegar: ramka o największej liczbie wystąpień może mieć dodatkowe ramki zdarzeniowe, więc bierzemy ID
# z klasy ~100 Hz, którego liczba wystąpień leży najbliżej mediany tej klasy.
zliczenia = can['ID'].value_counts()
klasa_100hz = zliczenia[zliczenia >= 0.99 * zliczenia.iloc[0]]
id_zegara = ID_ZEGARA or (klasa_100hz - klasa_100hz.median()).abs().idxmin()
pozycje = np.flatnonzero((can['ID'] == id_zegara).to_numpy())
can['t'] = np.interp(np.arange(len(can)), pozycje, np.arange(len(pozycje)) * OKRES_ZEGARA)
print(f"   ID zegara: {id_zegara}, czas CAN: {can['t'].iloc[-1]:.1f} s")
print('   czas trwania z 6 najczęstszych ID [s]:', (zliczenia.head(6) * OKRES_ZEGARA).round(1).to_dict())
print(can.groupby('ID')['t'].agg(['min', 'max', 'count']).sort_values('count', ascending=False).round(1).to_string())

# ------------------------------------------------------------------
# 2. OBD: wczytanie, wszystkie parametry na siatkę czasu
# ------------------------------------------------------------------
print('2. Wczytywanie OBD...')
obd = pd.read_csv(PLIK_OBD, encoding='cp1250', sep=';', skiprows=[1], dtype=str)
obd['t'] = tekst_na_liczby(obd['Time'])
obd = obd.dropna(subset=['t']).reset_index(drop=True)
print(f"   wpisów: {len(obd)}, czas: {obd['t'].iloc[0]:.1f} .. {obd['t'].iloc[-1]:.1f} s")

n_obd = int(obd['t'].max() / DT) + 1
n_can = int(can['t'].max() / DT) + 2

wszystkie = {}      # wszystkie użyteczne parametry OBD (do pełnego skanu w etapie 11)
for kol in obd.columns:
    if kol in ('Time', 't') or kol.startswith('Unnamed'):
        continue
    w = tekst_na_liczby(obd[kol])
    if w.notna().mean() < 0.5:         # kolumna tekstowa (np. 'Włączony'/'Wyłączony') -> kategorie 0/1/2
        tekst = obd[kol].astype(str).str.strip()
        if obd[kol].notna().mean() < 0.5 or not 2 <= tekst.nunique() <= 3:
            continue
        w = pd.Series(pd.factorize(tekst, sort=True)[0], index=obd.index, dtype=float)
    if w.nunique() >= 2:
        wszystkie[kol] = na_siatke(obd['t'], w, n_obd)

cele = {}           # 10 sygnałów do głównego porównania
for nazwa in SYGNALY:
    kol = znajdz_kolumne(wszystkie, nazwa)
    if kol is None or wszystkie[kol].nunique() < 3:
        print(f'   pomijam (brak, zepsuty lub stały): {nazwa}')
        continue
    cele[nazwa] = wszystkie[kol]
print(f'   parametrów OBD: {len(wszystkie)}, celów do porównania: {len(cele)}')

# ------------------------------------------------------------------
# 3. Kandydaci z CAN: A = bajty + złożenia 16-bit, B = same bajty
# ------------------------------------------------------------------
print('3. Budowa kandydatów CAN...')
kandydaci_A, kandydaci_B = {}, {}
for id_ramki, g in can.groupby('ID'):
    t = g['t'].to_numpy()
    for i in range(1, 9):
        bajt = g[f'D{i}'].to_numpy()
        if not np.isnan(bajt).all():
            kandydaci_A[f'{id_ramki}_D{i}'] = kandydaci_B[f'{id_ramki}_D{i}'] = na_siatke(t, bajt, n_can)
    for i in range(1, 8):
        hi, lo = g[f'D{i}'].to_numpy(), g[f'D{i + 1}'].to_numpy()
        if not (np.isnan(hi).all() or np.isnan(lo).all()):
            kandydaci_A[f'{id_ramki}_D{i}D{i + 1}_BE'] = na_siatke(t, hi * 256 + lo, n_can)
            kandydaci_A[f'{id_ramki}_D{i}D{i + 1}_LE'] = na_siatke(t, lo * 256 + hi, n_can)

X_A, X_B = pd.DataFrame(kandydaci_A), pd.DataFrame(kandydaci_B)
X_A, X_B = X_A.loc[:, X_A.std() > 0], X_B.loc[:, X_B.std() > 0]      # wyrzucamy stałe
print(f'   wariant A: {X_A.shape[1]} kandydatów, wariant B: {X_B.shape[1]} kandydatów')


# ------------------------------------------------------------------
# 4. Globalny offset czasowy (jeden dla całego logu)
# ------------------------------------------------------------------
def znajdz_offset(X, nazwa_wariantu):
    """Skan korelacji z prędkością OBD (siatka 1 s). Zwraca offset w próbkach siatki 0.1 s."""
    krok = int(1 / DT)
    X1 = X.iloc[::krok].reset_index(drop=True)
    y1 = cele[SYGNAL_DO_OFFSETU].iloc[::krok].reset_index(drop=True)

    # zakres lagów: OBD musi nakładać się na CAN w co najmniej połowie (CAN jest dłuższy)
    lagi = range(-(len(X1) - len(y1) // 2), len(y1) // 2 + 1)
    profil = pd.DataFrame({lag: X1.shift(lag).corrwith(y1) for lag in lagi}).T
    profil = profil.dropna(axis=1, how='all').fillna(0).abs()     # stałe kandydaty dają same NaN
    szczyt, lag_szczytu = profil.max(), profil.idxmax()
    top = szczyt.sort_values(ascending=False).head(15).index

    # głosowanie: ile RÓŻNYCH ID wskazuje ten sam lag (+/- 2 s)?
    najlepszy = None
    for kol in top:
        zgodne = [k for k in top if abs(lag_szczytu[k] - lag_szczytu[kol]) <= 2]
        liczba_id = len({k.split('_')[0] for k in zgodne})
        if najlepszy is None or liczba_id > najlepszy[0]:
            najlepszy = (liczba_id, kol, zgodne)
    liczba_id, kol, zgodne = najlepszy
    lag = int(np.median([lag_szczytu[k] for k in zgodne]))

    # ostrość piku liczona na RÓŻNICACH sygnałów (na poziomach każdy gładki sygnał daje ~1.0): szczyt kontra
    # najwyższa korelacja daleko od szczytu; potem zgodność połówek logu
    dx, dy = X1[kol].diff(), y1.diff()
    prof = pd.Series({l: abs(dx.shift(l).corr(dy)) for l in profil.index}).fillna(0)
    ostrosc = prof.max() / max(prof[abs(prof.index - prof.idxmax()) > 5].max(), 1e-9)
    zgodny_lag = abs(prof.idxmax() - lag) <= 2          # pik na różnicach musi wskazywać ten sam offset
    x_s, y_s = X1[kol].shift(lag).iloc[max(0, lag):], y1.iloc[max(0, lag):]
    polowa = len(y_s) // 2
    k1, k2 = x_s.iloc[:polowa].corr(y_s.iloc[:polowa]), x_s.iloc[polowa:].corr(y_s.iloc[polowa:])

    # doprecyzowanie na siatce 100 ms w oknie +/- 3 s
    y_f, x_f = cele[SYGNAL_DO_OFFSETU], X[kol].reindex(range(n_obd))
    kory = {l: abs(x_f.shift(l).corr(y_f)) for l in range(lag * krok - 30, lag * krok + 31)}
    najl = max(kory, key=lambda l: 0 if np.isnan(kory[l]) else kory[l])

    wiarygodny = liczba_id >= 2 and szczyt[kol] >= 0.7 and ostrosc >= 1.25 and zgodny_lag and min(abs(k1), abs(k2)) >= 0.5
    print(f'   [{nazwa_wariantu}] offset = {najl * DT:+.1f} s | {"OK" if wiarygodny else "NIEWIARYGODNY"} | kandydat {kol} | '
          f'r={szczyt[kol]:.2f}, ostrość(różnice)={ostrosc:.2f}, zgodne ID={liczba_id}, połowy={k1:.2f}/{k2:.2f}')
    return dict(wariant=nazwa_wariantu, lag_ticks=najl, offset_s=najl * DT, wiarygodny=wiarygodny, kandydat=kol,
                korelacja=szczyt[kol], ostrosc=ostrosc, zgodne_id=liczba_id, polowa1=k1, polowa2=k2), profil[kol]


def kontrole_offsetu(X, lag, kol, nazwa_wariantu):
    """Niezależne kontrole offsetu: (a) znacznik sesji, (b) ostatnie 30% logu, (c) dryf zegara."""
    y, x = cele[SYGNAL_DO_OFFSETU], X[kol]
    # (a) rozmowa testera (0x7E0) powinna kończyć się razem z zapisem OBD
    if '000007E0' in can['ID'].values:
        t7 = can.loc[can['ID'] == '000007E0', 't']
        print(f'   [{nazwa_wariantu}] (a) 0x7E0 w czasie OBD: {t7.min() + lag * DT:.1f} .. {t7.max() + lag * DT:.1f} s, '
              f'zapis OBD: {obd["t"].min():.1f} .. {obd["t"].max():.1f} s')
    # (b) korelacja przy offsecie w pierwszych 70% i ostatnich 30% OBD
    xp, n = x.shift(lag).reindex(range(n_obd)), n_obd
    print(f'   [{nazwa_wariantu}] (b) korelacja: pierwsze 70% = {xp.iloc[:int(.7 * n)].corr(y.iloc[:int(.7 * n)]):.3f}, '
          f'ostatnie 30% = {xp.iloc[int(.7 * n):].corr(y.iloc[int(.7 * n):]):.3f}')
    # (c) offset osobno w 1. i 2. połowie OBD; różnica = błąd skali zegara CAN
    lagi_polowek = []
    for fragment in (slice(0, n // 2), slice(n // 2, n)):
        kory = {l: abs(x.shift(l).reindex(range(n)).iloc[fragment].corr(y.iloc[fragment])) for l in range(lag - 100, lag + 101)}
        lagi_polowek.append(max(kory, key=lambda l: 0 if np.isnan(kory[l]) else kory[l]))
    roznica = (lagi_polowek[1] - lagi_polowek[0]) * DT
    print(f'   [{nazwa_wariantu}] (c) offset 1. połowy {lagi_polowek[0] * DT:+.1f} s, 2. połowy {lagi_polowek[1] * DT:+.1f} s '
          f'-> dryf {roznica:+.1f} s ({roznica / (n * DT / 2) * 100:+.2f}% błędu skali)')


print('4. Globalny offset czasowy...')
off_A, profil_A = znajdz_offset(X_A, 'A')
off_B, profil_B = znajdz_offset(X_B, 'B')
if not off_B['wiarygodny'] and off_A['wiarygodny']:
    print('   B nie znalazł wiarygodnego offsetu -> używam offsetu z A (zaznaczone w raporcie)')
    off_B['lag_ticks'], off_B['wiarygodny'] = off_A['lag_ticks'], 'zastąpiony offsetem A'
if not off_A['wiarygodny']:
    print('   UWAGA: offset A niewiarygodny -> sprawdź kontrole poniżej (znacznik 0x7E0, dryf), zanim zaufasz wynikom')
pd.DataFrame([off_A, off_B]).to_csv(f'{WYNIKI}/offsety.csv', index=False)

print('   Kontrole offsetu:')
kontrole_offsetu(X_A, off_A['lag_ticks'], off_A['kandydat'], 'A')
kontrole_offsetu(X_B, off_B['lag_ticks'], off_B['kandydat'], 'B')

# przesuwamy kandydatów o znaleziony offset i przycinamy do długości OBD
X_A = X_A.shift(off_A['lag_ticks']).reindex(range(n_obd))
X_B = X_B.shift(off_B['lag_ticks']).reindex(range(n_obd))


# ------------------------------------------------------------------
# 5. Korelacje i modele
# ------------------------------------------------------------------
def ranking_korelacji(X_tr, y_tr):
    """Pearson, Spearman i Pearson bez trendu -> uśredniona ranga (im mniej, tym lepiej)."""
    wynik = pd.DataFrame(index=X_tr.columns)
    wynik['pearson'] = X_tr.corrwith(y_tr).abs()
    wynik['spearman'] = X_tr.rank().corrwith(y_tr.rank()).abs()
    okno = int(60 / DT)    # trend = średnia krocząca 60 s
    wynik['pearson_bez_trendu'] = (X_tr - X_tr.rolling(okno, center=True, min_periods=1).mean()).corrwith(
        y_tr - y_tr.rolling(okno, center=True, min_periods=1).mean()).abs()
    wynik['ranga'] = wynik.rank(ascending=False).mean(axis=1)
    # próg istotności: największa korelacja po losowych przesunięciach celu
    maks = [X_tr.corrwith(pd.Series(np.roll(y_tr.to_numpy(), np.random.randint(len(y_tr) // 10, len(y_tr) * 9 // 10)),
                                    index=y_tr.index)).abs().max() for _ in range(30)]
    wynik['prog_istotnosci'] = np.quantile(maks, 0.99)
    return wynik.sort_values('ranga')


def wybierz_topk(ranking, X_tr, k):
    """Bierze k najlepszych, pomijając niemal identyczne kopie już wybranych."""
    wybrane = []
    for kol in ranking.index:
        if all(abs(X_tr[kol].corr(X_tr[w])) < 0.995 for w in wybrane):
            wybrane.append(kol)
        if len(wybrane) == k:
            break
    return wybrane


def nowe_modele():
    return {
        'Linear': LinearRegression(),
        'Tree': DecisionTreeRegressor(max_depth=6, random_state=42),
        'RandomForest': RandomForestRegressor(n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=42),
        'ExtraTrees': ExtraTreesRegressor(n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=42),
        'HistGB': HistGradientBoostingRegressor(random_state=42),
        'MLP': make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True,
                                                            max_iter=300, random_state=42)),
    }


def analizuj(nazwa_wariantu, X, tryb):
    """tryb='topk' -> ranking korelacji i TOPK cech; tryb='all' -> wszystkie cechy."""
    wiersze, korelacje, predykcje, cechy = [], [], {}, {}
    for cel_nazwa, y in cele.items():
        dane = pd.concat([X, y.rename('y')], axis=1).dropna()
        train, test = podziel(dane)
        kolumny = [c for c in X.columns if train[c].std() > 0]

        t0 = time.time()
        if tryb == 'topk':
            ranking = ranking_korelacji(train[kolumny], train['y'])
            wybrane = wybierz_topk(ranking, train[kolumny], TOPK)
            korelacje.append(ranking.loc[wybrane].reset_index(names='kandydat').assign(cel=cel_nazwa, wariant=nazwa_wariantu))
        else:
            wybrane = kolumny
        czas_selekcji = time.time() - t0
        cechy[cel_nazwa] = wybrane

        zakres = np.percentile(train['y'], 99) - np.percentile(train['y'], 1)
        # jaka część testu leży POZA zakresem wartości z treningu (drzewa i MLP nie ekstrapolują)
        poza = float(np.mean((test['y'] < train['y'].min()) | (test['y'] > train['y'].max())))
        for nazwa_modelu, model in nowe_modele().items():
            t1 = time.time()
            model.fit(train[wybrane], train['y'])
            czas_fit = time.time() - t1
            p = model.predict(test[wybrane])
            wiersze.append(dict(wariant=nazwa_wariantu, cel=cel_nazwa, grupa=SYGNALY[cel_nazwa], model=nazwa_modelu,
                                R2=r2_score(test['y'], p), MAE=mean_absolute_error(test['y'], p),
                                MAE_do_zakresu=mean_absolute_error(test['y'], p) / max(zakres, 1e-9),
                                czas_fit_s=czas_fit, czas_selekcji_s=czas_selekcji, n_cech=len(wybrane), test_poza_zakresem=poza))
            predykcje[(nazwa_wariantu, cel_nazwa, nazwa_modelu)] = pd.Series(p, index=test.index)
            if nazwa_modelu == 'Linear' and tryb == 'topk':
                # wzór y = a*x + b dla najlepszego pojedynczego kandydata
                r2_top1, reg = r2_lin(train, test, [wybrane[0]])
                wiersze[-1]['R2_top1'] = r2_top1
                wiersze[-1]['wzor_top1'] = f'y = {reg.coef_[0]:.6g}*{wybrane[0]} + {reg.intercept_:.4g}'
        # baseline: średnia z treningu
        sr = np.full(len(test), train['y'].mean())
        wiersze.append(dict(wariant=nazwa_wariantu, cel=cel_nazwa, grupa=SYGNALY[cel_nazwa], model='baseline',
                            R2=r2_score(test['y'], sr), MAE=mean_absolute_error(test['y'], sr), test_poza_zakresem=poza))
        najlepszy = max((w for w in wiersze if w['cel'] == cel_nazwa and w['model'] != 'baseline'), key=lambda w: w['R2'])
        print(f"   [{nazwa_wariantu}] {cel_nazwa:<42} najlepszy: {najlepszy['model']:<12} R2={najlepszy['R2']:.3f}")
    return wiersze, korelacje, predykcje, cechy


print('5. Modele - wariant A...')
w_A, k_A, p_A, c_A = analizuj('A', X_A, 'topk')
print('   Modele - wariant B_topK...')
w_B, k_B, p_B, c_B = analizuj('B_topK', X_B, 'topk')
print('   Modele - wariant B_full...')
w_F, _, p_F, c_F = analizuj('B_full', X_B, 'all')

wyniki = pd.DataFrame(w_A + w_B + w_F)
wyniki.to_csv(f'{WYNIKI}/wyniki_modeli.csv', index=False)
pd.concat(k_A + k_B).to_csv(f'{WYNIKI}/korelacje_top.csv', index=False)

# ------------------------------------------------------------------
# 6. Porównanie wariantów
# ------------------------------------------------------------------
print('6. Porównanie wariantów...')
bez_bazy = wyniki[wyniki['model'] != 'baseline']
najlepsze = bez_bazy.loc[bez_bazy.groupby(['wariant', 'cel'])['R2'].idxmax()]
tabela = najlepsze.pivot(index='cel', columns='wariant', values='R2')
tabela = tabela.join(najlepsze.pivot(index='cel', columns='wariant', values='model').add_suffix('_model'))
tabela = tabela.join(najlepsze.pivot(index='cel', columns='wariant', values='MAE_do_zakresu').add_prefix('nMAE_'))
base_A = wyniki[(wyniki['model'] == 'baseline') & (wyniki['wariant'] == 'A')].set_index('cel')
tabela = tabela.join(base_A['R2'].rename('baseline_R2')).join(base_A['test_poza_zakresem'])
lin = wyniki[(wyniki['model'] == 'Linear') & wyniki['wariant'].isin(['A', 'B_topK'])]
tabela = tabela.join(lin.pivot(index='cel', columns='wariant', values='R2_top1').add_prefix('R2_top1_'))
tabela['grupa'] = [SYGNALY[c] for c in tabela.index]

# spójność A i B: czy wskazały to samo ID ramki i czy ich predykcje się zgadzają?
for cel_nazwa in tabela.index:
    a1, b1 = c_A[cel_nazwa][0], c_B[cel_nazwa][0]
    tabela.loc[cel_nazwa, 'A_top1'], tabela.loc[cel_nazwa, 'B_top1'] = a1, b1
    tabela.loc[cel_nazwa, 'to_samo_ID'] = a1.split('_')[0] == b1.split('_')[0]
    pa = p_A[('A', cel_nazwa, tabela.loc[cel_nazwa, 'A_model'])]
    pb = p_B[('B_topK', cel_nazwa, tabela.loc[cel_nazwa, 'B_topK_model'])]
    tabela.loc[cel_nazwa, 'korelacja_predykcji_A_B'] = pa.corr(pb)
tabela.to_csv(f'{WYNIKI}/podsumowanie.csv')

print(tabela.round(3).to_string())
print('\nŚredni czas dopasowania modeli [s]:')
print(bez_bazy.groupby(['model', 'wariant'])['czas_fit_s'].mean().unstack().round(2))
print('\nNajlepszy pojedynczy kandydat + regresja liniowa y = a*x + b (odkodowany wzór, jeśli R2_top1 bliskie 1):')
print(lin[['wariant', 'cel', 'R2_top1', 'wzor_top1']].round(4).to_string(index=False))

# ==================================================================
# ETAPY DODATKOWE: próby wszystkiego, co może wskazać trop
# ==================================================================
# ------------------------------------------------------------------
# 7. Weryfikacja złożeń 16-bit: dwa surowe bajty w jednej regresji
# ------------------------------------------------------------------
print('\n7. Złożenia 16-bit: starszy bajt ma mieć współczynnik ~256 razy większy od młodszego')
wiersze = []
for cel_nazwa in tabela.index:
    m = re.match(r'(\w{8})_D(\d)D(\d)_(BE|LE)$', str(tabela.loc[cel_nazwa, 'A_top1']))
    if not m:
        continue
    k1, k2 = f'{m.group(1)}_D{m.group(2)}', f'{m.group(1)}_D{m.group(3)}'
    if k1 not in X_B.columns or k2 not in X_B.columns:      # jeden z bajtów jest stały
        continue
    dane = pd.concat([X_B[[k1, k2]], cele[cel_nazwa].rename('y')], axis=1).dropna()
    train, test = podziel(dane)
    r2_oba, reg = r2_lin(train, test, [k1, k2])
    r2_1, r2_2 = r2_lin(train, test, [k1])[0], r2_lin(train, test, [k2])[0]
    wsp = dict(zip([k1, k2], reg.coef_))
    starszy, mlodszy = (k1, k2) if m.group(4) == 'BE' else (k2, k1)
    stosunek = abs(wsp[starszy] / wsp[mlodszy]) if abs(wsp[mlodszy]) > 1e-12 else np.inf
    # młodszy bajt wnosi z natury tylko ~1/256 zakresu, więc dowodem jest stosunek, a nie zysk R2
    if 230 <= stosunek <= 282:
        wniosek = 'POTWIERDZONE 16-bit (stosunek ~256)'
    elif r2_oba - max(r2_1, r2_2) < 0.002:
        wniosek = 'jeden bajt wystarcza'
    else:
        wniosek = 'oba bajty wnoszą, ale stosunek != 256'
    wiersze.append(dict(cel=cel_nazwa, kandydat_A=tabela.loc[cel_nazwa, 'A_top1'], R2_dwa_bajty=r2_oba,
                        R2_pierwszy=r2_1, R2_drugi=r2_2, stosunek=stosunek, wniosek=wniosek))
t7 = pd.DataFrame(wiersze)
print(t7.round(4).to_string(index=False) if len(t7) else '   (brak kandydatów 16-bit w top-1)')
t7.to_csv(f'{WYNIKI}/zlozenia_16bit.csv', index=False)

# ------------------------------------------------------------------
# 8. Test warunkowy: czy sygnał ma WŁASNY bajt, czy tylko śledzi obroty i pedał?
# ------------------------------------------------------------------
print('\n8. Test warunkowy: korelacja cząstkowa po usunięciu wpływu obrotów i pedału gazu (z OBD)')
kontrole = [k for k in ['Prędkość silnika', 'Wartosc kalkulowana pozycji pedalu gazu'] if k in cele]
wiersze = []
for cel_nazwa in cele:
    if cel_nazwa in kontrole:
        continue
    dane = pd.concat([X_A, cele[cel_nazwa].rename('y')] + [cele[k].rename(f'K_{k}') for k in kontrole], axis=1).dropna()
    train, test = podziel(dane)
    kol_k, kol_x = [f'K_{k}' for k in kontrole], [c for c in X_A.columns if train[c].std() > 0]
    y_res = train['y'] - LinearRegression().fit(train[kol_k], train['y']).predict(train[kol_k])
    X_res = train[kol_x] - LinearRegression().fit(train[kol_k], train[kol_x]).predict(train[kol_k])
    r_cz = X_res.corrwith(y_res).abs().dropna().sort_values(ascending=False)
    maks = [X_res.corrwith(pd.Series(np.roll(y_res.to_numpy(), np.random.randint(len(y_res) // 10, len(y_res) * 9 // 10)),
                                     index=y_res.index)).abs().max() for _ in range(20)]
    prog, najl = float(np.quantile(maks, 0.99)), r_cz.index[0]
    # ile poprawia model, gdy do obrotów i pedału dodamy najlepszego kandydata?
    r2_0, r2_1 = r2_lin(train, test, kol_k)[0], r2_lin(train, test, kol_k + [najl])[0]    # liniowo: ekstrapoluje trend
    if r2_0 >= 0.97:
        wniosek = 'NIEROZSTRZYGAJĄCE (obroty i pedał już wyjaśniają >97%)'
    elif r_cz.iloc[0] > prog and r2_1 - r2_0 > 0.02 and r2_1 >= 0.5:      # musi też DZIAŁAĆ na teście
        wniosek = 'MA WŁASNY SYGNAŁ'
    else:
        wniosek = 'tylko śledzi obroty/pedał (lub brak sygnału)'
    wiersze.append(dict(cel=cel_nazwa, kandydat=najl, kor_czastkowa=r_cz.iloc[0], prog_99=prog,
                        R2_kontrole=r2_0, R2_kontrole_plus_kandydat=r2_1, wniosek=wniosek))
t8 = pd.DataFrame(wiersze)
print(t8.round(3).to_string(index=False) if len(t8) else '   (brak sygnałów kontrolnych)')
t8.to_csv(f'{WYNIKI}/test_warunkowy.csv', index=False)

# ------------------------------------------------------------------
# 9. Lasso na surowych bajtach: czy samo znajdzie złożenia?
# ------------------------------------------------------------------
print('\n9. Lasso na wszystkich surowych bajtach (złożenie 16-bit = współczynniki ~256:1)')
wiersze = []
warnings.filterwarnings('ignore')
for cel_nazwa in cele:
    dane = pd.concat([X_B, cele[cel_nazwa].rename('y')], axis=1).dropna()
    train, test = podziel(dane)
    sub = train.iloc[::5]                      # sąsiednie próbki są niemal identyczne - nie potrzeba wszystkich
    kol = [c for c in X_B.columns if sub[c].std() > 0]
    sc = StandardScaler().fit(sub[kol])
    y_sr, y_sd = sub['y'].mean(), max(sub['y'].std(), 1e-12)      # cel też standaryzujemy
    las = LassoCV(cv=TimeSeriesSplit(5), alphas=np.logspace(-4, 0, 30), max_iter=5000)
    las.fit(sc.transform(sub[kol]), (sub['y'] - y_sr) / y_sd)
    r2 = r2_score(test['y'], las.predict(sc.transform(test[kol])) * y_sd + y_sr)
    wsp_std = pd.Series(las.coef_, index=kol)
    wsp_std = wsp_std[wsp_std != 0]
    wsp_raw = wsp_std / pd.Series(sc.scale_, index=kol)[wsp_std.index]
    zlozenia = []
    for a in wsp_raw.index:
        for b in wsp_raw.index:
            ma, mb = re.match(r'(\w{8})_D(\d)$', a), re.match(r'(\w{8})_D(\d)$', b)
            if ma and mb and ma.group(1) == mb.group(1) and int(ma.group(2)) + 1 == int(mb.group(2)):
                r = abs(wsp_raw[a] / wsp_raw[b])
                if 230 <= r <= 282:
                    zlozenia.append(f'{a}+D{mb.group(2)} BE')
                elif 1 / 282 <= r <= 1 / 230:
                    zlozenia.append(f'{a}+D{mb.group(2)} LE')
    wiersze.append(dict(cel=cel_nazwa, R2_test=r2, niezerowych_bajtow=len(wsp_std),
                        najwazniejsze=', '.join(wsp_std.abs().sort_values(ascending=False).head(4).index),
                        odzyskane_zlozenia='; '.join(zlozenia)))
t9 = pd.DataFrame(wiersze)
print(t9.round(3).to_string(index=False))
t9.to_csv(f'{WYNIKI}/lasso_bajty.csv', index=False)

# ------------------------------------------------------------------
# 10. Rozszerzone kodowania: bity, półbajty, pola 12-bit, int16
# ------------------------------------------------------------------
print('\n10. Rozszerzona przestrzeń kandydatów (bity, półbajty, pola 12-bitowe, int16)...')
dodatkowe = {}
for kol in X_A.columns:
    v = X_A[kol]
    if kol.endswith('_BE') or kol.endswith('_LE'):
        dodatkowe[kol + '_s16'] = np.where(v >= 32768, v - 65536, v)
        if kol.endswith('_BE'):
            dodatkowe[kol + '_u12hi'], dodatkowe[kol + '_u12lo'] = np.floor(v / 16), v % 4096
    else:
        for b in range(8):
            dodatkowe[f'{kol}_bit{b}'] = np.floor(v / 2 ** b) % 2
        dodatkowe[kol + '_nibHi'], dodatkowe[kol + '_nibLo'] = np.floor(v / 16), v % 16
X_ext = pd.concat([X_A, pd.DataFrame(dodatkowe, index=X_A.index)], axis=1).astype('float32')
X_ext = X_ext.loc[:, X_ext.std() > 0]
print(f'   kandydatów: {X_A.shape[1]} (A) -> {X_ext.shape[1]} (rozszerzone)')

# ------------------------------------------------------------------
# 11. Pełny skan wszystkich parametrów OBD: które da się odkodować?
# ------------------------------------------------------------------
print('\n11. Pełny skan: każdy parametr OBD kontra wszystkie kandydaty')
# kandydaci i podział czasowy są wspólne dla wszystkich parametrów - standaryzujemy RAZ
X_tr, X_te = podziel(X_ext.dropna())
A_tr = X_tr.to_numpy(dtype=np.float64)
sd_tr = A_tr.std(0)
ok_kol = sd_tr > 1e-9
Z_tr = (A_tr - A_tr.mean(0)) / np.where(ok_kol, sd_tr, 1)
kolumny_ext = np.array(X_ext.columns)
maska_A = np.isin(kolumny_ext, X_A.columns)


def korelacje_z_celem(y_train):
    r = (Z_tr.T @ ((y_train - y_train.mean()) / max(y_train.std(), 1e-12))) / len(y_train)
    r[~ok_kol] = 0
    return r


wiersze = []
for kol_obd, y in wszystkie.items():
    ytr, yte = y.reindex(X_tr.index).to_numpy(dtype=float), y.reindex(X_te.index).to_numpy(dtype=float)
    if np.isnan(ytr).any() or np.isnan(yte).any() or ytr.std() < 1e-9 or yte.std() < 1e-9:
        continue                                              # stały w treningu lub teście - nie do oceny
    binarny = y.nunique() <= 2
    r = korelacje_z_celem(ytr)
    prog = float(np.quantile([np.abs(korelacje_z_celem(np.roll(ytr, np.random.randint(len(ytr) // 10, len(ytr) * 9 // 10)))).max()
                              for _ in range(20)], 0.99))
    j = int(np.abs(r).argmax())
    top, top_A = kolumny_ext[j], kolumny_ext[int(np.where(maska_A, np.abs(r), -1).argmax())]
    if binarny:                                               # flagi 0/1 (hamulec, sprzęgło...) oceniamy przez AUC
        znak = np.sign(r[j])
        wynik = roc_auc_score(yte, znak * X_te[top].to_numpy()) if len(np.unique(yte)) == 2 else np.nan
        wynik_A, wzor = np.nan, f'flaga: {top} (znak {int(znak):+d})'
        ocena = 'ODKODOWANY' if wynik >= 0.98 else 'PRAWDOPODOBNY' if wynik >= 0.9 else 'SŁABY'
    else:
        reg = LinearRegression().fit(X_tr[[top]], ytr)
        wynik = r2_score(yte, reg.predict(X_te[[top]]))
        wynik_A = r2_score(yte, LinearRegression().fit(X_tr[[top_A]], ytr).predict(X_te[[top_A]]))
        wzor = f'y = {reg.coef_[0]:.6g}*{top} + {reg.intercept_:.4g}'
        ocena = 'ODKODOWANY' if wynik >= 0.95 else 'PRAWDOPODOBNY' if wynik >= 0.8 else 'SŁABY'
    wiersze.append(dict(parametr=kol_obd, typ='binarny (AUC)' if binarny else 'ciągły (R2)', kandydat=top, r_train=r[j],
                        prog_99=prog, istotny=abs(r[j]) > prog, wynik_test=wynik, wynik_tylko_A=wynik_A, ocena=ocena, wzor=wzor))
t11 = pd.DataFrame(wiersze).sort_values('wynik_test', ascending=False)
print(t11[['parametr', 'typ', 'kandydat', 'r_train', 'istotny', 'wynik_test', 'wynik_tylko_A', 'ocena']].round(3).to_string(index=False))
print('   Uwaga: wysoki wynik sygnału zależnego od obrotów lub temperatury nie dowodzi własnego bajtu (patrz etap 8).')
t11.to_csv(f'{WYNIKI}/skan_wszystkich_obd.csv', index=False)

# ------------------------------------------------------------------
# 12. Własne opóźnienie każdego sygnału (dobrane na treningu)
# ------------------------------------------------------------------
print('\n12. Własne opóźnienie sygnału (+/- 3 s) dobrane na treningu, wynik na teście')
wiersze = []
for cel_nazwa in tabela.index:
    kol, y = tabela.loc[cel_nazwa, 'A_top1'], cele[cel_nazwa]
    n_tr = int(len(y) * UDZIAL_TRENINGU)
    kory = {l: abs(X_A[kol].shift(l).iloc[:n_tr].corr(y.iloc[:n_tr])) for l in range(-30, 31)}
    najl = max(kory, key=lambda l: 0 if np.isnan(kory[l]) else kory[l])
    r2 = {}
    for l in (0, najl):
        d = pd.concat([X_A[[kol]].shift(l), y.rename('y')], axis=1).dropna()
        r2[l] = r2_lin(*podziel(d), [kol])[0]
    wiersze.append(dict(cel=cel_nazwa, kandydat=kol, lag_s=najl * DT, R2_lag0=r2[0], R2_z_lagiem=r2[najl]))
t12 = pd.DataFrame(wiersze)
print(t12.round(3).to_string(index=False))
t12.to_csv(f'{WYNIKI}/opoznienia_na_treningu.csv', index=False)

# ------------------------------------------------------------------
# 13. Walidacja blokowa w czasie (stabilność wyniku)
# ------------------------------------------------------------------
print('\n13. Walidacja blokowa (5 rosnących okien czasowych)')
wiersze = []
for cel_nazwa, cechy in c_A.items():
    dane = pd.concat([X_A[cechy], cele[cel_nazwa].rename('y')], axis=1).dropna()
    for nazwa_m, fabryka in [('Linear', LinearRegression), ('HistGB', lambda: HistGradientBoostingRegressor(random_state=42))]:
        r2_folds = []
        for tr, te in TimeSeriesSplit(n_splits=5, gap=PRZERWA).split(dane):
            mod = fabryka().fit(dane.iloc[tr][cechy], dane.iloc[tr]['y'])
            r2_folds.append(r2_score(dane.iloc[te]['y'], mod.predict(dane.iloc[te][cechy])))
        wiersze.append(dict(cel=cel_nazwa, model=nazwa_m, R2_srednia=np.mean(r2_folds), R2_min=np.min(r2_folds),
                            foldy=' '.join(f'{x:.2f}' for x in r2_folds)))
t13 = pd.DataFrame(wiersze)
print(t13.round(3).to_string(index=False))
t13.to_csv(f'{WYNIKI}/walidacja_blokowa.csv', index=False)

# ------------------------------------------------------------------
# 14. Cechy nieliniowe (iloczyny, ilorazy, kwadraty) - bez opóźnienia i z jednym wspólnym opóźnieniem z etapu 12
# ------------------------------------------------------------------
def nieliniowe_r2(przes, y, baza, koniec=1.0):
    """Regresja liniowa na cechach + ich iloczynach, ilorazach i kwadratach.
    Zwraca (R2 samych cech, R2 z cechami nieliniowymi, najważniejszy nowy człon).
    koniec < 1: używamy tylko początku danych (np. samej części treningowej, do doboru opóźnień)."""
    dane = pd.concat([przes, y.rename('y')], axis=1).dropna()
    dane = dane.iloc[:int(len(dane) * koniec)]
    nowe = {}
    for i, a in enumerate(baza):
        nowe[f'{a}^2'] = dane[a] ** 2
        for b in baza[i + 1:]:
            nowe[f'{a}*{b}'] = dane[a] * dane[b]
            nowe[f'{a}/{b}'] = dane[a] / (dane[b].abs() + 1)
            nowe[f'{b}/{a}'] = dane[b] / (dane[a].abs() + 1)
    d2 = pd.concat([dane, pd.DataFrame(nowe)], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    train, test = podziel(d2)
    kol_n = list(nowe)
    sk = StandardScaler().fit(train[baza + kol_n])
    mod = LinearRegression().fit(sk.transform(train[baza + kol_n]), train['y'])
    r2_nl = r2_score(test['y'], mod.predict(sk.transform(test[baza + kol_n])))
    czlon = pd.Series(np.abs(mod.coef_), index=baza + kol_n)[kol_n].idxmax()
    return r2_lin(train, test, baza)[0], r2_nl, czlon


print('\n14. Cechy nieliniowe dla sygnałów, których nie opisuje jeden bajt (R2_top1 < 0.95)')
opoznienie_tren = t12.set_index('cel')['lag_s']          # opóźnienie dobrane na TRENINGU (etap 12)
wiersze = []
for cel_nazwa in tabela.index:
    if tabela.loc[cel_nazwa, 'R2_top1_A'] >= 0.95:
        continue
    if tabela.loc[cel_nazwa, 'test_poza_zakresem'] > 0.1:      # sygnał z trendem: cechy nieliniowe ekstrapolują i dają R2 << 0
        print(f'   pomijam {cel_nazwa}: {tabela.loc[cel_nazwa, "test_poza_zakresem"]:.0%} testu poza zakresem treningu (trend)')
        continue
    baza = c_A[cel_nazwa][:5]
    lag_tren = int(round(opoznienie_tren[cel_nazwa] / DT))
    wynik = {lag: nieliniowe_r2(X_A[baza].shift(lag), cele[cel_nazwa], baza) for lag in sorted({0, lag_tren})}
    wiersze.append(dict(cel=cel_nazwa, lag_s=lag_tren * DT, R2_liniowy_5_cech=wynik[0][0], R2_z_iloczynami=wynik[0][1],
                        R2_iloczyny_z_lagiem=wynik[lag_tren][1], R2_najlepszy_ML=tabela.loc[cel_nazwa, ['A', 'B_topK', 'B_full']].max(),
                        najwazniejszy_czlon=wynik[lag_tren][2]))
t14 = pd.DataFrame(wiersze)
print(t14.round(3).to_string(index=False) if len(t14) else '   (wszystkie sygnały odkodowane jednym bajtem)')
t14.to_csv(f'{WYNIKI}/cechy_nieliniowe.csv', index=False)

# ------------------------------------------------------------------
# 15. To samo, ale każda cecha dostaje WŁASNE opóźnienie
#     Opóźnienie fizyczne (turbina za pedałem) dotyczy tylko niektórych cech. Dobieramy je tym, co liczy się w modelu:
#     R2 modelu nieliniowego na końcu CZĘŚCI TRENINGOWEJ (test zostaje nietknięty). Korelacja pojedynczej cechy
#     z celem się do tego nie nadaje - przy zależności iloczynowej nic nie mówi.
# ------------------------------------------------------------------
print('\n15. Cechy nieliniowe z osobnym opóźnieniem każdej cechy (-1..+3 s, dobór na części treningowej)')
wiersze = []
for cel_nazwa in (t14['cel'] if len(t14) else []):           # pusta tabela = wszystko odkodowane jednym bajtem
    y, baza = cele[cel_nazwa], c_A[cel_nazwa][:5]
    przesun = lambda lagi: pd.DataFrame({kol: X_A[kol].shift(l) for kol, l in lagi.items()})
    lagi_cech = {kol: 0 for kol in baza}
    najl_r2 = nieliniowe_r2(przesun(lagi_cech), y, baza, koniec=UDZIAL_TRENINGU)[1]
    for przejscie in range(2):                               # dwa przebiegi po cechach (spadek współrzędnych)
        for kol in baza:
            for l in range(-10, 31, 5):                      # co 0.5 s
                r2 = nieliniowe_r2(przesun({**lagi_cech, kol: l}), y, baza, koniec=UDZIAL_TRENINGU)[1]
                if r2 > najl_r2 + 0.002:                     # zmiana tylko przy wyraźnej poprawie
                    najl_r2, lagi_cech[kol] = r2, l
    _, r2_osobne, czlon = nieliniowe_r2(przesun(lagi_cech), y, baza)
    w14 = t14.set_index('cel').loc[cel_nazwa]
    wiersze.append(dict(cel=cel_nazwa, R2_bez_opoznienia=w14['R2_z_iloczynami'], R2_wspolne_opoznienie=w14['R2_iloczyny_z_lagiem'],
                        R2_osobne_opoznienia=r2_osobne, R2_najlepszy_ML=w14['R2_najlepszy_ML'],
                        lagi_s=', '.join(f"{k.split('_', 1)[1]}:{l * DT:+.1f}" for k, l in lagi_cech.items()), czlon=czlon))
t15 = pd.DataFrame(wiersze)
print(t15.round(3).to_string(index=False) if len(t15) else '   (brak sygnałów do sprawdzenia)')
t15.to_csv(f'{WYNIKI}/opoznienia_osobne.csv', index=False)

# ------------------------------------------------------------------
# 16. Odwrotny skan: który parametr OBD pasuje do każdego kandydata CAN?
#     Pokazuje też, które ramki w logu zostają bez dopasowania.
# ------------------------------------------------------------------
print('\n16. Odwrotny skan: dla kandydatów CAN szukamy najlepiej pasującego parametru OBD')


def standaryzuj(M):
    A = M.to_numpy(dtype=np.float64)
    sd = A.std(0)
    return (A - A.mean(0)) / np.where(sd > 1e-9, sd, np.inf)       # stałe kolumny -> same zera


Xr_tr, _ = podziel(X_A.dropna())
OBD_tr = pd.DataFrame(wszystkie).reindex(Xr_tr.index)
OBD_tr = OBD_tr.loc[:, OBD_tr.std() > 1e-9]
R = pd.DataFrame(standaryzuj(Xr_tr).T @ standaryzuj(OBD_tr) / len(Xr_tr), index=Xr_tr.columns, columns=OBD_tr.columns)

# korelacja RÓŻNIC (zmiana w ciągu 30 s; wolne temperatury też się w tym czasie zmieniają): wspólny trend lub jeden skok przy starcie silnika nie daje wysokiego r
Xd = Xr_tr.diff(300).dropna()
Od = OBD_tr.diff(300).reindex(Xd.index)
R_diff = pd.DataFrame(standaryzuj(Xd).T @ standaryzuj(Od) / len(Xd), index=Xr_tr.columns, columns=OBD_tr.columns)
udzial_modalny = OBD_tr.apply(lambda c: c.round(3).value_counts(normalize=True).iloc[0])   # udział najczęstszej wartości

# to samo po usunięciu liniowego wpływu obrotów i pedału (co zostaje, gdy wyjaśnimy obciążenie?)
C = pd.DataFrame({k: cele[k].reindex(Xr_tr.index) for k in kontrole})
res_x = Xr_tr - LinearRegression().fit(C, Xr_tr).predict(C)
res_o = OBD_tr - LinearRegression().fit(C, OBD_tr).predict(C)
R_cz = pd.DataFrame(standaryzuj(res_x).T @ standaryzuj(res_o) / len(Xr_tr), index=Xr_tr.columns, columns=OBD_tr.columns)

# kandydaci wskazani przez test warunkowy (etap 8) oraz 0x120 D5D6 (powtarza się w etapach 8, 14)
ciekawe = sorted(set(t8['kandydat']) | {c for c in X_A.columns if c.startswith('00000120_D5D6')})
wiersze = []
for kol in ciekawe:
    top_r = R.loc[kol].abs().sort_values(ascending=False).head(3)
    top_c = R_cz.loc[kol].abs().sort_values(ascending=False).head(3)
    print(f'   {kol}')
    print('      surowo:                      ' + ' | '.join(f'{k[:32]} ({R.loc[kol, k]:+.2f})' for k in top_r.index))
    print('      bez obrotów i pedału:        ' + ' | '.join(f'{k[:32]} ({R_cz.loc[kol, k]:+.2f})' for k in top_c.index))
    wiersze.append(dict(kandydat=kol, najlepszy_surowo=top_r.index[0], r_surowo=R.loc[kol, top_r.index[0]],
                        najlepszy_po_kontroli=top_c.index[0], r_po_kontroli=R_cz.loc[kol, top_c.index[0]]))
pd.DataFrame(wiersze).to_csv(f'{WYNIKI}/odwrotny_skan_ciekawe.csv', index=False)

# mapa ramek: najlepsze dopasowanie do OBD w każdej ramce CAN
Rabs = R.abs()
mapa = pd.DataFrame({'ID': [c.split('_')[0] for c in R.index], 'kandydat': R.index,
                     'parametr_OBD': Rabs.idxmax(axis=1).values, 'r': Rabs.max(axis=1).values})
mapa['r_roznice'] = [abs(R_diff.loc[k, p]) for k, p in zip(mapa['kandydat'], mapa['parametr_OBD'])]
mapa['udzial_modalny'] = mapa['parametr_OBD'].map(udzial_modalny)
mapa['ocena'] = np.where((mapa['r'] > 0.9) & (mapa['r_roznice'] < 0.3) & (mapa['udzial_modalny'] > 0.5), 'PODEJRZANE (prawie stała kolumna OBD + brak wspólnych zmian)',
                         np.where((mapa['r'] > 0.9) & (mapa['r_roznice'] > 0.5), 'wiarygodne',
                                  np.where(mapa['r'] > 0.9, 'sam trend? (r wysokie, zmiany nie)', '')))
mapa_ID = mapa.loc[mapa.groupby('ID')['r'].idxmax()].sort_values('r', ascending=False)
print('\n   Mapa ramek (r<0.5 = niewyjaśniona; r_roznice = korelacja zmian w 30 s, niska przy wysokim r = pozorne dopasowanie):')
print(mapa_ID.round(3).to_string(index=False))

mapa_ID.to_csv(f'{WYNIKI}/mapa_ramek.csv', index=False)

# ------------------------------------------------------------------
# 17. Hipoteza: 0x120 D6D7 to wypełnienie zaworu sterującego doładowaniem (N75). Czy z nim doładowanie się odkodowuje?
# ------------------------------------------------------------------
print('\n17. Hipoteza N75: sygnał zaworu doładowania w 0x120 i jego wpływ na ciśnienie ładowania')
kol_n75 = next((k for k in wszystkie if 'stosunk' in k and 'ładowania' in k), None)
t17 = pd.DataFrame()
if kol_n75 is not None and 'Ciśniemnie ładowania' in cele:
    n75 = wszystkie[kol_n75]
    kand_120 = [c for c in X_A.columns if c.startswith('00000120_')]
    dane = pd.concat([X_A[kand_120], n75.rename('y')], axis=1).dropna()
    tr, te = podziel(dane)
    # wybór kandydata po korelacji różnic na treningu (odporne na trend)
    rd = pd.DataFrame(standaryzuj(tr[kand_120].diff(10).dropna()).T @ standaryzuj(tr[['y']].diff(10).dropna()) / (len(tr) - 10), index=kand_120)[0].abs()
    k_n75 = rd.idxmax()
    print(f'   zawór doładowania w OBD: "{kol_n75}", najlepszy kandydat w 0x120: {k_n75} (r różnic = {rd.max():.2f}), '
          f'R2 testu = {r2_lin(tr, te, [k_n75])[0]:.3f}')
    # doładowanie ~ obroty + pedał + N75 (+ iloczyny), wspólne opóźnienie wybrane na treningu, walidacja blokowa
    y = cele['Ciśniemnie ładowania']
    wiersze = []
    for lag_s in (0, 0.5, 1.0, 1.5, 2.0):
        l = int(round(lag_s / DT))
        F = pd.DataFrame({'n75': X_A[k_n75].shift(l), 'rpm': cele['Prędkość silnika'].shift(l)})
        if 'Wartosc kalkulowana pozycji pedalu gazu' in cele:
            F['pedal'] = cele['Wartosc kalkulowana pozycji pedalu gazu'].shift(l)
        F['n75*rpm'] = F['n75'] * F['rpm']
        F['n75*pedal'] = F['n75'] * F['pedal'] if 'pedal' in F else 0
        F = F.dropna()
        d = pd.concat([F, y.rename('y')], axis=1).dropna()
        tr2, te2 = podziel(d)
        baza = ['rpm', 'pedal'] if 'pedal' in F else ['rpm']
        wiersze.append(dict(lag_s=lag_s, R2_obroty_pedal=r2_lin(tr2, te2, baza)[0], R2_z_N75=r2_lin(tr2, te2, baza + ['n75'])[0],
                            R2_z_N75_iloczyny=r2_lin(tr2, te2, list(F.columns))[0]))
    t17 = pd.DataFrame(wiersze)
    print(t17.round(3).to_string(index=False))
    # walidacja blokowa najlepszego ustawienia (lag z największym R2_z_N75; iloczyny często pogarszają wynik, więc walidujemy model liniowy)
    lag_best = int(round(t17.loc[t17['R2_z_N75'].idxmax(), 'lag_s'] / DT))
    F = pd.DataFrame({'n75': X_A[k_n75].shift(lag_best), 'rpm': cele['Prędkość silnika'].shift(lag_best)})
    F['pedal'] = cele['Wartosc kalkulowana pozycji pedalu gazu'].shift(lag_best) if 'Wartosc kalkulowana pozycji pedalu gazu' in cele else 0
    F['n75*rpm'], F['n75*pedal'] = F['n75'] * F['rpm'], F['n75'] * F['pedal']
    d = pd.concat([F[['n75', 'rpm', 'pedal']], y.rename('y')], axis=1).dropna()
    foldy = [r2_score(d['y'].iloc[te_i], LinearRegression().fit(d.drop(columns='y').iloc[tr_i], d['y'].iloc[tr_i])
                      .predict(d.drop(columns='y').iloc[te_i])) for tr_i, te_i in TimeSeriesSplit(5).split(d)]
    print(f'   walidacja blokowa (lag {lag_best * DT:+.1f} s): ' + ' '.join(f'{f:.2f}' for f in foldy) + f'  | średnia {np.mean(foldy):.3f}')
    t17.to_csv(f'{WYNIKI}/hipoteza_N75.csv', index=False)
else:
    print('   brak parametru zaworu doładowania lub doładowania w OBD - pomijam')

# ------------------------------------------------------------------
# 18. Weryfikacja wzorów na niezależnych połowach logu: dopasuj na jednej, sprawdź na drugiej
# ------------------------------------------------------------------
print('\n18. Wzory ciągłe: dopasowanie na 1. połowie -> test na 2. i odwrotnie')
wiersze = []
for _, w in t11[t11['ocena'].isin(['ODKODOWANY', 'PRAWDOPODOBNY']) & t11['typ'].str.startswith('ciągły')].iterrows():
    d = pd.concat([X_ext[[w['kandydat']]], wszystkie[w['parametr']].rename('y')], axis=1).dropna()
    pol = len(d) // 2
    a, b = d.iloc[:pol - PRZERWA], d.iloc[pol + PRZERWA:]
    k = [w['kandydat']]
    r_ab = r2_score(b['y'], LinearRegression().fit(a[k], a['y']).predict(b[k]))
    r_ba = r2_score(a['y'], LinearRegression().fit(b[k], b['y']).predict(a[k]))
    wiersze.append(dict(parametr=w['parametr'], kandydat=w['kandydat'], R2_1_na_2=r_ab, R2_2_na_1=r_ba, ocena=w['ocena']))
t18 = pd.DataFrame(wiersze)
if len(t18):
    t18['stabilny'] = (t18[['R2_1_na_2', 'R2_2_na_1']].min(axis=1) > 0.8)
    print(t18.round(3).to_string(index=False))
    t18.to_csv(f'{WYNIKI}/weryfikacja_polowy.csv', index=False)

# ------------------------------------------------------------------
# 19. Sygnały z trendem (temperatury, napięcie) i nieodkodowane: walidacja PRZEPLATANA blokami
#     Podział 70/30 w czasie karze sygnał, który tylko rośnie (test poza zakresem treningu). Tu bloki 60 s na przemian
#     trafiają do treningu i testu, więc oba zbiory obejmują cały zakres. Kandydaci wybierani tylko na blokach treningowych.
# ------------------------------------------------------------------
print('\n19. Walidacja przeplatana blokami 60 s dla nieodkodowanych parametrów ciągłych')
BLOK = int(60 / DT)
slabe = t11[(t11['ocena'] == 'SŁABY') & t11['typ'].str.startswith('ciągły')]['parametr'].unique()
wiersze = []
for par in slabe:
    d = pd.concat([X_ext, wszystkie[par].rename('y')], axis=1).dropna()
    numer_bloku = np.arange(len(d)) // BLOK
    tr_m = (numer_bloku % 2 == 0)
    # odstęp: odrzucamy pierwszą i ostatnią sekundę każdego bloku, by sąsiednie bloki się nie dotykały
    pozycja = np.arange(len(d)) % BLOK
    ok = (pozycja >= 10) & (pozycja < BLOK - 10)
    tr, te = d[tr_m & ok], d[~tr_m & ok]
    if len(tr) < 500 or te['y'].std() < 1e-9:
        continue
    r = pd.Series(standaryzuj(tr.drop(columns='y')).T @ standaryzuj(tr[['y']])[:, 0] / len(tr), index=tr.columns[:-1]).abs().dropna()
    top = list(r.sort_values(ascending=False).head(20).index)
    kand, k5 = [top[0]], []
    for c in top:                                         # top-5 bez prawie identycznych kopii
        if all(abs(np.corrcoef(tr[c], tr[k])[0, 1]) < 0.995 for k in k5):
            k5.append(c)
        if len(k5) == 5:
            break
    r2_1 = r2_score(te['y'], LinearRegression().fit(tr[kand], tr['y']).predict(te[kand]))
    r2_5 = r2_score(te['y'], LinearRegression().fit(tr[k5], tr['y']).predict(te[k5]))
    hgb = HistGradientBoostingRegressor(max_iter=200).fit(tr[k5], tr['y'])
    # filtr górnoprzepustowy: odejmujemy średnią kroczącą 120 s, zostają tylko szybsze zmiany; wspólny trend znika
    okno = int(120 / DT)
    hp = d[[top[0], 'y']] - d[[top[0], 'y']].rolling(okno, center=True, min_periods=okno // 2).mean()
    r_hp = hp.dropna().corr().iloc[0, 1]
    reg = LinearRegression().fit(d[[top[0]]], d['y'])
    wiersze.append(dict(parametr=par[:45], kandydat=top[0], r_train=r[top[0]],
                        R2_top1=r2_1, R2_top5_liniowy=r2_5, R2_top5_HistGB=r2_score(te['y'], hgb.predict(te[k5])),
                        r_szybkie_zmiany=r_hp, wzor=f'y = {reg.coef_[0]:.4g}*x + {reg.intercept_:.4g}'))
t19 = pd.DataFrame(wiersze)
if len(t19):
    dobry = t19[['R2_top1', 'R2_top5_liniowy', 'R2_top5_HistGB']].max(axis=1) > 0.9
    # ten sam kandydat dopasowany do kilku różnych parametrów = zwykle wspólny trend, nie sygnał
    uzycia = t19[dobry].groupby('kandydat')['parametr'].transform('nunique').reindex(t19.index).fillna(0)
    t19['ocena'] = np.where(~dobry, 'nadal nieodkodowany',
                    np.where((t19['r_szybkie_zmiany'].abs() > 0.5) & (uzycia <= 2), 'DOPASOWANY (potwierdzony szybkimi zmianami)',
                             'DOPASOWANY, ale tylko trend? (do potwierdzenia)'))
    print(t19.drop(columns='wzor').round(3).to_string(index=False))
    print('   wzory:'); [print(f"      {a}: {b}") for a, b in zip(t19['parametr'], t19['wzor'])]
    t19.to_csv(f'{WYNIKI}/walidacja_przeplatana.csv', index=False)

# ------------------------------------------------------------------
# Podsumowanie: tropy
# ------------------------------------------------------------------
print('\n================ TROPY I WNIOSKI ================')
odk = t11[t11['ocena'] == 'ODKODOWANY']
print(f'Odkodowane sygnały OBD ({len(odk)}):')
for _, w in odk.iterrows():
    print(f"   {w['parametr']:<45} {w['wzor']}   [wynik test: {w['wynik_test']:.3f}]")
print('Prawdopodobne (do potwierdzenia):', ', '.join(t11[t11['ocena'] == 'PRAWDOPODOBNY']['parametr']) or 'brak')
print('Mają własny sygnał niezależny od obrotów i pedału:', ', '.join(t8[t8['wniosek'] == 'MA WŁASNY SYGNAŁ']['cel']) or 'żaden')
print('Złożenie 16-bit potwierdzone (stosunek ~256):', ', '.join(t7[t7['wniosek'].str.startswith('POTWIERDZONE')]['cel']) or 'żadne')
for _, w in t14.iterrows():
    najlepszy_nl = max(w['R2_z_iloczynami'], w['R2_iloczyny_z_lagiem'])
    if najlepszy_nl >= 0.95 and najlepszy_nl > w['R2_liniowy_5_cech'] + 0.05:     # R2 << 0 = rozbieżność, nie trop
        print(f"TROP NIELINIOWY: {w['cel']} zależy od iloczynu/ilorazu cech ({w['najwazniejszy_czlon']}), opóźnienie {w['lag_s']:+.1f} s, "
              f"R2 {w['R2_liniowy_5_cech']:.2f} -> {w['R2_z_iloczynami']:.2f} (bez opóźnienia), {w['R2_iloczyny_z_lagiem']:.2f} (z opóźnieniem)")
for _, w in t15.iterrows():
    if w['R2_osobne_opoznienia'] >= 0.5 and w['R2_osobne_opoznienia'] > max(w['R2_bez_opoznienia'], w['R2_wspolne_opoznienie']) + 0.01:
        print(f"TROP OPÓŹNIEŃ: {w['cel']} - osobne opóźnienia cech ({w['lagi_s']}) poprawiają R2 do {w['R2_osobne_opoznienia']:.2f} "
              f"(bez opóźnienia {w['R2_bez_opoznienia']:.2f}, wspólne {w['R2_wspolne_opoznienie']:.2f})")
if len(t17):
    print(f"TROP N75: doładowanie z zaworem ({k_n75}) R2 {t17['R2_obroty_pedal'].max():.2f} -> {t17['R2_z_N75'].max():.2f} "
          f"(lag {t17.loc[t17['R2_z_N75'].idxmax(), 'lag_s']:+.1f} s)")
if len(t19):
    print('Po walidacji przeplatanej dopasowane (wcześniej SŁABY):', ', '.join(f"{a} ({b})" for a, b in zip(t19[t19['ocena'].str.startswith('DOPASOWANY')]['parametr'], t19[t19['ocena'].str.startswith('DOPASOWANY')]['kandydat'])) or 'brak')
if len(t18):
    print('Wzory niestabilne między połowami logu (nie ufać):', ', '.join(t18[~t18['stabilny']]['parametr']) or 'brak')
pozorne = mapa_ID[mapa_ID['ocena'].str.startswith('PODEJRZANE')]
if len(pozorne):
    print('Podejrzane dopasowania w mapie ramek (wysokie r, niskie r różnic):', ', '.join(f"{a}->{b[:25]}" for a, b in zip(pozorne['kandydat'], pozorne['parametr_OBD'])))
print(f"Nieodkodowane (SŁABY): {(t11['ocena'] == 'SŁABY').sum()} - sygnał może nie być na tej magistrali, być kodowany "
      f"na >16 bitach lub przez tablicę, albo mieć za mało zmienności w logu.")

# ------------------------------------------------------------------
# Wykresy
# ------------------------------------------------------------------
ax = tabela[['A', 'B_topK', 'B_full']].plot.bar(figsize=(13, 5))
ax.set_ylabel('R2 na zbiorze testowym (najlepszy model)')
ax.axhline(0, color='k', lw=0.5)
plt.xticks(rotation=40, ha='right')
plt.tight_layout()
plt.savefig(f'{WYNIKI}/r2_porownanie.png', dpi=130)
plt.close()

plt.figure(figsize=(10, 4))
plt.plot(profil_A.index, profil_A.values, label=f"A: {off_A['kandydat']}")
plt.plot(profil_B.index, profil_B.values, label=f"B: {off_B['kandydat']}")
plt.xlabel('lag [s]')
plt.ylabel('|korelacja z prędkością OBD|')
plt.legend()
plt.tight_layout()
plt.savefig(f'{WYNIKI}/profil_offsetu.png', dpi=130)
plt.close()

do_rysunku = odk[odk['typ'].str.startswith('ciągły')].head(12)
if len(do_rysunku):
    fig, osie = plt.subplots((len(do_rysunku) + 1) // 2, 2, figsize=(15, 2.6 * ((len(do_rysunku) + 1) // 2)), squeeze=False)
    for ax, (_, w) in zip(osie.ravel(), do_rysunku.iterrows()):
        d = pd.concat([X_ext[[w['kandydat']]], wszystkie[w['parametr']].rename('y')], axis=1).dropna()
        tr, te = podziel(d)
        ax.plot(te.index * DT, te['y'], 'k', lw=1, label='OBD')
        ax.plot(te.index * DT, LinearRegression().fit(tr[[w['kandydat']]], tr['y']).predict(te[[w['kandydat']]]), 'r', lw=.8,
                label=w['kandydat'])
        ax.set_title(w['parametr'], fontsize=8)
        ax.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(f'{WYNIKI}/zdekodowane_sygnaly.png', dpi=110)
    plt.close()

print(f'\nGotowe. Pliki w katalogu: {os.path.abspath(WYNIKI)}')
