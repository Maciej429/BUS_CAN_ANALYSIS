import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt

# Wczytanie plików CSV
pd1 = pd.read_csv('can_bus.csv', encoding='cp1250', sep=',', index_col=False)
print("Kolumny CAN:", pd1.columns.tolist())

pd2 = pd.read_csv('OBD_edited.csv', encoding='cp1250', sep=';', decimal=',', skiprows=[1])
print("Kolumny OBD:", pd2.columns.tolist())

# Ograniczenie liczby wierszy CAN
print(f"Liczba wierszy CAN przed cięciem: {pd1.shape[0]}")
pd1 = pd1[:1430000]
print(f"Liczba wierszy CAN po cięciu: {pd1.shape[0]}")

# Równomierny podział czasu
czas = 1929.9
pd1['Time Stamp'] = np.arange(len(pd1)) * (czas / len(pd1))

# Sprawdzenie unikalnych ID
print("Unikalne ID:", pd1['ID'].unique())

calkowity_czas = 1929.9

zliczenia_id = pd1['ID'].value_counts()

czestotliwosc_id = zliczenia_id / calkowity_czas

tabela_czestotliwosci = czestotliwosc_id.reset_index()
tabela_czestotliwosci.columns = ['ID', 'Srednia Czestotliwosc [Hz]']

# Wyświetlamy wynik (posortowany domyślnie od najczęstszych ramek)
print(tabela_czestotliwosci)


def bezpieczny_int(x):
    if pd.isna(x):
        return np.nan

    # Zamieniamy na tekst i usuwamy spacje
    x_str = str(x).strip()

    # Jeśli Pandas sztucznie dodał końcówkę '.0', obcinamy ją
    if x_str.endswith('.0'):
        x_str = x_str[:-2]

    try:
        # Tłumaczymy czysty system szesnastkowy (np. '1A' -> 26, '0' -> 0)
        return int(x_str, 16)
    except ValueError:
        return np.nan
kolumny_d = ['D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8']

przeliczone = pd1[kolumny_d].map(bezpieczny_int)

for kol in kolumny_d:
    pd1[kol] = przeliczone[kol].astype(float)

pd2 = pd2.rename(columns={'Time': 'Time Stamp'})

tabele_id = {}

# 2. Pobieramy unikalne wartości
unikalne = pd1['ID'].unique()

# 3. Iterujemy po unikalnych wartościach
for i in unikalne:
    tabele_id[i] = pd1[pd1['ID'] == i]

print(pd2.tail(10))

pd2['Time Stamp'] = np.arange(len(pd2)) * (calkowity_czas / len(pd2))
pd2['Time Stamp'] = pd.to_timedelta(pd2['Time Stamp'], unit='s')
pd2 = pd2.set_index('Time Stamp')
# Słownik do naprawy dziwnych "dat" z Excela
miesio_liczby = {
    'sty': '1', 'lut': '2', 'mar': '3', 'kwi': '4', 'maj': '5', 'cze': '6',
    'lip': '7', 'sie': '8', 'wrz': '9', 'paź': '10', 'lis': '11', 'gru': '12'
}

for col in pd2.columns:
    czysty_tekst = pd2[col].astype(str)

    # Usuwanie apostrofów i spacji (naprawa tysięcy)
    czysty_tekst = czysty_tekst.str.replace("'", "", regex=False).str.replace(' ', '', regex=False).str.replace('\xa0',
                                                                                                                '',
                                                                                                                regex=False)

    # Naprawa miesięcy
    for skrot, liczba in miesio_liczby.items():
        czysty_tekst = czysty_tekst.str.replace(f".{skrot}", f".{liczba}", regex=False)
        czysty_tekst = czysty_tekst.str.replace(f"{skrot}.", f"{liczba}.", regex=False)

    czysty_tekst = czysty_tekst.str.replace(',', '.', regex=False)

    pd2[col] = pd.to_numeric(czysty_tekst, errors='coerce')

# Wyrzucamy kolumny, które były czystym tekstem
pd2 = pd2.dropna(axis=1, how='all')


obd_przetworzone = pd2.resample('100ms').mean().interpolate(method='linear')

can_przetworzone = {}

for obiekty_id, subset in tabele_id.items():
    temp = subset.copy()
    temp['Time Stamp'] = pd.to_timedelta(temp['Time Stamp'], unit='s')
    temp = temp.set_index('Time Stamp')
    kolumny_num = temp.select_dtypes(include='number').columns
    gotowe_can = temp[kolumny_num].resample('100ms').mean().interpolate(method='linear')
    can_przetworzone[obiekty_id] = gotowe_can

tabele_do_zlaczenia = [obd_przetworzone.add_prefix('OBD_')]

for index, data in can_przetworzone.items():
    nowy_can = data.add_prefix(f'{index}_')
    tabele_do_zlaczenia.append(nowy_can)

df_final = pd.concat(tabele_do_zlaczenia, axis=1)
df_final = df_final.ffill().bfill()
df_final = df_final.dropna(axis=1, how='all')
df_final = df_final.dropna()
print(df_final.tail(5))

print("\n--- 1. PODGLĄD DANYCH OBD PO ZŁĄCZENIU I INTERPOLACJI ---")
istniejace_obd = [col for col in ['OBD_Prędkość silnika', 'OBD_Prędkość pojazdu', 'OBD_Temperatura cieczy chłodzącej'] if col in df_final.columns]
if istniejace_obd:
    print(df_final[istniejace_obd].head(10))

print("\n--- 2. PODGLĄD DANYCH CAN PO ZŁĄCZENIU I INTERPOLACJI (3 losowe bajty) ---")
kolumny_can_probka = [col for col in df_final.columns if not col.startswith('OBD_')][:3]
if kolumny_can_probka:
    print(df_final[kolumny_can_probka].head(10))
    print(df_final[kolumny_can_probka].tail(10))

print("\n--- 3. ŚREDNIE WARTOŚCI W SKALI MINUTOWEJ ---")
df_minuty = df_final.resample('1Min').mean()
print(df_minuty[istniejace_obd + kolumny_can_probka])


# 1. ODRZUCAMY KRAWĘDZIE (Margines bezpieczeństwa)
df_final_ml = df_final.iloc[1200:-600].copy()

df_final_ml = df_final_ml.loc[:, df_final_ml.std() > 0.01]

kolumny_obd_ml = [col for col in df_final_ml.columns if col.startswith('OBD_')]
kolumny_can_ml = [col for col in df_final_ml.columns if not col.startswith('OBD_')]

print(f"\n--- GOTOWE DANE DO ML ---")
print(f"Kolumny OBD (Cele): {len(kolumny_obd_ml)}")
print(f"Kolumny CAN (Cechy): {len(kolumny_can_ml)}")
print("-" * 25)

# Szeroka lista 10 parametrów reprezentujących różne układy fizyczne pojazdu
rozszerzone_obd = [
    'OBD_Prędkość silnika',  # Mechanika / Dynamika
    'OBD_Prędkość pojazdu',
    'OBD_Wartosc kalkulowana pozycji pedalu gazu',
    'OBD_Napięcie akumulatora',  # Elektryka
    'OBD_Temperatura cieczy chłodzącej',  # Termika silnika
    'OBD_Temperatura powietrza zasilanego',  # Termika dolotu
    'OBD_Obliczany przepływ powietrza',  # Powietrze (MAF)
    'OBD_Zlecona pozycja EGR (Recyrkulacja Spalin)',  # Ekologia / Zawory
    'OBD_Common Rail  ciśnienie paliwa',  # Układ paliwowy (z zachowaniem podwójnej spacji z pliku)
    'OBD_Ciśniemnie ładowania'  # Turbo
]

print("\n--- TEST KORELACJI DLA RÓŻNYCH UKŁADÓW FIZYCZNYCH ---")
for cel in rozszerzone_obd:
    if cel in df_final_ml.columns:
        korelacje_can = df_final_ml[kolumny_can_ml].corrwith(df_final_ml[cel]).abs()
        korelacje_can = korelacje_can.dropna()

        # Ograniczamy do top 5, żeby łatwiej porównać liderów
        najlepsze_5 = korelacje_can.sort_values(ascending=False).head(5)

        print(f"[{cel}]")
        print(najlepsze_5)
        print("-" * 50)
    else:
        print(f"[{cel}] - pominięto (kolumna nie istnieje lub była płaska)")

print("\n==================================================")
print("SZUKANIE PRAWDZIWYCH OBROTÓW W CAŁEJ MAGISTRALI CAN")
print("==================================================")

cel = 'OBD_Prędkość silnika'

X = df_final_ml[kolumny_can_ml]
y = df_final_ml[cel]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model_rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model_rf.fit(X_train, y_train)

y_pred = model_rf.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"Skuteczność modelu (R^2): {r2:.4f}")
print(f"Średni błąd przewidywania: {mae:.2f} RPM")

print("\nTOP 5 prawdziwych bajtów sterujących obrotami silnika:")
waznosci = pd.Series(model_rf.feature_importances_, index=kolumny_can_ml)
print(waznosci.sort_values(ascending=False).head(5).apply(lambda x: f"{x * 100:.2f}%"))

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import zscore

print("BRUTE-FORCE: SZUKANIE 'HIGH BYTE' OBROTÓW W CAŁYM CAN")


cel = 'OBD_Prędkość silnika'

# Bierzemy pierwsze 20 000 próbek
limit = min(20000, len(df_final_ml))
df_aktywne = df_final_ml.iloc[:limit].copy()
obd_sygnal = df_aktywne[cel]

wyniki = []

print("Skanowanie wszystkich 77 bajtów CAN z uwzględnieniem opóźnień czasowych (+/- 10s)...")

# Szukamy laga do 10 sekund w obie strony (przy rozdzielczości 100ms)
zakres_lag = range(-100, 101)

for kolumna in kolumny_can_ml:
    can_sygnal = df_aktywne[kolumna]

    najlepsza_kor = 0
    najlepszy_lag = 0

    for lag in zakres_lag:
        # Szybka korelacja na przesuniętym sygnale
        kor = can_sygnal.shift(lag).corr(obd_sygnal)

        if pd.notna(kor) and abs(kor) > abs(najlepsza_kor):
            najlepsza_kor = kor
            najlepszy_lag = lag

    wyniki.append({
        'Bajt_CAN': kolumna,
        'Korelacja': najlepsza_kor,
        'Lag_sekundy': najlepszy_lag / 10.0
    })

# Tworzymy tabelę wyników i sortujemy po absolutnej sile korelacji
df_wyniki = pd.DataFrame(wyniki)
df_wyniki['Abs_Kor'] = df_wyniki['Korelacja'].abs()
df_wyniki = df_wyniki.sort_values(by='Abs_Kor', ascending=False)

print("\n--- TOP 10 BAJTÓW NAJBARDZIEJ ZBLIŻONYCH DO OBROTÓW SILNIKA ---")
print(df_wyniki[['Bajt_CAN', 'Korelacja', 'Lag_sekundy']].head(10).to_string(index=False))