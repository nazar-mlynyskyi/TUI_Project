# Návod na spustenie kódu

Celý kód je v notebooku `predictive_maintenance.ipynb`.

## 1. Stiahnutie

```bat
git clone https://github.com/nazar-mlynyskyi/TUI_Project.git
cd TUI_Project
```

## 2. Inštalácia

Potrebný je Python a pripojenie na internet. Príkazy sú pre Windows `cmd`,
každý sa spúšťa zvlášť:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Na systéme Linux alebo macOS sa prostredie aktivuje príkazom
`source .venv/bin/activate`.

## 3. Spustenie

```bat
jupyter notebook predictive_maintenance.ipynb
```

V notebooku treba zvoliť *Run All* alebo spúšťať bunky postupne zhora nadol
(Shift + Enter). Poradie je dôležité, pretože bunky na seba nadväzujú.

Vo VS Code treba otvoriť notebook a cez *Select Kernel* vybrať prostredie `.venv`.

Celý beh trvá približne 6 minút na CPU. Bunky `[1]`–`[17]` trvajú asi 1 minútu,
`[18]` a `[19]` sú doplnkové pokusy a možno ich vynechať.

## 4. Bunky notebooku

| Bunky | Čo robia |
|---|---|
| `[1]` | importy a nastavenie seedu |
| `[2]`–`[3]` | načítanie dát a graf rozloženia tried |
| `[4]`–`[5]` | rozdelenie dát, One-Hot kódovanie, štandardizácia, `DataLoader` |
| `[6]`–`[8]` | definícia siete, `pos_weight`, trénovacia funkcia |
| `[9]`–`[10]` | trénovanie MLP-A a MLP-B, krivky učenia |
| `[11]` | logistická regresia |
| `[12]` | výber rozhodovacieho prahu na validácii |
| `[13]`–`[16]` | metriky na teste, matice zámen, PR krivky, porovnanie modelov |
| `[17]` | chybne klasifikované vzorky |
| `[18]`–`[19]` | veľkosť siete a citlivosť na seed |

## 5. Výstupy

- `results/*.csv` – tabuľky s metrikami a chybne klasifikovanými vzorkami
- `results/figures/*.png` – grafy

Pri opakovanom spustení sa tieto súbory prepíšu.

## Riešenie problémov

- **`No module named 'pandas'`** – notebook beží v inom prostredí. Treba vybrať
  kernel z `.venv` a znova spustiť `pip install -r requirements.txt`.
- **Chýba `data/ai4i2020.csv`** – notebook ho pri spustení sám stiahne z UCI.
