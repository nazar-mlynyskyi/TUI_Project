# Prediktívna údržba priemyselného zariadenia

Semestrálny projekt – Techniky umelej inteligencie, Zadanie 05.

**Cieľ:** z prevádzkových parametrov stroja určiť, či je vzorka
**bez poruchy (0)** alebo **s poruchou (1)**. Ide o binárnu klasifikáciu
aktuálneho stavu, nie o odhad času do poruchy.

## Dataset

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), UCI, ID 601.

- 10 000 vzoriek, bez chýbajúcich hodnôt a duplicít.
- **Syntetické dáta** – výsledky nemusia platiť pre reálne stroje.
- Cieľ: `Machine failure` – 9 661 bez poruchy (96,61 %), 339 porúch (3,39 %).
- Vstupy: `Type`, teplota vzduchu, procesná teplota, otáčky, krútiaci moment,
  opotrebenie nástroja.
- Odstránené stĺpce: `UDI`, `Product ID` (identifikátory) a `TWF`, `HDF`,
  `PWF`, `OSF`, `RNF` (opisujú poruchu → únik cieľovej informácie).

## Technológie

Python, PyTorch, NumPy, pandas, scikit-learn, Matplotlib, Jupyter.

## Inštalácia a spustenie

V priečinku projektu (príkazy pre Windows `cmd`, každý zvlášť):

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook predictive_maintenance.ipynb
```

V notebooku spustite bunky zhora nadol (Shift + Enter) alebo *Run All*.
Celý beh trvá približne 6 minút; hlavná časť (bunky `[1]`–`[17]`) asi 1 minútu,
zvyšok sú doplnkové pokusy. Grafy a tabuľky sa uložia do `results/`.
Ak chýba `data/ai4i2020.csv`, notebook ho stiahne z UCI.
Notebook funguje aj v Google Colab.

## Postup v notebooku `predictive_maintenance.ipynb`

Notebook má časti A–H, bunky sú očíslované `[1]`–`[19]`.

1. Načítanie dát, kontrola, graf nerovnováhy tried.
2. Stratifikované rozdelenie 70 / 15 / 15 % (tréning / validácia / test).
3. One-Hot kódovanie `Type`, štandardizácia čísel (priemer a odchýlka **iba z tréningu**).
4. Dve neurónové siete MLP v PyTorch (8 → 32 → 16 → 1, ReLU,
   `BCEWithLogitsLoss`, Adam):
   - **MLP-A** – bez vyvažovania tried,
   - **MLP-B** – s `pos_weight = počet bez poruchy / počet porúch ≈ 28,5`.
5. Logistická regresia ako porovnávací model.
6. Výber rozhodovacieho prahu pre každý model na **validácii** (max. F1).
7. Záverečné vyhodnotenie na **teste** s pevným prahom: precision, recall, F1,
   PR-AUC, matica zámen; zoznam chybne klasifikovaných vzoriek.
8. Doplnkové pokusy: tri veľkosti siete (iba validácia) a citlivosť na seed.

## Štruktúra

```
predictive-maintenance/
├── data/ai4i2020.csv
├── predictive_maintenance.ipynb   # celé riešenie (Jupyter notebook)
├── results/                       # grafy a tabuľky s metrikami
├── report/final_report.docx       # správa (IEEE), aj .pdf
├── presentation/outline.md        # osnova prezentácie
└── requirements.txt
```

## Reprodukovateľnosť

Pevný seed 42 (NumPy, PyTorch, generátor `DataLoader`) a výpočet na CPU –
opakované spustenie dáva rovnaké výsledky. Testovacie dáta sa
nepoužívajú pri trénovaní ani pri výbere prahu.

## Výsledky (test: 1 500 vzoriek, 51 porúch)

| Model | Prah | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Logistická regresia | 0,25 | 0,488 | 0,412 | 0,447 | 0,431 |
| **MLP-A** (bez váh) | 0,55 | 0,872 | 0,667 | **0,756** | **0,836** |
| MLP-B (`pos_weight`) | 0,97 | 0,824 | 0,549 | 0,659 | 0,731 |

- MLP je výrazne lepšia ako logistická regresia.
- `pos_weight` pri prahu 0,5 zachytí viac porúch (recall 0,88), ale spôsobí
  98 falošných poplachov; po výbere prahu na validácii neprinieslo zlepšenie.
- Pri šiestich seedoch bolo F1 na teste 0,708 ± 0,040 (MLP-A) a 0,673 ± 0,014
  (MLP-B). Seed 42 bol pre MLP-A najpriaznivejší, jej prednosť je preto iba mierna.

GitHub: https://github.com/nazar-mlynyskyi/TUI_Project
