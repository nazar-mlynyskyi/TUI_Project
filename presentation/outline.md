# Osnova prezentácie (7 – 10 min)

Snímky s hovoreným textom v poznámkach: `presentation.pptx`.

**Prediktívna údržba priemyselného zariadenia pomocou neurónovej siete**
Všetky čísla pochádzajú z `results/` (notebook `predictive_maintenance.ipynb`, seed 42).

Rozdelenie pre dvojicu: **Člen 1** – problém, dáta, príprava dát, architektúra
(snímky 1–5). **Člen 2** – trénovanie, prah, výsledky, analýza chýb, záver
(snímky 6–11). Obaja si prejdú celú osnovu a „otázky na obhajobu“ na konci.

---

### 1. Titulná snímka (≈ 0:20) – Člen 1
Názov, mená, predmet TUI, Zadanie 05.

### 2. Problém prediktívnej údržby (≈ 0:45) – Člen 1
* Reaktívna vs. preventívna vs. prediktívna údržba.
* Úloha: z aktuálnych prevádzkových parametrov určiť **porucha / bez poruchy**
  (binárna klasifikácia stavu, nie odhad zostávajúcej životnosti).

### 3. Dataset AI4I 2020 (≈ 0:50) – Člen 1
* UCI ID 601, 10 000 vzoriek, **syntetické dáta** (simulované podľa pravidiel).
* Vstupy: Type (L/M/H), teplota vzduchu, procesná teplota, otáčky, krútiaci
  moment, opotrebenie nástroja. Cieľ: Machine failure.
* Odstránené: UDI, Product ID, TWF, HDF, PWF, OSF, RNF → prečo (data leakage).

### 4. Príprava dát a nerovnováha tried (≈ 1:10) – Člen 1
* Graf `class_distribution.png`: 9 661 (96,61 %) vs. 339 porúch (3,39 %).
* Model „vždy bez poruchy“: accuracy 96,6 %, recall 0 → accuracy je zavádzajúca.
* Stratifikované delenie 70/15/15 (51 porúch vo validácii aj teste).
* One-Hot pre Type, StandardScaler pre čísla – fit **iba na tréningu**.

### 5. Architektúra MLP (≈ 1:00) – Člen 1
* `nn.Module`: 8 → 32 → 16 → 1, ReLU, dropout 0,1, výstup = 1 logit,
  833 parametrov.
* `BCEWithLogitsLoss`, Adam (lr 1e-3), batch 128, `TensorDataset` + `DataLoader`,
  vlastná tréningová a validačná slučka, výber epochy podľa validačnej PR-AUC.

### 6. Nevážené vs. vážené učenie (≈ 0:55) – Člen 2
* MLP-A: bez váh. MLP-B: `pos_weight = 6763 / 237 ≈ 28,5`.
* Rovnaká architektúra, inicializácia, poradie dávok aj delenie dát.
* Graf `learning_curves.png`: strata tréning/validácia, žiadne výrazné preučenie.

### 7. Rozhodovací prah (≈ 0:55) – Člen 2
* Graf `threshold_analysis.png`: nižší prah → vyšší recall, viac falošných
  poplachov; vyšší prah → opak.
* Kritérium: max. F1 na validácii; prah sa pri teste nemení.
  Zvolené prahy: LogReg 0,25, MLP-A 0,55, MLP-B 0,97.

### 8. Výsledky a porovnanie s logistickou regresiou (≈ 1:10) – Člen 2
* Tabuľka (test, 51 porúch):

  | Model | P | R | F1 | PR-AUC | FN/FP |
  |---|---|---|---|---|---|
  | LogReg | 0,488 | 0,412 | 0,447 | 0,431 | 30/22 |
  | MLP-A | 0,857 | 0,706 | 0,774 | 0,828 | 15/6 |
  | MLP-B | 0,756 | 0,608 | 0,674 | 0,744 | 20/10 |

* Grafy `pr_curves.png`, `confusion_matrices.png`, `model_comparison.png`.
* Prečo MLP > LogReg: poruchy vznikajú z nelineárnych pravidiel
  (výkon = moment × otáčky, rozdiel teplôt a otáčky, opotrebenie × moment).

### 9. Vplyv vyvažovania tried (≈ 0:45) – Člen 2
* Pri prahu 0,5: MLP-B recall 0,902 (46/51), ale 110 falošných poplachov;
  MLP-A recall 0,765 (39/51), 7 falošných poplachov.
* Po výbere prahu podľa F1 výhoda zaniká (F1 0,674 vs. 0,774).
* Ide o jeden beh (seed 42) a test má iba 51 porúch, rozdiel medzi MLP-A a MLP-B
  môže byť pri inej inicializácii menší.

### 10. Analýza chýb (≈ 0:50) – Člen 2
* FN = prehliadnutá porucha (odstávka, škody, bezpečnosť) – spravidla závažnejšie.
  FP = zbytočná kontrola, strata dôvery v poplachy.
* Z 15 prehliadnutých porúch MLP-A je 6 typu TWF (náhodné opotrebenie
  200–240 min) – tie sa z ostatných veličín predpovedať nedajú.
* Príklady: HDF tesne pri 8,6 K / 1380 rpm (UDI 4779, 3830), PWF s výkonom
  9010–9047 W (UDI 443, 2880); FP UDI 4414 (7,8 K, ale 1398 rpm).

### 11. Záver a využitie (≈ 0:40) – Člen 2
* MLP výrazne lepší ako lineárny model; prah je kľúčový nástroj na voľbu
  kompromisu FN/FP; pos_weight samotný nestačí.
* Obmedzenie: syntetické dáta, 51 testovacích porúch → nutné overenie na reálnych dátach.
* Ďalej: nákladovo citlivý prah, krížová validácia, kalibrácia, iné modely.

### Ukážka funkčnosti (ak sa vyžaduje, ≈ 1 min)
Notebook `predictive_maintenance.ipynb` – spustiť bunky `[1]`–`[17]`
(asi 1 minúta), prechádzať časti A–G.

---

## Pravdepodobné otázky na obhajobu
* Prečo nie accuracy? Prečo PR-AUC a nie ROC-AUC? (nerovnováha, [12] v správe)
* Prečo nesmú byť TWF…RNF vstupmi? Čo je data leakage?
* Prečo sa scaler fituje iba na tréningových dátach?
* Čo presne robí `pos_weight` a ako sa vypočítal? Prečo sa prah MLP-B posunul k 0,97?
* Prečo výstup je logit a nie sigmoid? (numerická stabilita `BCEWithLogitsLoss`)
* Ako by ste zvolili prah, ak je FN 10× drahší ako FP?
* Je výsledok prenositeľný na reálny stroj? (nie bez overenia – syntetické dáta)
