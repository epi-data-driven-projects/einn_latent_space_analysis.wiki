# EINN – Implementációs diagramok és részletes fejlesztői dokumentáció

> [!IMPORTANT]
> **A TDK-dolgozathoz tartozó kód a `tdk-dolgozat` branch-en található.** A dolgozat eredményeinek reprodukálásakor ezt a branchet válaszd.

Ez az oldal a **Epidemiologically-Informed Neural Network (EINN)** egymodelles és többmodelles Python-implementációját dokumentálja. Nemcsak az osztályok neveit sorolja fel, hanem megadja a modellépítés menetét, a bemeneti és kimeneti tenzorok alakját, a négy tanítási fázis konkrét működését, a veszteségeket, a modellcímkék kezelését, az inferenciát és a kísérletek futtatását. Az ábrázoló osztályok belső metódusai nem részei ennek az oldalnak; azokat külön Colab-munkafüzet tárgyalhatja.

A dokumentációhoz **három, álló elrendezésű, vektoros (SVG) diagram** tartozik: az egymodelles rendszer áttekintése, a többmodelles osztálykapcsolatok és a többmodelles végrehajtási folyamat. Az SVG-ábrák veszteségmentesen nagyíthatók. A részletes implementációs leírás és a metódusjegyzék az ábráktól függetlenül is használható.

## Tartalom

1. [A diagramok jelölései és az ábrák](#1-a-diagramok-jelölései-és-az-ábrák)
2. [Repository-struktúra](#2-repository-struktúra)
3. [Architektúra és jelölések](#3-architektúra-és-jelölések)
4. [Adatgenerálás, skálázás, ablakolás](#4-adatgenerálás-skálázás-ablakolás)
5. [Az egymodelles EINN működése](#5-az-egymodelles-einn-működése)
6. [A többmodelles változat](#6-a-többmodelles-változat)
7. [Tanítási fázisok és veszteségek](#7-tanítási-fázisok-és-veszteségek)
8. [Inferencia, látens terek és kiértékelés](#8-inferencia-látens-terek-és-kiértékelés)
9. [Belépési pontok és kísérletek](#9-belépési-pontok-és-kísérletek)
10. [Adatstruktúrák és interfészek](#10-adatstruktúrák-és-interfészek)
11. [Implementálási útmutató és algoritmikus szerződések](#10a-implementálási-útmutató-és-algoritmikus-szerződések)
12. [Részletes osztály- és metódusreferencia](#11-részletes-osztály--és-metódusreferencia)
13. [Reprodukálhatóság és ismert korlátok](#12-reprodukálhatóság-ellenőrzések-és-ismert-korlátok)

---

## 1. A diagramok jelölései és az ábrák

Az alábbi három SVG-ábra a rendszer **magas szintű szerkezetét és futását** mutatja be.

**A nyilak jelentése az itt mellékelt három diagramon:**

- **Szaggatott nyíl (`A - - -> B`) a két osztályáttekintésen:** az `A` jelű kiinduló komponens **meghívja, használja vagy elindítja** a `B` jelű célkomponenst. Például a belépési pont a megfelelő kísérleti futtatóhoz vezet. A szaggatott nyíl **nem bizonyítja önmagában**, hogy `A` közvetlenül példányosítja `B`-t: egyes kapcsolatok függvényhívást, mások objektumhasználatot jelölnek.
- **Öröklődés (`A ───▷ B`) Pythonban:** `A` a leszármazott, `B` az ősosztály; például a `TimeModule` a `BaseNeuralNetwork` osztályból származik. A konkrét öröklődési viszonyokat az első két ábra **„Fő öröklődési kapcsolatok”** blokkja nevezi meg. Az onnan a modellépítő blokkhoz futó folytonos összekötő vonal **magyarázó csoportkapcsolat**, nem Python-öröklődés.
- **Szaggatott nyíl a harmadik, folyamatábrán:** az `A` lépést a `B` lépés követi, és az adat vagy a vezérlés ebben az irányban halad. Ez **nem osztálypéldányosítási** vagy öröklődési kapcsolat.

### 1.1. Egymodelles EINN – osztálykapcsolatok

Az ábra a parancssori belépési ponttól indulva összefoglalja a modellválasztást, a konfigurációkat, az adat-előkészítést, a modellépítést, a négyfázisú tanítást és az eredmények kiértékelését. A színezett blokkok **komponenscsoportokat**, nem feltétlenül egy-egy konkrét Python-osztályt jelentenek.

<img alt="02_egymodelles_osztalykapcsolatok_final" src="https://github.com/user-attachments/assets/704e0c93-9ce4-4c7f-a351-da47287d4eab" />

**1. ábra.** Az egymodelles EINN szerkezeti áttekintése. A `TimeModule`, `FeatureModule` és `OutputModule` a `BaseNeuralNetwork`-höz, az SIR/SIS/Röst ODE-modellek a `BaseODEModel`-hez tartozó öröklődési családot alkotják. A szaggatott élek a magas szintű használati/vezérlési útvonalat szemléltetik.

### 1.2. Többmodelles EINN – osztálykapcsolatok

A többmodelles változat külön konfigurációs és tanítási útvonalon működik. Az ábra kiemeli az **egy közös Feature- és Output-modul**, valamint a **modellspecifikus Time- és ODE-modulok** elkülönítését. A modellcímkék kezelése és az időpontonkénti SupCon-veszteség is ezen a tanítási útvonalon jelenik meg.

<img alt="03_tobbmodelles_osztalykapcsolatok_final" src="https://github.com/user-attachments/assets/6545292d-d01d-4d56-9563-4c692d531ce7" />

**2. ábra.** A többmodelles architektúra fő komponensei és vezérlési kapcsolatai. A konkrét öröklődéseket a diagram külön blokkban tünteti fel; a szaggatott élek a komponensek használatát vagy meghívását jelölik.

### 1.3. Többmodelles EINN – teljes kísérleti folyamat

Ez az ábra **nem osztálydiagram**, hanem a kísérlet egymást követő műveleteinek folyamatábrája. Megmutatja, hogyan jutunk el a modellpár kiválasztásától a szintetikus adatok generálásán, a modulok felépítésén és a négy tanítási fázison keresztül a látens reprezentációk elemzéséig és az eredmények mentéséig.

<img alt="07_multimodell_mag_final" src="https://github.com/user-attachments/assets/96b82612-45e5-4b31-8c97-144f567d62fd" />

**3. ábra.** A többmodelles futtatás hat fő lépése. Itt a szaggatott nyíl **végrehajtási és adatfolyam-irányt** jelöl, nem osztályöröklődést.

---

## 2. Repository-struktúra

```text
.
├── einn/                             # Egymodelles EINN
│   ├── analysis/                    # Mentett egymodelles kísérletek betöltése
│   │   └── saved_single_loader.py
│   ├── config/                      # EINNModelConfig, EINNTrainConfig
│   ├── data/                        # Generálás, skálázás, dataset, expanding window
│   ├── inference/                   # Predikció, értékelés, checkpoint-mentés
│   ├── loss/                        # EINNLoss
│   ├── model/
│   │   ├── interface/              # Dataclass-alapú adatátadási típusok
│   │   ├── base_neural_network.py
│   │   ├── time_module.py
│   │   ├── feature_module_encoder.py
│   │   ├── feature_module_decoder.py
│   │   ├── feature_module.py
│   │   ├── output_module.py
│   │   └── einn_builder.py
│   ├── ode/                         # BaseODEModel, SIR/SIS/SEIR/SEIRM/Röst
│   ├── training/
│   │   ├── phase_optimizers/        # Négy külön fázisoptimalizáló
│   │   ├── base_phase_optimizer.py
│   │   ├── early_stopping.py
│   │   ├── einn_forward_engine.py
│   │   └── einn_trainer.py
│   ├── utils/                       # Reprodukálhatósági segédek
│   └── visualization/              # Ábraosztályok; külön dokumentálandók
├── einn_multimodel/                 # Többmodelles, címkefüggő EINN
│   ├── config/
│   ├── data/                        # Címkézés, balanced sampler, expanding window
│   ├── inference/                   # FeatureOnlyEvaluator, kiértékelés
│   ├── loss/                        # Kompozit veszteség, SupConLoss
│   ├── model/
│   │   ├── interface/
│   │   ├── model_labels.py
│   │   ├── feature_module_encoder.py
│   │   ├── feature_module.py
│   │   └── einn_builder.py
│   ├── ode/                         # Speciális SIS és SIR/SEIR-kompatibilis SIR
│   ├── training/                    # Külön forward engine, trainer, 4 optimalizáló
│   └── visualization/              # Többmodelles ábraosztály
├── experiments/
│   ├── single_model_experiment.py
│   ├── dual_inference_experiment.py
│   └── multi_model_experiment.py
├── entry_points/
│   ├── run_experiment.py            # Kiválasztás + tanítás + mentés + rajzolás
│   └── plot_saved.py                # Mentett tömbök + újrarajzolás
├── einn_runner.py                  # Egymodelles koordináló osztály
├── tests/                          # Refaktorálási szerkezeti tesztek
└── reference/                      # Eredeti egybefűzött forrás (archívumban)
```

## 3. Architektúra és jelölések

### 3.1. A három neurális modul

| Modul | Bemenet | Kimenet | Fő feladat |
|---|---|---|---|
| **Time Module** `TimeModule` | Időkoordináta `t` | $e_t^T \in \mathbb{R}^{d_e}$ | Időalapú látens reprezentáció Fourier-feature bővítéssel és MLP-vel |
| **Feature Module** `FeatureModule` | Megfigyelt `X`, `mask`, lekérdezett `t`; multimodellben modellcímke is | $e_t^F \in \mathbb{R}^{d_e}$ | Zajos történeti információból időfüggő beágyazás |
| **Output Module** `OutputModule` | $e_t^T$ vagy $e_t^F$ | $\widehat{s}_t \in \mathbb{R}^{d_s}$ | Megosztott látens–kompartment leképezés |

A két útvonal:

```text
t ──> TimeModule ──> e_t^T ──> OutputModule ──> ŝ_t^T
(X_observed, mask, t[, label]) ──> FeatureModule ──> e_t^F
                                              └──> OutputModule ──> ŝ_t^F
```

A Feature útvonal **nem** ugyanaz, mint a Time útvonal: a Feature modul a rendelkezésre álló múltbeli bemenettől függ. Inferenciánál a neurális előrejelzést a Feature és az Output modul állítja elő; a mechanisztikus ODE-modul a tanítás fizikai feltételeit szolgálja ki, nem végez minden predikcióhoz külön numerikus járványszimulációt.

### 3.2. Jelölések, tensorok és maszkolás

| Jel | Jelentés | Jellemző alak |
|---|---|---|
| `x` | 4 szintetikus kovariáns és a zajos célváltozó | `[B, T, 5]` |
| `y` | Zajmentes, tanítási célként szolgáló célgörbe | `[B, T, 1]` |
| `t` | Fizikai időpontok, a hálózatban normalizálva | `[B, T, 1]` |
| `aux_targets` | Numerikus ODE-megoldás összes állapota | `[B, T, d_s]` |
| `mask` | Megfigyeltségi maszk | `[B, T]` |
| `e_t^T`, `e_t^F` | Időfüggő látens reprezentációk | `[B, T, d_e]` |
| `s_t`, `s_t_F` | Becsült kompartmentállapotok | `[B, T, d_s]` |
| `ds_dt_*` | Autograd- vagy ODE-alapú deriváltak | `[B, T, d_s]` |
| `params` | Mechanisztikus paraméterek, kísérlettől függően | tenzor vagy modellenkénti szótár |

**Maszkkonvenció:** `0 = megfigyelt`, `1 = kitöltött/hiányzó`. A bemeneti `x` a megfigyelt prefix után nullákkal kitöltött, de a referencia `y` és `aux_targets` a teljes szimulált időhorizonthoz rendelkezésre áll. Az expanding window ezért a **bemeneti információ korlátozását**, nem pedig feltétlenül a felügyelt loss időhorizontjának levágását jelenti.

### 3.3. Fizikai állapotok

| Kísérleti modell | `d_s` | Megfigyelt célindex | Megjegyzés |
|---|---:|---:|---|
| Egymodelles SIR | 3 | 1 | `I` |
| Egymodelles SIS | 2 | 1 | `I`; **nem** a multimodelles 3D dummy-állapotos változat |
| Egymodelles SEIRM | 5 | 2 | `I`, implementált ODE, de nem része az alapértelmezett CLI-választéknak |
| Egymodelles Röst | 18 | 15 | Kumulatív fertőzési számláló |
| Többmodelles SIR–SIS | 3 | 1 | A többmodelles SIS kiegészített, fix dummy `R` állapottal |
| Többmodelles SIR–SEIR | 4 | 2 | A SIR a közös `[S,E,I,R]` elrendezésben fut |

A Röst-változat az alkalmazott **18 állapotú egyszerűsített rendszer**, nem az eredeti publikáció teljes, korcsoportokra bontott rendszere.

## 4. Adatgenerálás, skálázás, ablakolás

### 4.1. Szintetikus referenciák

A `SyntheticDataGenerator.generate_trajectory()` a kiválasztott `BaseODEModel`-t numerikusan integrálja (`torchdiffeq.odeint`). Az archívumban a megoldó **fix lépésközű RK4**, `step_size=1.0`, és `torch.float32` numerikát használ; az esetleges későbbi szerveroldali adaptív integrátorcsere nem része ennek a forráspéldánynak.

A célgörbére relatív Gauss-zaj kerül: a zaj szórása a célgörbe maximumával skálázódik, a negatív zajos megfigyeléseket a generátor nullára vágja. Az `x_raw` utolsó oszlopa ez a **zajos** megfigyelés, míg a `y_raw` a **zajmentes** célgörbe. Az `aux_targets` a teljes, zajmentes mechanisztikus állapottrajektóriából származik.

A négy további jellemző (`mobility`, `temperature`, `testing`, `stringency`) előállításakor a generátor a normalizált célgörbével kontrollált korrelációjú, arra ortogonális komponensekből és külön zajból képez kovariánsokat:

```text
x_i = rho_i * standardized(y)
    + sqrt(1-rho_i^2) * orthogonal_component_i
    + Gaussian_noise_i
```

A kiegészítő zaj miatt a mért Pearson-korreláció nem feltétlenül azonos a célzott `rho_i` értékkel.

### 4.2. A betöltő és a skálázó felelőssége

1. **`EINNInputLoader.prepare_training_data`**: egymodelles paraméterek és korrelációk mintavétele, szintetikus trajektóriák létrehozása/betöltése a cache-ből, skálázás és `ExpandingWindowLoader` összeállítása.
2. **`MultiModelInputLoader.prepare_training_data`**: modellenkénti adatgenerálás, `true_model_label` és `assumed_model_label`, külön train/test skálázási szabály és opcionális minden feltételezett modellpárral történő párosítás.
3. **`DataPreprocessor.fit_transform`**: a nyers `x`, `y` és `aux` tanítóadatokhoz külön skálázási paraméterek illesztése; `DataScalingStats` létrehozása. **A teszthalmaz nem használható új skálázó illesztéséhez.**
4. **`ExpandingWindowLoader`**: egy valódi görbéből több olyan mintát hoz létre, amely eltérő hosszú múltat fed fel ugyanarról a teljes időhorizontról.
5. **`ModelBalancedBatchSampler`**: a többmodelles batch-ek összetételét a modellcímkék szerint kiegyensúlyozza, hogy a kontrastív feladatban legyenek pozitív és negatív párok.

Az `EINNDataset` általános PyTorch dataset-alap, míg az `ExpandingWindowLoader` az itt használt prefix-alapú speciális adathalmaz. Az `ODESolutionGenerator` szintén megtalálható, de **az aktuális egymodelles szintetikus adatutat nem ez tölti fel**: ott az auxiliary referencia a generált valódi ODE-állapotokból származik.

## 5. Az egymodelles EINN működése

1. Az `experiments/single_model_experiment.py` kiválasztja a mechanisztikus modellt, a `d_e` dimenziót, a paramétertartományokat, a célindexet és a tanítási beállításokat.
2. Az `EINNInputLoader` generálja vagy cache-ből betölti a tanítótrajektóriákat. A tanító adatokhoz illeszkednek a skálázók.
3. Az `EINNBuilder.build_einn` létrehozza a `TimeModule`, `FeatureModule`, `OutputModule` és a kiválasztott ODE-modell objektumait, majd `EINNModels` dataclassbe foglalja őket.
4. Az `EINNTrainer` előállítja a `EINNForwardEngine`, az `EINNLoss` és a négy külön optimalizáló példányát, majd a konfigurációban megadott ismétlésekkel tanít.
5. Az `EINNEvaluator` a megtanult modellen külön megfigyelési prefixekkel értékeli a predikciót és a reprezentációkat.
6. A kísérleti réteg menti a paramétereket, a modellállapotokat, az ablakonkénti kimeneteket és a PCA/prokrusztészi elemzéshez szükséges tömböket. Az ábraosztály csak ezután jelenít meg eredményeket.

### Neurális modulok részletesebben

**`TimeModule`** — A normalizált időponthoz rögzített Fourier-feature leképezést alkalmaz (`apply_fourier_mapping`), majd MLP-vel `d_e` dimenziós vektort képez. Az időbeli görbéjét PyTorch autograd segítségével differenciáljuk.

**`FeatureModuleEncoder`** — A bemeneti `x` megfigyelt részét GRU-val és attention-alapú összegzéssel dolgozza fel. A paddingot a maszk jelöli. Az eredmény a dekóderhez átadott kontextusreprezentáció.

**`FeatureModuleDecoder`** — A kapott kontextus és a lekérdezett időpontok alapján időfüggő beágyazási sorozatot állít elő. A lekérdezési horizont nem kötődik ahhoz, hogy hány napnyi bemenet volt megfigyelhető.

**`FeatureModule`** — A két komponenst összekapcsoló interfész: `forward(x, t, mask)`.

**`OutputModule`** — Ugyanazt a látens–állapot leképezést használja a Time és a Feature ághoz, ami lehetővé teszi a rekonstrukciók és beágyazások célfüggvényeken keresztüli összehangolását.

**`BaseODEModel` és leszármazottai** — A rekeszegyenletek jobb oldalát és a korlátozott fizikai paramétereket szolgáltatják. Az `init_params` kalibrál, a `get_scaled_params` korlátozza az optimalizált paramétereket, a `get_derivatives` pedig `ODESolution` objektumot ad vissza.

## 6. A többmodelles változat

A `einn_multimodel` nem egyszerűen egy második konfiguráció, hanem **külön `EINNBuilder`/`EINNTrainer`/`EINNLoss`/`EINNForwardEngine` implementáció**, saját interfészekkel és feltételrendszerrel.

### 6.1. Közös és modellspecifikus komponensek

- **Modellspecifikus:** külön `TimeModule` és külön `BaseODEModel` leszármazott minden vizsgált epidemiológiai modellhez. Ezeket `nn.ModuleDict` tárolja a modellnevek alapján.
- **Közös:** egyetlen `FeatureModule` és egyetlen `OutputModule` szolgálja ki a modellpárt.
- **Közös címkézés:** a `validate_model_registry()` a kiválasztott két modellhez **lokális, folytonos** azonosítókat rendel. SIR–SEIR esetén például `SIR=0`, `SEIR=1`.
- **Állapotkompatibilitás:** a SIR–SIS pár `d_s=3` és `target_idx=1`; a SIR–SEIR pár `d_s=4` és `target_idx=2`. Ennek kezelésére speciális `SISModel`, illetve `SIRSEIRCompatibleModel` osztályok is vannak.

### 6.2. Modellcímke kondicionálás

A többmodelles `FeatureModuleEncoder` az `nn.Embedding` által előállított címkevektort **két ponton** használja: a GRU-kimenethez kapcsolva az attention előtt, majd ismét az attention feldolgozását követően. Ezt a `condition_sequence()` vezérli.

A konfiguráció `condition_feature_on_true_label` kapcsolója szabályozza, hogy a két modell eltérő tanult címketokent kap-e. Ha kikapcsoljuk, az encoder mindkét osztályhoz azonos tokent kap, de a Time/ODE-útválasztás és a SupCon továbbra is megkapja a valódi címkéket: ez ezért **nem teljesen címkevak rendszer**.

A jelenlegi kétmodelles `FeatureModule.forward()` a `true_model_label` és `assumed_model_label` együttes jelenlétekor **elutasítja az egymásnak ellentmondó címkéket**. A fő kísérleti útvonal `pair_with_all_assumptions=False` módja tehát nem a téves mechanisztikus feltételezésekre való robusztusságot teszteli.

### 6.3. Supervised Contrastive Loss

A többmodelles változat **nem** alkalmaz CLIP-szerű külön projection headet, reprezentáció-poolingot vagy külön osztályozófejet a felhasznált kódban. A veszteség a **teljes, időfüggő Feature-beágyazáson** működik (`[B, T, d_e]`), az adott `t` időpontban érvényes, nem kitöltött minták között. A pozitív párok azonos modellcímkéjűek, a negatív párok eltérő címkéjűek; az eredmény a `SupConLoss` és az `EINNLoss` közreműködésével kerül a harmadik fázis célfüggvényébe.

A `ModelBalancedBatchSampler` ezért nem csupán teljesítményoptimalizálás: a minták osztályeloszlását is szabályozza, amely befolyásolja, hogy a kontrastív összehasonlításhoz hány pozitív/negatív pár áll rendelkezésre.

## 7. Tanítási fázisok és veszteségek

### 7.1. Vezérlés

Az `EINNTrainer.train()` a fázisoptimalizálókat sorban hívja. Az egymodelles archívumban az 1. és 2. fázis **párosan váltakozik** azonos `reps['phase_1']` ismétlésszám mellett; ezt a 3. és 4. fázis ismétlései követik. Egy `epoch` tehát nem feltétlenül egyetlen adatfeldolgozási menetet jelent. A fázisonkénti Adam-optimalizálók saját állapotot tartanak fenn.

| Fázis | Optimalizáló | Cél és működés |
|---|---|---|
| 1 | `Phase1Optimizer` | Time-ág és Output-modul kezdeti illesztése; az auxiliary és kezdetifeltétel-veszteség jelentősége |
| 2 | `Phase2Optimizer` | Time-ág és fizikai ODE-deriváltak összehangolása; mechanisztikus paraméterek kezelése |
| 3 | `Phase3Optimizer` | Feature-ág bevonása, Time–Feature összehangolás, többmodelles esetben SupCon |
| 4 | `Phase4Optimizer` | Meghatározott modulok lefagyasztása, Output/ODE-finomszabályozás és Feature-ODE deriváltfeltételek |

A pontos `requires_grad`-kapcsolásokat a négy `prepare_network_states()` metódus, az optimalizált paramétercsoportokat az `_init_optimizer()` metódus határozza meg. A `BasePhaseOptimizer.step()` végzi a forward–loss–backward–optimizer step műveletsort. A `apply_grad_clip()` meghívása az archivált implementációban ki van kommentelve. Az `EarlyStopping` az aktuális trainerben az utolsó fázis Feature-rekonstrukciós veszteségét figyeli, ha az elérhető.

### 7.2. Differenciálás és a „gradient trick”

Az `EINNForwardEngine` felel a Time és Feature útvonal végrehajtásáért, illetve a következő deriváltak előállításáért:

- **Time neurális derivált:** `∂ŝ^T/∂t`, autograd segítségével, a skálázott időből fizikai idő szerinti deriválttá alakítva.
- **Mechanisztikus derivált:** az adott ODE jobb oldala a visszaskálázott becsült állapotokon; a veszteséghez szükség szerint normalizált állapottérre visszavezetve.
- **Feature gradient trick:** a kód a közös Output modul beágyazás szerinti Jacobi-mátrixát a **Time-beágyazás időderiváltjával** szorozza (`∂ŝ^F/∂e^F · ∂e^T/∂t`). Ez közelítés, nem általában ugyanaz, mint a Feature-útvonal közvetlen `∂ŝ^F/∂t` deriváltja.

A `NetworkOutputs` fogja össze az állapotokat, beágyazásokat és a ténylegesen kiszámított deriváltakat; a veszteségfüggvény csak az adott fázisban rendelkezésre álló mezőket használja.

### 7.3. A veszteségtagok

| Konfigurációs kulcs | Jelentés |
|---|---|
| `data_T`, `data_F` | A Time, illetve Feature által előállított célváltozó MSE-je |
| `aux` | Teljes kompartmentállapotok illesztése a szintetikus referencia-ODE pályához |
| `ode_T`, `ode_F` | Neurális és analitikus ODE-derivált eltérése |
| `ode_future_T`, `ode_future_F` | Az eredeti bemeneti horizonton túli időpontokra vonatkozó deriválteltérés, amennyiben a forward útvonal valóban előállít ilyen időpontokat |
| `mono` | Rekeszállapotok előírt monotonitásának büntetése |
| `param` | Időbeli mechanisztikus paraméterváltozások simasági büntetése |
| `kd_target`, `kd_emb` | Time–Feature kimeneti és látens reprezentációs tudásátadás |
| `ic`, `ic_F` | Time-, illetve Feature-ág kezdeti állapotának eltérése az ismert `s(0)`-tól |
| `supcon` | Időpontonkénti címkefelügyelt kontrasztív veszteség (multimodell) |

A kulcsok **súlyok**, nem önálló osztályok; az aktív tagokat az `EINNLoss.forward()` az aktuális `PhaseContext` alapján választja ki. A pontos súlyok az egyes `experiments/*.py` fájlokból érkeznek; a config-dataclass alapértelmezéseit egy futtatás felülírhatja.

**Implementációs részlet:** a monotonitási függvényben a pozitív szabálysértés esetén a `(val * relu(val)).square()` kifejezés szerepel, amely a pozitív részen negyedik hatványú büntetés, nem a szokásos `relu(val)^2`. A dokumentáció ennek megfelelően a tényleges kódot írja le, nem egy feltételezett ideális változatot.

## 8. Inferencia, látens terek és kiértékelés

### 8.1. Predikció

A `InferenceEngine.predict_future()` a megfigyelt `historical_x` és `historical_x_mask` alapján, tetszőleges `future_t` lekérdezési időpontokra használja a Feature modult, majd a közös Output modullal alakítja a látens reprezentációt állapotbecsléssé. Az egymodelles `EINNEvaluator.evaluate()` ezen túlmenően visszaskáláz, összehasonlítja a becslést a zajmentes referenciával, és kinyeri az időbeli beágyazásokat.

A többmodelles inferenciában az `InferenceEngine.predict_future()` modellcímkéket is vár. Az `FeatureOnlyEvaluator` a tesztadatokon végzi az ablakonkénti elemzést és mentést, a `EINNEvaluator.evaluate_embedding_separation()` pedig különböző geometriai / szomszédsági elkülönülési mutatókat számít.

### 8.2. PCA és összehasonlíthatóság

- **Egymodelles 4×4:** a négy megfigyelési ablak Feature-beágyazásait összefűzzük, és egyetlen **közös kétdimenziós PCA-bázist** illesztünk az ábrázoláshoz. Ablakonként a teljes görbe vetül ugyanabba a koordinátarendszerbe. Az ablakonkénti saját PCA **magyarázott varianciához és `d95`/`d99`-hez** használható, nem négy egymástól független tengelyrendszer összerajzolásához.
- **Dual inference:** a két SIR-paraméterezés összes vizsgált ablakát közös adathalmazon is illesztjük. A teljes 4×4 jelentésben közös, A-ra illesztett és B-re illesztett PCA-bázisok is szerepelnek; minden választott bázisban **mindkét** trajektóriát ugyanazzal a transzformációval vetítjük.
- **Többmodell:** a közös teszt-látens térhez az összehasonlított tesztpályákon egyetlen közös PCA állítja elő a rajzolt koordinátákat; ezt a metódust a `FeatureOnlyEvaluator.fit_shared_pca_for_phase_results()` is használja.

Két **külön betanított hálózat** látens bázisai nem szükségszerűen azonosak; ezért független PCA-ábráik közvetlen ponttávolsága önmagában nem értelmezhető. Az időpontok közötti koszinuszhasonlóság, a Procrustes-illesztés, a PCA-explained variance és a Hausdorff-távolság különféle, eltérő tulajdonságokat mérnek. Egyetlen mérőszám sem bizonyítja önmagában az epidemiológiai modell helyességét.

### 8.3. Kimenetek

A `TrainingPostProcessor` felel a betanított hálózati súlyok (`state_dict`), a skálázási statisztikák és a tanítási metrikák mentéséért. Az `experiments/` és az evaluátorok ezen túlmenően NPZ/CSV fájlokba mentik az időbeli predikciókat, beágyazásokat, közös PCA-koordinátákat és a diagnosztikai eredményeket.

A `entry_points/plot_saved.py` ezeket olvassa be. Ez **nem** egy checkpoint-inferencia program: a puszta `.pth` fájl nem elegendő hozzá; szükségesek a kísérlethez mentett numerikus tömbök is.

## 9. Belépési pontok és kísérletek

### 9.1. Teljes futtatás

```bash
# Az összes eset (6 egymodelles + 1 dual + 4 többmodelles)
python -m entry_points.run_experiment --experiment all --device cuda:1

# Kiválasztás tanítás nélkül
python -m entry_points.run_experiment --experiment all --dry-run

# Egymodelles SIR/SIS/Röst, mindkét látens dimenzió
python -m entry_points.run_experiment --experiment single --model all --dim all --device cuda:1

# Dual inference: SIR, a kódban rögzített d_e=20
python -m entry_points.run_experiment --experiment dual --device cuda:1

# SIR–SIS és SIR–SEIR, d_e=5 és d_e=20
python -m entry_points.run_experiment --experiment multi --pair all --dim all --device cuda:1
```

A `run_experiment.py` metódusai: `parse_arguments()` parancssori beállítások, `selections()` a kiválasztott konfigurációk listája, `run_selected_experiment()` egy tényleges kísérlet meghívása, `main()` pedig az összes kiválasztott eset vezérlése.

A `experiments/single_model_experiment.py` fő függvénye `run_generalization_experiment(model_name, embedding_dim)`. A `dual_inference_experiment.py` a `run_sir_dual_inference_experiment()` függvényt, a `multi_model_experiment.py` pedig a `run_experiment()` függvényt adja.

### 9.2. Ábrák újrarajzolása mentett adatokból

```bash
python -m entry_points.plot_saved --experiment single --model all --dim all
python -m entry_points.plot_saved --experiment dual
python -m entry_points.plot_saved --experiment multi --pair all --dim all
```

A `plot_saved.py` a `redraw_single()`, `redraw_dual()`, illetve `redraw_multi()` függvényekkel delegál a külön `visualization` osztályokhoz; a `parse_arguments()` és `main()` csak a fájl- és esetkiválasztást végzi. A teljes ábraosztályok (`SingleModelFourByFourPlotter`, `SingleGeneralizationPlotter`, `DualInferencePlotter`, `MultiModelPlotter`) metódusait itt nem tárgyaljuk.

### 9.3. A kísérletek alapbeállításai (archívum)

| Kísérlet | Modellválaszték | Tanító adatok | Teszt adatok | Idősor | `d_e` | Epoch |
|---|---|---:|---:|---:|---|---:|
| Egymodelles | SIR, SIS, Röst | 100 trajektória/modell | külön szintetikus tesztgörbe | 200 | 5 vagy 20 | 5 |
| Dual inference | SIR, két paraméterezés | 100 | két külön paraméterezett tesztgörbe | 100 | 20 | kísérletkonfiguráció szerint |
| Többmodelles | SIR–SIS, SIR–SEIR | 100 / modell | 20 / modell | 200 | 5 vagy 20 | 5 |

Az egymodelles és többmodelles ábrákban a megfigyelési prefixek `(10, 18, 40, 80)`. Az egymodelles zajszint SIR/SIS esetében `0.01`, Röst esetében `0.0005`; a többmodelles kísérletben `0.01`.

**Fontos:** ezek az átadott archívum konfigurációi; nem a később saját kezűleg módosított szerveroldali fájlok lekérdezése. Például a Röst-modell 14 paraméterének egyenkénti `(0,1)` mintavételezését a szerveren később külön tesztelted, de az archivált `single_model_experiment.py` még különböző, korlátozott Röst-tartományokat tartalmaz.

## 10. Adatstruktúrák és interfészek

A dataclassok között fontos különbség van a **tanítási állapot**, a **modellek referenciái** és a **numerikus eredmények** között.

### 10.1. Egymodelles dataclassok

| Adatstruktúra | Modul | Fontos mezők és jelentés |
|---|---|---|
| `EINNModelConfig` | `einn.config.einn_model_config` | `d_x`, `d_e`, `d_s`, `d_p`; Fourier mapping, GRU, dropout konfiguráció |
| `EINNTrainConfig` | `einn.config.einn_train_config` | `learning_rate`, `future_steps`, `reps`, `early_stopping_*`, `device`, `loss_weights` |
| `DataScalingStats` | `einn.data.data_scaling_stats` | `aux_mean`, `aux_std`, `t_min`, `t_max`, `initial_states` |
| `EINNModels` | `einn.model.interface.einn_models` | `time_module`, `feature_module`, `output_module`, `ode_model` |
| `PhaseContext` | `einn.model.interface.phase_context` | `phase_num`, `epoch`, `x`, `y`, `t`, `aux_targets`, `models`, `mask` |
| `NetworkOutputs` | `einn.model.interface.network_outputs` | `s_t`, `s_t_F`, `e_t`, `e_t_F`, jelen/jövő Time és Feature deriváltak, `params` |
| `ODESolution` | `einn.model.interface.ode_solution` | `ds_dt`, `params`, opcionális `t` |
| `TrainingMetrics` | `einn.model.interface.training_metrics` | `epoch`, `phase`, `rep`, `total_loss`, `loss_components` |
| `Experiment` | `einn.model.interface.saved_experiment` | Mentett single-model jelentés: időablakok, predikciók, beágyazások, PCA, koszinusz, Procrustes, MSE, `d95`/`d99` |

A `NetworkOutputs` mezői **nem mind töltődnek fel minden fázisban**: a Forward Engine a fázis logikája szerint számolja őket. A `DataScalingStats.initial_states` a kezdeti feltétel veszteségének alapja, nem az ODE-szimulációból automatikusan újramintavételezett tenzor.

### 10.2. Többmodelles dataclassok

| Adatstruktúra | Modul | Fő eltérés |
|---|---|---|
| `EINNModelConfig` | `einn_multimodel.config.einn_model_config` | `num_models`, `model_label_dim`, `normalize_feature_embeddings`, `condition_feature_on_true_label` |
| `EINNTrainConfig` | `einn_multimodel.config.einn_train_config` | `supcon_temperature`, `mask_mismatched_losses`, `supcon` loss-súly |
| `EINNModels` | `einn_multimodel.model.interface.einn_models` | `time_modules` és `ode_models` név szerinti `ModuleDict`; közös `feature_module`, `output_module`; `model_to_id` |
| `PhaseContext` | `einn_multimodel.model.interface.phase_context` | plusz `true_model_label`, `assumed_model_label`, `is_mismatch` |
| `NetworkOutputs` | `einn_multimodel.model.interface.network_outputs` | külön példány, többmodelles `params` szótárral |
| `FeatureModuleOutputs` | `einn_multimodel.model.interface.feature_module_outputs` | `embeddings: [B,T,d_e]`, `selected_model_label: [B]` |

Az `EINNModels.time_module` és `.ode_model` kompatibilitási property a többmodelles konténerben **csak egymodelles használatra** érhető el: két modell esetén nem értelmezhető egyetlen Time/ODE-modul kiválasztása, ezért kivételt dob.

---

## 10A. Implementálási útmutató és algoritmikus szerződések

Az előző részek az egyes osztályokat és feladataikat ismertetik. Ez a fejezet azok **egymáshoz kapcsolásának reprodukálható sorrendjét** írja le. Az alábbi álkód a forrásból következő vezérlési és tenzorszerződéseket követi; magyarázó jellegű, nem egy új API-t vezet be. Az implementáláshoz az utána következő, tényleges metódusneveket tartalmazó osztályjegyzék szolgál referenciaként.

### 10A.1. A rétegek közötti szerződés

Az egyes rétegek feladata szándékosan elkülönül:

| Réteg | Mit kap? | Mit ad vissza? | Mit **nem** végez? |
|---|---|---|---|
| Szintetikus generátor | ODE-modell, kezdeti állapot, fizikai paraméterek | Tiszta teljes állapotpálya, zajos céljel, négy kovariáns | Nem tanít neurális hálót |
| Betöltő és skálázó | Egyedi teljes trajektóriák, paraméter- és korrelációtartományok | Normalizált, ablakolt dataset és skálázási statisztikák | Nem végzi az inferenciát |
| `EINNBuilder` | Modell- és tanítási konfiguráció, ODE-paraméter-inicializálás | `EINNModels` modelleket tartalmazó konténer | Nem optimalizál |
| `EINNForwardEngine` | `PhaseContext`, modulok, skálázók | `NetworkOutputs`: állapotok, beágyazások, deriváltak | Nem módosítja az optimizer állapotát |
| `EINNLoss` | `PhaseContext`, `NetworkOutputs` | Súlyozott skalár loss és komponensenkénti naplóértékek | Nem futtat `optimizer.step()`-et |
| Fázisoptimalizáló | Modellek, engine, loss, konfiguráció | Egy optimalizációs lépés eredménye | Nem szervezi az egész kísérletet |
| `EINNTrainer` | Dataset, modellek, tanítási konfiguráció | `TrainingMetrics` sorozat | Nem készít tudományos ábrát |
| Inferencia / evaluátor | Betanított háló, tesztprefixek, időpontok | Predikciók, beágyazások, mutatók | Nem tanít újra |
| Belépési pont / kísérlet | Modell- és dimenzióválasztás | Mentett adatok, checkpointok és megjelenítés | Nem definiálja a neurális hálózati rétegeket |

Ez a felosztás biztosítja, hogy az adatszintézis, a differenciálás, a veszteségszámítás és a kiértékelés külön-külön is tesztelhető legyen.

### 10A.2. A szintetikus adatok előállítása lépésről lépésre

**1. Mechanisztikus modell.** A megfelelő `BaseODEModel`-leszármazott implementálja a rekeszegyenletek jobb oldalát. A szintetikus adatoknál `true_params` rögzített értékeivel oldjuk meg a kezdetiérték-problémát. Az archivált `SyntheticDataGenerator.generate_trajectory()` a `torchdiffeq.odeint` függvényt, `rk4` módszert, `step_size=1.0` beállítást és `float32` tenzorokat használja; a napi kiértékelési rács `t = 0, 1, ..., T-1`. Ez a **rögzített belső lépésköz** érzékeny lehet a Röst-modell nagyon széles paramétertartományaira. Más integrátor választása külön kísérleti változtatás, nem észrevétlen refaktor.

**2. Célváltozó.** A generált `states` alakja `[T,d_s]`. A `target_idx` rekesz egyetlen oszlopát választjuk ki: `pure_y = states[:,target_idx:target_idx+1]`, alakja `[T,1]`. A többállapotos referencia (`true_latent_states`) a teljes, **zajmentes** ODE-megoldás.

**3. Mérési zaj.** A céljelhez független Gauss-zajt adunk, amelynek szórása a céljel csúcsértékével arányos:

$$
\sigma_y = \sigma_{\mathrm{rel}}\max(\max_t y_t,0)\quad
\text{(nulla csúcs esetén a kódban a szorzótényező 1)},
\qquad
\widetilde y_t = \max(0,y_t+\varepsilon_t),\quad
\varepsilon_t\sim\mathcal N(0,\sigma_y^2).
$$

A `noise_std` ezért **relatív skálatényező**. A tanítócél `y_raw` továbbra is a zajmentes `pure_y`; az `x_raw` ötödik oszlopa a zajos jel.

**4. Külső kovariánsok.** A generátor négy jellemzőt hoz létre `mobility`, `temperature`, `testing`, `stringency` sorrendben. Az előírt korrelációs együtthatóhoz a célváltozó standardizált vektorát és egy hozzá Gram–Schmidt-eljárással ortogonálissá tett segédkomponenst használ:

$$
x_i=\rho_i y_{\mathrm{norm}}+\sqrt{1-\rho_i^2}\,u_i+\varepsilon_i,
\qquad \varepsilon_i\sim\mathcal N(0,0.05^2).
$$

A hozzáadott zaj miatt a tényleges Pearson-korreláció kis mértékben eltérhet a megadott `rho_i`-től. A végső `x_raw` oszlopsorrendje rögzített: `[mobility, temperature, testing, stringency, noisy_y]`.

**5. Trajektóriahalmaz és skálázás.** Az `EINNInputLoader` a kiválasztott modell paramétereit és a négy `rho` értéket mintavételezi. Minden teljes trajektóriát ugyanabba a tanítókollekcióba helyez, majd az egymás alá fűzött **tanítómintákon** illeszti az `x_scaler`, `y_scaler` és `aux_scaler` objektumokat. A `DataPreprocessor` a target rekesz auxiliáris oszlopát a zajmentes `y_raw`-val egyezteti; eltárolja az `aux_mean`, `aux_std`, `t_min=0` és `t_max=T-1` értékeket. A tesztadatot **ugyanazzal a tanítón illesztett skálázással** kell transzformálni.

**6. Expanding window.** A teljes hossz `T`, de egy minta csak `w` napnyi `X` értéket mutat. Legyen `w ∈ range(min_days,T+1,step)`:

```python
x_padded = zeros([T, d_x])
x_padded[:w] = x_scaled[:w]
mask = ones([T])      # 1 = padding
mask[:w] = 0          # 0 = observed
sample = {
    "X": x_padded,           # [T, d_x]
    "mask": mask,            # [T]
    "y": y_scaled,           # [T, 1], full horizon
    "t": t_original,         # [T, 1], unscaled days
    "aux_targets": aux_scaled  # [T, d_s], full horizon
}
```

A `DataLoader` által előállított batch mindegyik dimenziójához hozzáadódik egy `B` tengely. Lényeges, hogy az `X` prefixet maszkoljuk, **nem** a felügyelt célgörbét: a `data_T`, `data_F`, `aux` MSE a teljes `[B,T,...]` referencia alapján számolódik.

**Röst-specifikus különbség:** az archivált `EINNInputLoader` 18 rekeszes modellnél a generáláskor `S(0)=0.99`, `Ip(0)=0.01` kezdeti állapotot állít össze. Ezt külön ellenőrizni kell a `DataScalingStats.initial_states`-hez átadott konfigurációval, mert eltérés esetén az IC-veszteség nem ugyanarra az állapotra vonatkozna.

### 10A.3. Neurális architektúra reprodukálása

**Time Module.** `TimeModule.apply_fourier_mapping()` a normalizált skaláridőt egy rögzített, seedelt Gauss-mátrix segítségével Fourier-jellemzőkké alakítja:

$$
\Gamma(t)=[\sin(2\pi t B^\top),\cos(2\pi t B^\top)].
$$

A `b_gauss` a PyTorch-modul nem tanulható bufferje. A `mapping_size=m` esetén a Fourier-vektor `2m` dimenziós. Három egymást követő rejtett `Linear(2m,2m)+Tanh`, majd `Linear(2m,d_e)+Tanh` állítja elő az `e^T` beágyazást. A bemeneti alak `[B,T,1]`, a kimenet `[B,T,d_e]`.

**Feature encoder.** A bemenet `[B,T,d_x]`, a `mask` `[B,T]`. A `FeatureModuleEncoder` egy GRU-val `[B,T,h]` reprezentációt számol, majd egymásra épülő `MultiheadAttention` és **csak a megfigyelt időpontokra vett átlagolás** készíti el a `[B,h]` kontextusvektort. A `mask.bool()` a PyTorch attention `key_padding_mask` argumentuma: a `True` érték a paddingnak felel meg. Az egyszerű egymodelles encoder **nem** pack-eli az idősorokat; az attention maszkolja, majd a maszkolt átlagolás kizárja a kitöltött pozíciókat.

**Feature decoder.** `FeatureModuleDecoder.forward(h,t)` a `[B,h]` kontextusvektort a dekóder GRU kezdeti rejtett állapotává alakítja, míg a `[B,T_q,1]` időpontok a dekóder sorozatbemenetei. A dekóder lineáris/Tanh rétegeinek kimenete `[B,T_q,d_e]`. A dekódolt időhorizont `T_q` független attól, hogy az encoder mekkora megfigyelési prefixet kapott.

**Output Module.** A közös `OutputModule` a Time és Feature látens vektorait egyaránt `[B,T_q,d_s]` rekeszállapottá vetíti. **A Time és a Feature ág ugyanazon Output-példány paramétereit használja**, két külön dekóder tanítása nem felelne meg a kódnak.

**Dimenziók.** `d_x=5` a szintetikus bemeneti csatornák száma, `d_e=5` vagy `20` a kísérleti látens dimenzió, `d_s=2/3/4/18` a modellfüggő ODE-állapottér dimenziója és `d_p=2/3/14` a fizikai paraméterek száma (a megfelelő modellhez választva). Az architektúrához tartozó konkrét `time_mapping_size`, `feature_rnn_out`, `feature_n_layers` és `feature_dropout` az `EINNModelConfig` dataclass mezői, nem egy korábbi `config.json` fájl értékei.

### 10A.4. A mechanisztikus ODE-modul és a mértékegységek

Minden `BaseODEModel`-leszármazott a rekeszállapotok szerinti jobb oldalt implementálja, és `ODESolution(ds_dt,params,...)` objektumot állít elő. A **szintetikus generálás** során ismert paramétereket kap, a **tanítás** során viszont a saját tanulható paramétereivel értékeli a neurális háló becsült állapotvektorát.

A `DataPreprocessor` külön standardizálja az egyes állapotváltozókat. A fizikai ODE-deriváltat ezért a neurális veszteséghez normalizált állapottérre kell hozni:

$$
 s_{\mathrm{physical}}=\widehat s\odot\sigma_{\mathrm{aux}}+\mu_{\mathrm{aux}},
 \quad f_{\mathrm{scaled}}(\widehat s)=
 \frac{f_{\mathrm{ODE}}(s_{\mathrm{physical}};\omega)}{\sigma_{\mathrm{aux}}}.
$$

A Time modul az időt `[0,1]`-re normálva kapja. Ha `\widetilde t=(t-t_{\min})/(t_{\max}-t_{\min})`, akkor:

$$
 \frac{d\widehat s}{dt}=
 \frac{1}{t_{\max}-t_{\min}}
 \frac{d\widehat s}{d\widetilde t}.
$$

E két visszaskálázás elhagyása hibás ODE-veszteséget eredményezne, még akkor is, ha a rekonstrukciós görbék jónak látszanak.

### 10A.5. Négyfázisú tanítás — hívási sorrend és tanuló paraméterek

A `EINNTrainer.__init__()` előállítja a `EINNForwardEngine`, `EINNLoss`, `Phase1Optimizer`, `Phase2Optimizer`, `Phase3Optimizer`, `Phase4Optimizer` példányokat. Mindegyik fázisoptimalizáló **saját Adam-állapottal** rendelkezik. A fázisok előtt a `prepare_network_states()` `requires_grad` és `train()/eval()` állapotot állít, de nem hoz létre új neurális objektumot.

| Fázis | Tanítható modulok (`requires_grad=True`) | Fagyasztott modulok |
|---|---|---|
| 1 | Time, Output | Feature, ODE |
| 2 | Time, Output, ODE | Feature |
| 3 | Time, Feature, Output | ODE |
| 4 | Output, ODE | Time, Feature |

Az archivált `EINNTrainer.train()` egy **külső epochon belül** nem az 1., 2., 3., 4. fázist futtatja pontosan egyszer. Valójában az 1. és 2. fázis váltakozva ismétlődik `reps['phase_1']` alkalommal, ezután következik a 3. fázis `reps['phase_3']`, majd a 4. fázis `reps['phase_4']` ismétléssel. A `reps['phase_2']` értékét a vizsgált egymodelles trainer **nem külön** olvassa ki. Minden egyes ismétlés a teljes `DataLoader`-en végighalad. Az alábbi álkód ezt a sajátosságot megtartja:

```python
for epoch in range(1, epochs + 1):
    for rep in range(reps["phase_1"]):
        run_full_dataloader(phase_optimizer_1)
        run_full_dataloader(phase_optimizer_2)

    for rep in range(reps["phase_3"]):
        run_full_dataloader(phase_optimizer_3)

    for rep in range(reps["phase_4"]):
        run_full_dataloader(phase_optimizer_4)

    if early_stopping(last_phase4_feature_loss):
        break
```

Egy fázis egy batchén belül a műveletek sorrendje: `optimizer.zero_grad()` → paraméterek fagyasztása/engedélyezése → `engine.forward(context)` → `loss_calculator(context,outputs)` → `loss.backward()` → `optimizer.step()`. Az eredeti `BasePhaseOptimizer.step()` osztályban az `apply_grad_clip()` **hívása ki van kommentelve**, ezért jelenleg **nincs automatikusan alkalmazott gradiensvágás**. Az ugyanitt deklarált `apply_grad_clip()` segédmetódus létezése nem jelenti az aktiválását.

**A veszteségek bekapcsolása kumulatív:** az `EINNLoss.forward()` a `phase_num >= 1`, `>= 2`, `>= 3` és `== 4` feltételekkel választja ki a hozzáadandó komponenseket. A fázistáblázat az optimalizálható modulokat, nem pedig kizárólagos veszteségtagokat sorolja fel.

### 10A.6. Forward Engine — milyen deriváltat számolunk?

1. A `PhaseContext.t` fizikai napi rácsát normalizáljuk és `requires_grad=True` állapotba helyezzük.
2. A `TimeModule` `[B,T,d_e]` beágyazást, az `OutputModule` `[B,T,d_s]` állapotot állít elő.
3. Az autograd a teljes `[B,T,d_s]` állapotra időderiváltat számol, majd a fizikai idő mértékegységébe skálázza.
4. Az analitikus ODE-deriváltat a fizikai állapottérben értékeljük, majd a komponensenkénti `aux_std` segítségével a normalizált állapottérbe hozzuk.
5. A 3. és 4. fázisban a `FeatureModule(x,t,mask)` is beágyazást állít elő, melyet az **ugyanazon** Output modul állapottá alakít.
6. A 4. fázisban a Feature-modul deriváltjára a **gradient trick** közelítést alkalmazza:

$$
\widetilde{\frac{d\widehat s^F}{dt}}=
\frac{\partial O(e^F)}{\partial e^F}
\frac{de^T}{dt}.
$$

Ez **nem** a Feature-kimenet közvetlen, teljes `dŝ^F/dt` deriváltja. A Time-beágyazás időderiváltját szorozzuk a Feature-beágyazás szerinti Output-Jacobi-mátrixszal. A módszer a Time és Feature látens pályák közeliségére támaszkodik; ezért szerepel beágyazásszintű tudásátadási veszteség is.

**Jövőhorizont-eltérés az archívumban:** az egyesével betanított `einn/training/einn_forward_engine.py` `past_steps = x.shape[1]` hosszhoz a ugyanekkora `context.t` idővektort használja, majd a `[:,past_steps:,:]` jövőszeletet képezi. Ha mindkettő `T=200`, ez **üres**, és a szingli `ode_future_T/F` komponensek nulla értéket kapnak. A `einn_multimodel/training/einn_forward_engine.py` ezzel szemben **ténylegesen kiterjeszti az időrácsot** a konfigurált `future_steps` hosszra. Egy második implementációban ezt a különbséget csak **tudatos numerikus változtatásként** szabad megszüntetni.

### 10A.7. Loss komponensek — képletek és aktiválási feltételek

A következő összefüggések egy batchen értelmezettek; az MSE a PyTorch alapértelmezett teljes elemátlagát jelenti.

| Kulcs | Számítási elv | Aktiválódás |
|---|---|---|
| `data_T` | `MSE(s_T[...,target_idx], y)` | 1–4. fázis |
| `aux` | `MSE(s_T, aux_targets)` a teljes kompartmenttérben | 1–4. fázis |
| `mono` | Az ODE-derivált által sértett előírt monotonitások büntetése | 1–4. fázis |
| `ic` | `MSE(s_T(t=0), s_0)` minden rekeszre | 1–4. fázis |
| `ode_T` | `MSE(ds_dt_T_nn, ds_dt_T_ode)` | 2–4. fázis |
| `ode_future_T` | Az előre kibővített időrács jövőbeli deriváltegyezése, ha létezik | 2–4. fázis |
| `param` | Időfüggő `params` egymást követő értékeinek négyzetes differenciája; konstans paramétereknél nulla | 2–4. fázis |
| `data_F` | `MSE(s_F[...,target_idx], y)` | 3–4. fázis |
| `kd_target` | `MSE(s_F, detach(s_T))` | 3–4. fázis |
| `kd_emb` | `MSE(e_F, detach(e_T))` | 3–4. fázis |
| `ic_F` | `MSE(s_F(t=0), s_0)` | 3–4. fázis |
| `ode_F` | Gradient-trick szerinti Feature-derivált és ODE-derivált MSE | kizárólag 4. fázis |
| `ode_future_F` | Jövőbeli Feature-ODE deriváltegyezés, ha rendelkezésre áll | kizárólag 4. fázis |
| `supcon` | Címkefelügyelt időpontonkénti kontrasztív veszteség | többmodelles 3. fázistól, konfiguráció szerint |

A komponenseket az egyes kísérletekben beállított `loss_weights` súlyozza. Ha egy súly nulla, a megfelelő veszteségtag nem járul hozzá az összeghez. **A forrás monotonitási büntetésében a pozitív szabálysértésre `mean((v*relu(v))**2)` szerepel: ez a pozitív részen `v**4`, nem `relu(v)**2`.**

A kezdetifeltétel-veszteségnek két külön ága van (`ic`, `ic_F`); `s_0` a `DataScalingStats.initial_states` normalizált rekeszállapot-vektora. Az `MSE` a **teljes `d_s`-dimenziós állapotvektorra** vonatkozik, nem csak a `target_idx` komponensre.

### 10A.8. Többmodelles implementáció és címkézés

A `einn_multimodel` csomag nem csupán a szingli EINN konfigurációját másolja: külön `EINNBuilder`, `EINNTrainer`, `EINNLoss`, `EINNForwardEngine`, `PhaseContext` és `NetworkOutputs` osztályt használ.

1. **Modell-regiszter:** `validate_model_registry(model_names)` az adott modellpárhoz azonosítót rendel, például `('SIR','SEIR')` esetén `SIR=0`, `SEIR=1`. A helyi `model_to_id` leképezést végig ugyanazzal a sorrenddel kell használni.
2. **Állapotkompatibilitás:** SIR–SIS párban `d_s=3`, `target_idx=1`; SIR–SEIR esetben `d_s=4`, `target_idx=2`. Utóbbihoz `SIRSEIRCompatibleModel` hozza a SIR-állapotokat a közös SEIR-alakba. A két modellnek egy futtatáson belül azonos rekeszdimenziót és célindexet kell adnia az Output modulnak.
3. **Modellspecifikus modulok:** az `EINNModels.time_modules` és `.ode_models` `nn.ModuleDict`, modellnévvel indexelve. Nem szabad az egész párhoz egyetlen Time-modult vagy egyetlen ODE-paramétervektort használni.
4. **Közös modulok:** egy `FeatureModule` és egy `OutputModule` működik; a Feature encoder a valódi modellcímkéből `nn.Embedding`-gel tanult címketokent hoz létre, azt a GRU után, majd az attention után egy-egy lineáris fúziós réteggel beépíti.
5. **Címkevezérelt adatút:** a fő kísérlet `pair_with_all_assumptions=False`, ezért a `true_model_label` és `assumed_model_label` azonos. Ha a kettő eltér, a fő `FeatureModule` és a trainer hibaüzenettel elutasítja az esetet. Ezért a jelenlegi futtatás **nem ismeretlen modell automatikus azonosítását**, hanem ismert címkével kondicionált közös reprezentáció tanulását vizsgálja.
6. **Batchminta:** bekapcsolt SupCon és több modell esetén `ModelBalancedBatchSampler` biztosít osztályonként mintákat. A szingli `DataLoader(shuffle=True)` ettől eltér.

A SupCon **nem** egyetlen trajektóriavektort hasonlít össze. Minden időpontra a teljes `[B,T,d_e]` Feature-beágyazás adott keresztmetszetét használja; előtte a jellemzőket L2-normalizálja. Az érvényes minták halmaza `V_t = {i : mask[i,t] == 0}`, a pozitív párok `P_t(i) = {j in V_t : j != i és label[j] == label[i]}`. Egy időpontban csak az olyan horgonyok járulnak hozzá a loss-hoz, amelyeknek van legalább egy pozitív párjuk. **Fontos implementációs részlet:** ha `|V_t|>=2`, de egyik horgonynak sincs pozitív párja, az adott időpont `0` veszteséggel **bekerül** az időbeli átlagba; ha `|V_t|<2`, az időpontot teljesen kihagyjuk. Így a tényleges `SupConLoss`-időátlagot nem szabad kizárólag a pozitív páros időpontokra szűkíteni.

### 10A.9. Inferencia és a PCA-összehasonlítás helyes reprodukálása

**Inferencia.** A tanított `FeatureModule` megkapja a még nem látott teszttrajektória rendelkezésre álló `X[:t_end]` prefixét és a predikcióhoz kért **teljes** időrácsot. A dekóder minden lekért időpontra `[T_q,d_e]` beágyazást készít, a közös Output modul `[T_q,d_s]` állapotpályát állít elő. A fizikai egységekbe a tanításon illesztett `aux_mean`, `aux_std` szerint történik a visszaalakítás. Inferenciánál a kód nem optimalizálja tovább a mechanisztikus ODE-paramétereket.

**A két beágyazási pálya összehasonlításához egyetlen bázis kell.** Négy prefix (vagy két trajektória több prefixe) esetén az időfüggő Feature-beágyazásokat *soronként* összefűzzük, **egyszer** illesztünk PCA-t, majd mindegyik görbét ugyanazzal a `transform` metódussal vetítjük:

```python
from sklearn.decomposition import PCA
import numpy as np

# Four [T, d_e] arrays, all produced by the SAME trained network.
embeddings = [emb_w1, emb_w2, emb_w3, emb_w4]
pca = PCA(n_components=2).fit(np.vstack(embeddings))
projected_curves = [pca.transform(curve) for curve in embeddings]
```

A `PCA.fit` hívás **nem kerülhet** a prefixenkénti ciklusba. Egy adott kísérleten belül a görbék közös síkbeli koordinátarendszerét ez biztosítja. A PCA magyarázott varianciáját és a `d95`/`d99` dimenziókat külön, ablakonként is lehet vizsgálni; azokat **nem** szabad azonosnak tekinteni az ábrázolás közös tengelybázisával. A dual inference három értelmezhető közös bázist használhat (A+B összesen, csak A-n illesztett, csak B-n illesztett), de **mindegyik kiválasztott bázisban mindkét görbe azonos transzformációt kap**.

Az `EINNEvaluator` ezen kívül célrekonstrukciós/future MSE-t, Time–Feature koszinuszhasonlóságot, Procrustes-eltérést és bizonyos útvonalakon t-SNE-t is előállít. A **külön tanított hálózatok** látens tereinek koordinátái önmagukban nem közvetlenül összevethetők, akkor sem, ha mindkettőt két dimenzióban ábrázoljuk.

### 10A.10. Minimális implementációs ellenőrzőlista

A helyes újraimplementáláshoz az alábbi tulajdonságoknak egyszerre kell teljesülniük:

- **Tenzorszerződések:** `X:[B,T,5]`, `mask:[B,T]`, `y:[B,T,1]`, `aux:[B,T,d_s]`, `e^T/e^F:[B,T,d_e]`, `s^T/s^F:[B,T,d_s]`.
- **Maszk:** `0=megfigyelt`, `1=padding`; az encoderből a padding nem kerülhet bele a kontextus átlagába.
- **Train/test:** a tesztadatok nem szerepelhetnek a skálázó illesztésében, az optimizer lépéseiben vagy a train-cache-hez visszacsatolva.
- **Time/Feature:** két külön látensképző, de **egy** megosztott Output-dekóder.
- **ODE/derivált:** mind a fizikai állapotok, mind a normalizált idő mértékegységét következetesen kezelni kell.
- **Fázisok:** négy külön optimizer; az 1–2. fázis váltakozó ütemezése és a fagyasztási szabályok megtartandók.
- **Modellcímkék:** a SIR–SIS és SIR–SEIR párok eltérő rekeszstruktúráját megfelelő adapter hidalja át.
- **SupCon:** időpontonkénti összehasonlítás és valódi paddingmaszk; nincs reprezentáció-pooling vagy CLIP-projection head ebben a kódváltozatban.
- **PCA:** közös `fit`, több `transform`; az idősoros görbék teljes T hosszban maradnak.
- **Kimenetek:** checkpoint, skálázók, metrikák és numerikus tömbök mentése; mentett adatokból a grafikus réteg új train/inferencia nélkül legyen futtatható.
- **Numerikus ellenőrzés:** véges ODE-állapotok, fizikai nemnegativitás és modellfüggő invariánsok, valamint az integrátor megfelelő felbontása.

---

## 11. Részletes osztály- és metódusreferencia

Az alábbi osztályok és metódusnevek a forrásfájlok **AST-szintű kiolvasásából** származnak; így a Pythonban ténylegesen létező metódusokat sorolja fel. A `self`/`cls` implicit argumentumokat a könnyebb olvashatóság érdekében nem írjuk ki. A `__init__` konstruktorok paraméternevei szerepelnek, a dataclassok mezőit viszont a [10. szakasz](#10-adatstruktúrák-és-interfészek) tartalmazza. A segéd- és privát metódusokat is szerepeltetjük.

### 11.1. `einn` csomag

#### Konfigurációs osztályok (`einn/config/`)

**`EINNModelConfig`** — `einn/config/einn_model_config.py`  
Neurális architektúra és méretkonfiguráció. **Ős:** `nincs deklarált ősosztály`.

Dataclass / adatkonténer: saját deklarált metódusa nincs; automatikusan generált konstruktor és mezőhozzáférés.

**`EINNTrainConfig`** — `einn/config/einn_train_config.py`  
Optimalizációs ütemezés, tanítási fázisok és veszteségsúlyok konfigurációja. **Ős:** `nincs deklarált ősosztály`.

Dataclass / adatkonténer: saját deklarált metódusa nincs; automatikusan generált konstruktor és mezőhozzáférés.

#### Adatréteg (`einn/data/`)

**`DataPreprocessor`** — `einn/data/data_preprocessor.py`  
Tanítási skálázók illesztése, normalizált tenzorok és skálázási statisztikák előállítása. **Ős:** `nincs deklarált ősosztály`.

- `__init__()` — Az objektum és közvetlen függőségeinek inicializálása.
- `fit_transform(x_raw, y_raw, aux_raw, target_idx, initial_states, time_length)` — Az adatskálázók illesztése, majd a skálázott tenzorok és DataScalingStats visszaadása.

**`DataScalingStats`** — `einn/data/data_scaling_stats.py`  
Az eredeti állapottér és az idődomain visszaállításához szükséges statisztikák. **Ős:** `nincs deklarált ősosztály`.

Dataclass / adatkonténer: saját deklarált metódusa nincs; automatikusan generált konstruktor és mezőhozzáférés.

**`EINNDataset`** — `einn/data/einn_dataset.py`  
Általános PyTorch dataset, időbeli adatablakok és minták kiszolgálása. **Ős:** `Dataset`.

- `__init__(x, y, t, aux_targets, window_size, device)` — Az objektum és közvetlen függőségeinek inicializálása.
- `_prepare_data(x, y, t, aux_targets)` — A dataset-bemenetek másolása/konvertálása a használt tenzorreprezentációba.
- `__len__()` — A dataset vagy mintavételező elemeinek/batch-einek számát adja.
- `__getitem__(index)` — Egy indexelt tanítási mintát ad vissza; az ExpandingWindowLoader esetében maszkkal együtt.

**`EINNInputLoader`** — `einn/data/einn_input_loader.py`  
Egymodelles adatgenerálás, cache, skálázás és expanding-window összeállítás. **Ős:** `nincs deklarált ősosztály`.

- `__init__(true_model, calibrator_model, target_idx, device, cache_dir)` — Az objektum és közvetlen függőségeinek inicializálása.
- `prepare_training_data(num_states, seq_len, d_p, initial_states, param_ranges, correlation_ranges, noise_std, window_step, window_min_days, **kwargs)` — Adatgenerálás/betöltés, skálázás és a tanító dataset összeállítása.

**`ExpandingWindowLoader`** — `einn/data/expanding_window_loader.py`  
Prefixekre vágott és kitöltött idősorok, megfigyelési maszkok és célgörbék kezelése. **Ős:** `EINNDataset`.

- `__init__(x_list, y_list, t_list, aux_list, min_days, max_days, step, device)` — Az objektum és közvetlen függőségeinek inicializálása.
- `__len__()` — A dataset vagy mintavételező elemeinek/batch-einek számát adja.
- `__getitem__(index)` — Egy indexelt tanítási mintát ad vissza; az ExpandingWindowLoader esetében maszkkal együtt.

**`ODESolutionGenerator`** — `einn/data/ode_solution_generator.py`  
Segéd ODE-szimuláció egy megadott mechanisztikus rendszer és paraméterek alapján. **Ős:** `nincs deklarált ősosztály`.

- `__init__(assumed_ode_model, d_p, device)` — Az objektum és közvetlen függőségeinek inicializálása.
- `_inverse_sigmoid(val)` — Korlátozott paraméterből az inverz logisztikus transzformációt számítja.
- `generate(initial_states, true_params, seq_len)` — Numerikus referenciapályát integrál a kapott ODE-modellből.

**`SyntheticDataGenerator`** — `einn/data/synthetic_data_generator.py`  
ODE-integrációból származó tiszta, zajos és korrelált szintetikus megfigyelések generálása. **Ős:** `nincs deklarált ősosztály`.

- `__init__(true_ode_model, seq_len, rng)` — Az objektum és közvetlen függőségeinek inicializálása.
- `generate_trajectory(initial_states, true_params, seq_len)` — A megadott paraméterekkel integrálja az ODE-rendszert a teljes időhorizonton.
- `_standardize(values)` — Középre igazítás és egységnyi szórásra normalizálás; degenerált sor esetén hibát jelez.
- `_orthogonalized_semantic_base(semantic_base, target_norm)` — A célsorral ortogonális, standardizált kovariáns-alapkomponenst épít.
- `_create_correlated_feature(semantic_base, target_norm, rho, extra_noise)` — A kért korrelációjú jellemzőt és a független hozzáadott zajt állítja elő.
- `generate(initial_states, true_params, noise_std, correlations)` — Zajmentes célgörbét, zajos megfigyeléseket és négy korrelált kovariánst készít.

#### Neurális hálózatok és modellépítés (`einn/model/`)

**`BaseNeuralNetwork`** — `einn/model/base_neural_network.py`  
A neurális komponensek közös PyTorch-alapja és taníthatósági segédfüggvényei. **Ős:** `nn.Module`.

- `__init__()` — Az objektum és közvetlen függőségeinek inicializálása.
- `freeze_parameters()` — A modell összes tanulható tenzorán letiltja a gradiens számítását.
- `unfreeze_parameters()` — A modell összes tanulható tenzorán engedélyezi a gradiens számítását.
- `set_train_mode()` — PyTorch tanító üzemmód bekapcsolása.
- `set_eval_mode()` — PyTorch kiértékelő üzemmód bekapcsolása.
- `_init_weights(m)` — A neurális rétegek kezdeti súlyait állítja be.

**`EINNBuilder`** — `einn/model/einn_builder.py`  
A konfiguráció alapján a teljes neurális és ODE-architektúra példányosítása. **Ős:** `nincs deklarált ősosztály`.

- `build_einn(model_config, train_config, param_calibration, target_idx, model_type, population_n, seed)` — A hálózatok és az ODE-modulok példányosítása, becsomagolása EINNModels objektumba.

**`FeatureModule`** — `einn/model/feature_module.py`  
A megfigyelt bemenet és időpontok leképezése Feature-látens pályára. **Ős:** `BaseNeuralNetwork`.

- `__init__(dim_seq_in, rnn_out, dim_out, n_layers, bidirectional, dropout)` — Az objektum és közvetlen függőségeinek inicializálása.
- `forward(x, t, mask)` — Meghívja az encodert és a dekódert: (x,t,mask) → e^F.

**`FeatureModuleDecoder`** — `einn/model/feature_module_decoder.py`  
A kontextusvektor dekódolása időindexelt beágyazásokká. **Ős:** `BaseNeuralNetwork`.

- `__init__(rnn_out, dim_out, n_layers, bidirectional, dropout)` — Az objektum és közvetlen függőségeinek inicializálása.
- `forward(h, t)` — Kontextusvektor és lekérdezett időkoordináták alapján Feature-beágyazásokat képez.

**`FeatureModuleEncoder`** — `einn/model/feature_module_encoder.py`  
GRU és attention segítségével a megfigyelt prefix kontextusának meghatározása. **Ős:** `BaseNeuralNetwork`.

- `__init__(dim_seq_in, rnn_out, n_layers, bidirectional, dropout)` — Az objektum és közvetlen függőségeinek inicializálása.
- `forward(x, mask)` — GRU- és attention-kódolás, a megfigyelt prefixből kontextusvektor készítése.

**`EINNModels`** — `einn/model/interface/einn_models.py`  
A létrehozott neurális és mechanisztikus objektumok típusos tárolója. **Ős:** `nincs deklarált ősosztály`.

Dataclass / adatkonténer: saját deklarált metódusa nincs; automatikusan generált konstruktor és mezőhozzáférés.

**`NetworkOutputs`** — `einn/model/interface/network_outputs.py`  
A Forward Engine fázisfüggő előrejelzési és deriválttenzorainak konténere. **Ős:** `nincs deklarált ősosztály`.

Dataclass / adatkonténer: saját deklarált metódusa nincs; automatikusan generált konstruktor és mezőhozzáférés.

**`ODESolution`** — `einn/model/interface/ode_solution.py`  
ODE-deriváltak és paraméterek strukturált visszatérési típusa. **Ős:** `nincs deklarált ősosztály`.

Dataclass / adatkonténer: saját deklarált metódusa nincs; automatikusan generált konstruktor és mezőhozzáférés.

**`PhaseContext`** — `einn/model/interface/phase_context.py`  
Egy tanítási lépés összes bemenete és aktuális fázisszáma. **Ős:** `nincs deklarált ősosztály`.

Dataclass / adatkonténer: saját deklarált metódusa nincs; automatikusan generált konstruktor és mezőhozzáférés.

**`Experiment`** — `einn/model/interface/saved_experiment.py`  
A mentett egymodelles kísérlet teljes numerikus jelentésének reprezentációja. **Ős:** `nincs deklarált ősosztály`.

Dataclass / adatkonténer: saját deklarált metódusa nincs; automatikusan generált konstruktor és mezőhozzáférés.

**`TrainingMetrics`** — `einn/model/interface/training_metrics.py`  
Epoch–fázis–ismétlés szerinti skalár metrikák. **Ős:** `nincs deklarált ősosztály`.

Dataclass / adatkonténer: saját deklarált metódusa nincs; automatikusan generált konstruktor és mezőhozzáférés.

**`OutputModule`** — `einn/model/output_module.py`  
A látens reprezentációk leképezése rekeszállapotokra. **Ős:** `BaseNeuralNetwork`.

- `__init__(d_e, d_s)` — Az objektum és közvetlen függőségeinek inicializálása.
- `forward(e)` — d_e dimenziós látens vektorokat d_s rekeszállapotra képez.

**`TimeModule`** — `einn/model/time_module.py`  
Fourier-jellemzőkre épülő időfüggő látens reprezentáció. **Ős:** `BaseNeuralNetwork`.

- `__init__(mapping_size, scale, out_dim, seed)` — Az objektum és közvetlen függőségeinek inicializálása.
- `apply_fourier_mapping(t)` — A normalizált időkoordináták Fourier-jellemzőit állítja elő.
- `forward(t)` — Normalizált t időpontokat Fourier-jellemzőkön és MLP-n át Time-beágyazássá képez.

#### Mechanisztikus ODE-osztályok (`einn/ode/`)

**`BaseODEModel`** — `einn/ode/base_ode_model.py`  
Járványmodellek közös numerikus/fizikai interfésze. **Ős:** `nn.Module, ABC`.

- `__init__(d_s, target_idx)` — Az objektum és közvetlen függőségeinek inicializálása.
- `init_params(param_dict)` — Az ODE nyers tanulható paramétereinek inicializálása kalibrált fizikai értékekből.
- `get_derivatives(states, detach_params)` — Analitikus ODE jobb oldal és fizikai paraméterek kiértékelése ODESolution formában.
- `get_scaled_params(detach)` — A tanulható nyers ODE-paramétereket a fizikai korlátokon belülre képezi.
- `_inverse_tanh_init(target_val)` — A korlátozó tanh-paraméterezés inverze a fizikai kezdőértékek inicializálásához.

**`RostHungaryModel`** — `einn/ode/rost_model.py`  
A magyarországi Röst-rendszer 18 állapotú és 14 paraméteres egyszerűsített ODE-je. **Ős:** `BaseODEModel`.

- `__init__(population_n, target_idx)` — Az objektum és közvetlen függőségeinek inicializálása.
- `init_params(param_dict)` — Az ODE nyers tanulható paramétereinek inicializálása kalibrált fizikai értékekből.
- `forward(states, params)` — Az epidemiológiai differenciálegyenlet-rendszer jobb oldalát számítja a kapott állapotokból és paraméterekből.
- `get_derivatives(states, detach_params)` — Analitikus ODE jobb oldal és fizikai paraméterek kiértékelése ODESolution formában.

**`SEIRModel`** — `einn/ode/seir_model.py`  
Négy rekeszes, inkubációs szakaszt is tartalmazó epidemiológiai ODE. **Ős:** `BaseODEModel`.

- `__init__(population_n, target_idx)` — Az objektum és közvetlen függőségeinek inicializálása.
- `init_params(param_dict)` — Az ODE nyers tanulható paramétereinek inicializálása kalibrált fizikai értékekből.
- `forward(states, params)` — Az epidemiológiai differenciálegyenlet-rendszer jobb oldalát számítja a kapott állapotokból és paraméterekből.
- `get_derivatives(states, detach_params)` — Analitikus ODE jobb oldal és fizikai paraméterek kiértékelése ODESolution formában.

**`SEIRMModel`** — `einn/ode/seirm_model.py`  
Öt rekeszes, mortalitást is tartalmazó epidemiológiai ODE. **Ős:** `BaseODEModel`.

- `__init__(population_n, target_idx)` — Az objektum és közvetlen függőségeinek inicializálása.
- `init_params(param_dict)` — Az ODE nyers tanulható paramétereinek inicializálása kalibrált fizikai értékekből.
- `forward(states, params)` — Az epidemiológiai differenciálegyenlet-rendszer jobb oldalát számítja a kapott állapotokból és paraméterekből.
- `get_derivatives(states, detach_params)` — Analitikus ODE jobb oldal és fizikai paraméterek kiértékelése ODESolution formában.

**`SIRModel`** — `einn/ode/sir_model.py`  
Fertőzésen és gyógyuláson alapuló SIR rendszer. **Ős:** `BaseODEModel`.

- `__init__(population_n, target_idx)` — Az objektum és közvetlen függőségeinek inicializálása.
- `init_params(param_dict)` — Az ODE nyers tanulható paramétereinek inicializálása kalibrált fizikai értékekből.
- `forward(states, params)` — Az epidemiológiai differenciálegyenlet-rendszer jobb oldalát számítja a kapott állapotokból és paraméterekből.
- `get_derivatives(states, detach_params)` — Analitikus ODE jobb oldal és fizikai paraméterek kiértékelése ODESolution formában.

**`SISModel`** — `einn/ode/sis_model.py`  
Gyógyulás után a fogékonyságba visszatérő SIS rendszer. **Ős:** `BaseODEModel`.

- `__init__(population_n, target_idx)` — Az objektum és közvetlen függőségeinek inicializálása.
- `init_params(param_dict)` — Az ODE nyers tanulható paramétereinek inicializálása kalibrált fizikai értékekből.
- `forward(states, params)` — Az epidemiológiai differenciálegyenlet-rendszer jobb oldalát számítja a kapott állapotokból és paraméterekből.
- `get_derivatives(states, detach_params)` — Analitikus ODE jobb oldal és fizikai paraméterek kiértékelése ODESolution formában.

#### Veszteségfüggvények (`einn/loss/`)

**`EINNLoss`** — `einn/loss/einn_loss.py`  
Fázisspecifikus célfüggvény kiszámítása az előállított állapotokból és deriváltakból. **Ős:** `nn.Module`.

- `__init__(config, ode_model, scaling_stats)` — Az objektum és közvetlen függőségeinek inicializálása.
- `calc_data_loss(states, targets)` — A becsült célváltozó és a referencia közötti MSE.
- `calc_aux_loss(states, aux_targets)` — Becsült és referenciaként kapott teljes állapotgörbe eltérése.
- `calc_ode_loss(ds_dt_nn, ds_dt_ode)` — A neurális és az ODE által adott időderiváltak eltérése.
- `calc_monotonicity_loss(ds_dt, inc_indices, dec_indices)` — A kijelölt állapotváltozók monotonitássértéseinek büntetése.
- `calc_parameter_smoothness_loss(params)` — A fizikai paraméterek egymást követő időpontok közötti változását bünteti.
- `calc_knowledge_distillation_loss(target, prediction)` — Két, azonos reprezentációban értelmezett cél- vagy látens tenzor eltérése.
- `calc_ic_loss(states, t, initial_states)` — A t=0 kezdeti becslés eltérése az ismert kezdeti állapottól.
- `forward(phase_context, network_outputs)` — A PhaseContext és NetworkOutputs mezőiből az aktív fázis súlyozott veszteségét összegzi.

#### Tanítás, deriválás és fázisoptimalizálás (`einn/training/`)

**`BasePhaseOptimizer`** — `einn/training/base_phase_optimizer.py`  
Egy tanítási fázis általános lépése és absztrakt paraméterkijelölése. **Ős:** `ABC`.

- `__init__(models, config, engine, loss_calculator)` — Az objektum és közvetlen függőségeinek inicializálása.
- `_init_optimizer()` — Az adott fázis Adam-optimalizálójának és paramétercsoportjainak kialakítása.
- `_set_trainable(module, trainable)` — Modulonként állítja a paraméterek requires_grad állapotát.
- `prepare_network_states()` — Az adott fázis szerint befagyasztja vagy engedélyezi a modulok frissítését.
- `apply_grad_clip()` — Segédmetódus a gradiensnormák levágásához, de a jelenlegi `step()` nem hívja (ki van kommentelve).
- `step(context)` — Egy tanítási lépés vagy korai leállítási feltétel kiértékelése, az adott osztálynak megfelelően.

**`EarlyStopping`** — `einn/training/early_stopping.py`  
A tanítási célfüggvény javulásának figyelése és megállítási döntés. **Ős:** `nincs deklarált ősosztály`.

- `__init__(mode, min_delta, patience, percentage)` — Az objektum és közvetlen függőségeinek inicializálása.
- `step(metrics)` — Új veszteségérték alapján frissíti a javulási állapotot, és visszaadja a leállítási döntést.
- `_init_is_better(mode, min_delta, percentage)` — A metrika javulását eldöntő összehasonlító függvényt konfigurálja.

**`EINNForwardEngine`** — `einn/training/einn_forward_engine.py`  
Time/Feature forward, autograd- és ODE-deriváltak, fázisspecifikus tenzorok. **Ős:** `nincs deklarált ősosztály`.

- `__init__(train_config, scaling_stats)` — Az objektum és közvetlen függőségeinek inicializálása.
- `_get_jacobian_rows(outputs, inputs)` — Az output egyes koordinátáinak bemenet szerinti gradienssorait adja.
- `_compute_empirical_derivatives(outputs, time_tensor)` — Autograd segítségével a teljes kimenet idő szerinti deriváltját számolja.
- `_compute_feature_gradient_trick(s_t_f, e_t_f_grad, de_dt)` — Output-Jacobi és Time-beágyazás derivált szorzatából Feature-deriváltközelítést készít.
- `forward(context)` — A PhaseContext alapján kiszámítja a jelenlegi fázis beágyazásait, állapotait és deriváltjait.

**`EINNTrainer`** — `einn/training/einn_trainer.py`  
Fázisok, minibatch-ek, ismétlések, korai leállítás és naplózás koordinátora. **Ős:** `nincs deklarált ősosztály`.

- `__init__(models, config, scaling_stats)` — Az objektum és közvetlen függőségeinek inicializálása.
- `train(dataset, epochs, batch_size)` — Az egymodelles ismétlés-/fázisbeosztás szerint, minibatch-enként futtatja a teljes tanítást.
- `_run_single_rep(phase_optimizer, phase_num, rep, total_reps, epoch, dataloader)` — Egy adott fázis teljes minibatch-sorozatát végrehajtja és TrainingMetrics objektumot ad.

**`Phase1Optimizer`** — `einn/training/phase_optimizers/phase_1_optimizer.py`  
Az első tanítási fázis paramétercsoportja. **Ős:** `BasePhaseOptimizer`.

- `_init_optimizer()` — Az adott fázis Adam-optimalizálójának és paramétercsoportjainak kialakítása.
- `prepare_network_states()` — Az adott fázis szerint befagyasztja vagy engedélyezi a modulok frissítését.

**`Phase2Optimizer`** — `einn/training/phase_optimizers/phase_2_optimizer.py`  
A második tanítási fázis paramétercsoportja. **Ős:** `BasePhaseOptimizer`.

- `_init_optimizer()` — Az adott fázis Adam-optimalizálójának és paramétercsoportjainak kialakítása.
- `prepare_network_states()` — Az adott fázis szerint befagyasztja vagy engedélyezi a modulok frissítését.

**`Phase3Optimizer`** — `einn/training/phase_optimizers/phase_3_optimizer.py`  
A harmadik tanítási fázis paramétercsoportja. **Ős:** `BasePhaseOptimizer`.

- `_init_optimizer()` — Az adott fázis Adam-optimalizálójának és paramétercsoportjainak kialakítása.
- `prepare_network_states()` — Az adott fázis szerint befagyasztja vagy engedélyezi a modulok frissítését.

**`Phase4Optimizer`** — `einn/training/phase_optimizers/phase_4_optimizer.py`  
A negyedik tanítási fázis paramétercsoportja. **Ős:** `BasePhaseOptimizer`.

- `_init_optimizer()` — Az adott fázis Adam-optimalizálójának és paramétercsoportjainak kialakítása.
- `prepare_network_states()` — Az adott fázis szerint befagyasztja vagy engedélyezi a modulok frissítését.

#### Inferencia és kiértékelés (`einn/inference/`)

**`EINNEvaluator`** — `einn/inference/einn_evaluator.py`  
Predikció és a megtanult reprezentációk numerikus kiértékelése. **Ős:** `nincs deklarált ősosztály`.

- `__init__(models, device)` — Az objektum és közvetlen függőségeinek inicializálása.
- `evaluate(x_test, future_t, scaling_stats, target_idx, true_target_trajectory, t_end)` — Egy teszttrajektóriát kiértékel predikciós és látens térbeli mutatókkal.

**`InferenceEngine`** — `einn/inference/inference_engine.py`  
A Feature és Output modul felhasználásával történő inferencia. **Ős:** `nincs deklarált ősosztály`.

- `__init__(models)` — Az objektum és közvetlen függőségeinek inicializálása.
- `predict_future(historical_x, historical_x_mask, future_t, scaling_stats)` — Feature+Output inferencia az észlelt bemenetből a megadott időpontokra.
- `_set_eval_mode()` — Az érintett modulokat eval módba helyezi.

**`TrainingPostProcessor`** — `einn/inference/training_post_processor.py`  
Súlyok, skálázók és tanítási metrikák szerializálása. **Ős:** `nincs deklarált ősosztály`.

- `__init__(output_dir)` — Az objektum és közvetlen függőségeinek inicializálása.
- `save_models(models, prefix)` — Modulonkénti PyTorch state_dict-ek mentése.
- `save_scaling_stats(scaling_stats, filename)` — A tanító skálázási statisztikák mentése.
- `save_metrics(metrics, filename)` — Fázisonkénti tanítási metrikák kiírása.

#### Segédosztályok (`einn/utils/`)

**`ExperimentUtils`** — `einn/utils/experiment_utils.py`  
Globális reprodukálhatósági és véletlenszám-generálási segéd. **Ős:** `nincs deklarált ősosztály`.

- `seed_everything(seed)` — A Python/NumPy/PyTorch véletlenszám-generátorok reprodukálhatósági magját állítja be.

### 11.2. `einn_multimodel` csomag

#### Konfigurációs osztályok (`einn_multimodel/config/`)

**`EINNModelConfig`** — `einn_multimodel/config/einn_model_config.py`  
Neurális architektúra és méretkonfiguráció. **Ős:** `nincs deklarált ősosztály`.

- `__post_init__()` — A dataclass létrehozása utáni konzisztencia-ellenőrzés.

**`EINNTrainConfig`** — `einn_multimodel/config/einn_train_config.py`  
Optimalizációs ütemezés, tanítási fázisok és veszteségsúlyok konfigurációja. **Ős:** `nincs deklarált ősosztály`.

- `__post_init__()` — A dataclass létrehozása utáni konzisztencia-ellenőrzés.

#### Adatréteg (`einn_multimodel/data/`)

**`ExpandingWindowLoader`** — `einn_multimodel/data/expanding_window_loader.py`  
Prefixekre vágott és kitöltött idősorok, megfigyelési maszkok és célgörbék kezelése. **Ős:** `EINNDataset`.

- `__init__(x_list, y_list, t_list, aux_list, min_days, max_days, step, device, true_model_labels, assumed_model_labels)` — Az objektum és közvetlen függőségeinek inicializálása.
- `__len__()` — A dataset vagy mintavételező elemeinek/batch-einek számát adja.
- `__getitem__(index)` — Egy indexelt tanítási mintát ad vissza; az ExpandingWindowLoader esetében maszkkal együtt.

**`ModelBalancedBatchSampler`** — `einn_multimodel/data/model_balanced_batch_sampler.py`  
Osztályonként szabályozott, modellcímke szerint kiegyensúlyozott batch-mintavétel. **Ős:** `Sampler[list[int]]`.

- `__init__(dataset, batch_size, min_per_true_class)` — Az objektum és közvetlen függőségeinek inicializálása.
- `__iter__()` — Batch-indexeket állít elő a kiegyensúlyozott mintavételezéshez.
- `__len__()` — A dataset vagy mintavételező elemeinek/batch-einek számát adja.

**`MultiModelInputLoader`** — `einn_multimodel/data/multi_model_input_loader.py`  
Két mechanisztikus modellhez tartozó címkézett, skálázott train/test adatok előállítása. **Ős:** `nincs deklarált ősosztály`.

- `__init__(device, population_n, seed)` — Az objektum és közvetlen függőségeinek inicializálása.
- `_resolve_layout(model_names)` — Az adott modellpár közös állapotelrendezését és célindexét határozza meg.
- `_make_model(name, model_names)` — Az adatgeneráláshoz szükséges konkrét epidemiológiai modellosztályt választja.
- `_resolve_param_ranges(model_names, param_ranges, model_param_ranges)` — A modellspecifikus paramétertartományokat és sorrendjüket egyezteti.
- `_sample_params(model_name, ranges)` — Egy epidemiológiai modell paramétervektorát mintavételezi a megadott tartományokból.
- `prepare_training_data(num_states_per_model, seq_len, initial_states, param_ranges, model_param_ranges, correlation_ranges, noise_std, window_step, window_min_days, randomize_records, model_names, fit_scalers, scaling_stats, pair_with_all_assumptions, **_kwargs)` — Adatgenerálás/betöltés, skálázás és a tanító dataset összeállítása.

#### Neurális hálózatok és modellépítés (`einn_multimodel/model/`)

**`EINNBuilder`** — `einn_multimodel/model/einn_builder.py`  
A konfiguráció alapján a teljes neurális és ODE-architektúra példányosítása. **Ős:** `nincs deklarált ősosztály`.

- `_build_shared_modules(model_config, model_names, device, seed)` — A közös és modellspecifikus neurális komponensek kezdeti felépítése.
- `build_multi_einn(model_config, train_config, param_calibration, population_n, seed, model_names)` — Két epidemiológiai modellhez külön Time és ODE, valamint közös Feature és Output modul létrehozása.
- `build_einn(model_config, train_config, param_calibration, model_type, population_n, seed)` — Visszafelé kompatibilis egyetlen modellépítő útvonal (nem a fő kétmodell-futtatás).

**`FeatureModule`** — `einn_multimodel/model/feature_module.py`  
A megfigyelt bemenet és időpontok leképezése Feature-látens pályára. **Ős:** `BaseNeuralNetwork`.

- `__init__(dim_seq_in, rnn_out, dim_out, n_layers, bidirectional, dropout, num_models, model_label_dim, normalize_embeddings, condition_on_model_label)` — Az objektum és közvetlen függőségeinek inicializálása.
- `forward(x, t, mask, assumed_model_label, true_model_label)` — A címkékkel vezérelt encoder és az időfüggő dekóder együttes futtatása; FeatureModuleOutputs visszaadása.

**`FeatureModuleEncoder`** — `einn_multimodel/model/feature_module_encoder.py`  
GRU és attention segítségével a megfigyelt prefix kontextusának meghatározása. **Ős:** `BaseNeuralNetwork`.

- `__init__(dim_seq_in, rnn_out, n_layers, bidirectional, dropout, num_models, model_label_dim)` — Az objektum és közvetlen függőségeinek inicializálása.
- `_valid_mask(mask, x)` — A 0=megfigyelt/1=padding konvenciót belső logikai érvényességi maszkká alakítja.
- `encode_sequence(x, mask)` — A megfigyelt prefixből GRU-idősorokat és érvényes időpontmaskot állít elő.
- `condition_sequence(latent_seqs, valid_mask, assumed_model_label)` — A címkebeágyazást a GRU- és attention-reprezentációhoz fuzionálja.
- `forward(x, mask, assumed_model_label)` — Modellcímkével kondicionált attention-kontextus készítése az input prefixből.

**`EINNModels`** — `einn_multimodel/model/interface/einn_models.py`  
A létrehozott neurális és mechanisztikus objektumok típusos tárolója. **Ős:** `nincs deklarált ősosztály`.

- `__post_init__()` — A dataclass létrehozása utáni konzisztencia-ellenőrzés.
- `time_module()` — Egymodelles visszafelé kompatibilis hozzáférés a Time-objektumhoz.
- `ode_model()` — Egymodelles visszafelé kompatibilis hozzáférés az ODE-objektumhoz.

**`FeatureModuleOutputs`** — `einn_multimodel/model/interface/feature_module_outputs.py`  
A többmodelles Feature modul kimenetének és kiválasztott címkéjének tárolása. **Ős:** `nincs deklarált ősosztály`.

Dataclass / adatkonténer: saját deklarált metódusa nincs; automatikusan generált konstruktor és mezőhozzáférés.

**`NetworkOutputs`** — `einn_multimodel/model/interface/network_outputs.py`  
A Forward Engine fázisfüggő előrejelzési és deriválttenzorainak konténere. **Ős:** `nincs deklarált ősosztály`.

Dataclass / adatkonténer: saját deklarált metódusa nincs; automatikusan generált konstruktor és mezőhozzáférés.

**`PhaseContext`** — `einn_multimodel/model/interface/phase_context.py`  
Egy tanítási lépés összes bemenete és aktuális fázisszáma. **Ős:** `nincs deklarált ősosztály`.

- `__post_init__()` — A dataclass létrehozása utáni konzisztencia-ellenőrzés.

#### Mechanisztikus ODE-osztályok (`einn_multimodel/ode/`)

**`SIRSEIRCompatibleModel`** — `einn_multimodel/ode/sir_seir_compatible_model.py`  
A SIR dinamikát a közös négyrekeszes SEIR állapottérben megjelenítő modell. **Ős:** `BaseODEModel`.

- `__init__(population_n, target_idx)` — Az objektum és közvetlen függőségeinek inicializálása.
- `init_params(param_dict)` — Az ODE nyers tanulható paramétereinek inicializálása kalibrált fizikai értékekből.
- `forward(states, params)` — Az epidemiológiai differenciálegyenlet-rendszer jobb oldalát számítja a kapott állapotokból és paraméterekből.
- `get_derivatives(states, detach_params)` — Analitikus ODE jobb oldal és fizikai paraméterek kiértékelése ODESolution formában.

**`SISModel`** — `einn_multimodel/ode/sis_model.py`  
Gyógyulás után a fogékonyságba visszatérő SIS rendszer. **Ős:** `BaseODEModel`.

- `__init__(population_n, target_idx)` — Az objektum és közvetlen függőségeinek inicializálása.
- `init_params(param_dict)` — Az ODE nyers tanulható paramétereinek inicializálása kalibrált fizikai értékekből.
- `forward(states, params)` — Az epidemiológiai differenciálegyenlet-rendszer jobb oldalát számítja a kapott állapotokból és paraméterekből.
- `get_derivatives(states, detach_params)` — Analitikus ODE jobb oldal és fizikai paraméterek kiértékelése ODESolution formában.

#### Veszteségfüggvények (`einn_multimodel/loss/`)

**`EINNLoss`** — `einn_multimodel/loss/einn_loss.py`  
Fázisspecifikus célfüggvény kiszámítása az előállított állapotokból és deriváltakból. **Ős:** `nn.Module`.

- `__init__(config, models, scaling_stats)` — Az objektum és közvetlen függőségeinek inicializálása.
- `_zero(reference)` — A megfelelő eszközön és gráfban elhelyezkedő nullás loss-tenzort hoz létre.
- `calc_data_loss(states, targets)` — A becsült célváltozó és a referencia közötti MSE.
- `calc_aux_loss(states, aux_targets)` — Becsült és referenciaként kapott teljes állapotgörbe eltérése.
- `calc_ode_loss(ds_dt_nn, ds_dt_ode)` — A neurális és az ODE által adott időderiváltak eltérése.
- `calc_monotonicity_loss(ds_dt, inc_indices, dec_indices)` — A kijelölt állapotváltozók monotonitássértéseinek büntetése.
- `calc_parameter_smoothness_loss(params)` — A fizikai paraméterek egymást követő időpontok közötti változását bünteti.
- `calc_knowledge_distillation_loss(target, prediction)` — Két, azonos reprezentációban értelmezett cél- vagy látens tenzor eltérése.
- `calc_ic_loss(states, t, initial_states)` — A t=0 kezdeti becslés eltérése az ismert kezdeti állapottól.
- `_monotonicity_by_assumption(derivatives, labels)` — A címke által meghatározott rekeszváltozók monotonitását értékeli.
- `forward(phase_context, network_outputs)` — A többmodell-fázisfüggő fizikai, KD, IC és SupCon súlyozott veszteségek összeállítása.

**`SupConLoss`** — `einn_multimodel/loss/supcon_loss.py`  
A maszkolt időpontokon értékelt felügyelt kontrasztív veszteség. **Ős:** `nn.Module`.

- `__init__(temperature)` — Az objektum és közvetlen függőségeinek inicializálása.
- `_loss_2d(features, labels)` — Egyetlen időpillanat valid mintái között supervised contrastive veszteséget számol.
- `forward(features, labels, mask)` — Maszkonként és időpontonként kiszámítja, majd összegzi a supervised contrastive veszteséget.

#### Tanítás, deriválás és fázisoptimalizálás (`einn_multimodel/training/`)

**`BasePhaseOptimizer`** — `einn_multimodel/training/base_phase_optimizer.py`  
Egy tanítási fázis általános lépése és absztrakt paraméterkijelölése. **Ős:** `ABC`.

- `__init__(models, config, engine, loss_calculator)` — Az objektum és közvetlen függőségeinek inicializálása.
- `_init_optimizer()` — Az adott fázis Adam-optimalizálójának és paramétercsoportjainak kialakítása.
- `_set_trainable(module, trainable)` — Modulonként állítja a paraméterek requires_grad állapotát.
- `prepare_network_states()` — Az adott fázis szerint befagyasztja vagy engedélyezi a modulok frissítését.
- `apply_grad_clip()` — Segédmetódus a gradiensnormák levágásához, de a jelenlegi `step()` nem hívja (ki van kommentelve).
- `step(context)` — Egy tanítási lépés vagy korai leállítási feltétel kiértékelése, az adott osztálynak megfelelően.

**`EINNForwardEngine`** — `einn_multimodel/training/einn_forward_engine.py`  
Time/Feature forward, autograd- és ODE-deriváltak, fázisspecifikus tenzorok. **Ős:** `nincs deklarált ősosztály`.

- `__init__(train_config, scaling_stats)` — Az objektum és közvetlen függőségeinek inicializálása.
- `_get_jacobian_rows(outputs, inputs)` — Az output egyes koordinátáinak bemenet szerinti gradienssorait adja.
- `_compute_empirical_derivatives(outputs, time_tensor)` — Autograd segítségével a teljes kimenet idő szerinti deriváltját számolja.
- `_compute_feature_gradient_trick(states, embedding, de_dt)` — Output-Jacobi és Time-beágyazás derivált szorzatából Feature-deriváltközelítést készít.
- `_labels(context)` — A minibatch megfelelő modellcímkéjét választja az útválasztáshoz.
- `_route_time_modules(models, labels, t)` — A batch mintáit modellcímke szerint a megfelelő Time-modulhoz rendeli.
- `_route_ode_models(models, labels, states_real, detach_params)` — A fizikai deriváltat mintánként a megfelelő ODE-modellben értékeli.
- `_enforce_dummy_states(states_normalized, labels, models, aux_mean, aux_std)` — A közös állapottérhez felvett, fizikailag nem használt rekeszeket kezeli.
- `forward(context)` — Címkék szerinti Time/ODE útválasztás, közös Feature forward és deriváltak.

**`EINNTrainer`** — `einn_multimodel/training/einn_trainer.py`  
Fázisok, minibatch-ek, ismétlések, korai leállítás és naplózás koordinátora. **Ős:** `nincs deklarált ősosztály`.

- `__init__(models, config, scaling_stats)` — Az objektum és közvetlen függőségeinek inicializálása.
- `_make_dataloader(dataset, batch_size)` — Batch DataLoader-t hoz létre, szükség esetén kiegyensúlyozó samplerrel.
- `train(dataset, epochs, batch_size)` — Négyfázisú tanítás külön true/assumed label adatúttal és metrikagyűjtéssel.
- `_run_single_rep(phase_optimizer, phase_num, rep, total_reps, epoch, dataloader)` — Egy adott fázis teljes minibatch-sorozatát végrehajtja és TrainingMetrics objektumot ad.

**`Phase1Optimizer`** — `einn_multimodel/training/phase_optimizers/phase_1_optimizer.py`  
Az első tanítási fázis paramétercsoportja. **Ős:** `BasePhaseOptimizer`.

- `_init_optimizer()` — Az adott fázis Adam-optimalizálójának és paramétercsoportjainak kialakítása.
- `prepare_network_states()` — Az adott fázis szerint befagyasztja vagy engedélyezi a modulok frissítését.

**`Phase2Optimizer`** — `einn_multimodel/training/phase_optimizers/phase_2_optimizer.py`  
A második tanítási fázis paramétercsoportja. **Ős:** `BasePhaseOptimizer`.

- `_init_optimizer()` — Az adott fázis Adam-optimalizálójának és paramétercsoportjainak kialakítása.
- `prepare_network_states()` — Az adott fázis szerint befagyasztja vagy engedélyezi a modulok frissítését.

**`Phase3Optimizer`** — `einn_multimodel/training/phase_optimizers/phase_3_optimizer.py`  
A harmadik tanítási fázis paramétercsoportja. **Ős:** `BasePhaseOptimizer`.

- `_init_optimizer()` — Az adott fázis Adam-optimalizálójának és paramétercsoportjainak kialakítása.
- `prepare_network_states()` — Az adott fázis szerint befagyasztja vagy engedélyezi a modulok frissítését.

**`Phase4Optimizer`** — `einn_multimodel/training/phase_optimizers/phase_4_optimizer.py`  
A negyedik tanítási fázis paramétercsoportja. **Ős:** `BasePhaseOptimizer`.

- `_init_optimizer()` — Az adott fázis Adam-optimalizálójának és paramétercsoportjainak kialakítása.
- `prepare_network_states()` — Az adott fázis szerint befagyasztja vagy engedélyezi a modulok frissítését.

#### Inferencia és kiértékelés (`einn_multimodel/inference/`)

**`EINNEvaluator`** — `einn_multimodel/inference/einn_evaluator.py`  
Predikció és a megtanult reprezentációk numerikus kiértékelése. **Ős:** `nincs deklarált ősosztály`.

- `__init__(models, device)` — Az objektum és közvetlen függőségeinek inicializálása.
- `evaluate(x_test, future_t, scaling_stats, target_idx, true_target_trajectory, t_end, true_model_label, assumed_model_label)` — Teszthalmazbeli predikció és látens reprezentáció kiértékelése modellcímkékkel.
- `evaluate_embedding_separation(embeddings, labels, n_neighbors)` — A látens reprezentációk elkülönülését és szomszédsági szerkezetét számszerűsíti.

**`FeatureOnlyEvaluator`** — `einn_multimodel/inference/feature_only_evaluator.py`  
Multimodelles Feature-inferencia, közös PCA, trajektória-geometria és mentett jelentés. **Ős:** `nincs deklarált ősosztály`.

- `__init__(models, dataset, metrics, scaling_stats, device, output_dir, target_scaler)` — Az objektum és közvetlen függőségeinek inicializálása.
- `scale_time(t)` — Fizikai időpontokat a tanításkor használt normalizált koordinátákba képezi.
- `clean_target_physical(index)` — A teszt célgörbéjét visszaalakítja az eredeti epidemiológiai mértékegységbe.
- `get_time_module_for_label(true_id)` — A címkéhez tartozó Time-modult választja ki a ModuleDict-ből.
- `collect_full_trajectories(all_trajectories)` — Az összes kijelölt teszttrajektória látens pályáját közös elemzéshez összegyűjti.
- `evaluate_hausdorff_test_embeddings()` — A látens pályák közötti kétirányú legközelebbi-szomszéd és Hausdorff statisztikákat számolja.
- `evaluate_prefix_on_trajectory(dataset_idx, t_end)` — Egy tesztgörbe egyetlen megfigyelt prefixéből teljes horizontú Feature-predikciót készít.
- `fit_shared_pca_for_phase_results(phase_results)` — A vizsgált megfigyelési ablakok beágyazásain közös PCA-bázist illeszt.
- `plot_multimodel_generalization_4x4(*args, **kwargs)` — Az ábrázolást delegálja a külön MultiModelPlotter osztálynak.
- `plot_joint_latent_space_hausdorff(*args, **kwargs)` — A közös teszt-látens tér grafikus jelentését a MultiModelPlotterre bízza.
- `generate_multimodel_window_reports()` — Megfigyelési ablakonként mentett többmodelles diagnosztikákat készít.
- `generate_all_reports()` — A teljes held-out kiértékelést és az összes jelentés mentését koordinálja.

**`InferenceEngine`** — `einn_multimodel/inference/inference_engine.py`  
A Feature és Output modul felhasználásával történő inferencia. **Ős:** `nincs deklarált ősosztály`.

- `__init__(models)` — Az objektum és közvetlen függőségeinek inicializálása.
- `predict_future(historical_x, historical_x_mask, future_t, scaling_stats, assumed_model_label, true_model_label)` — A megfigyelt prefix és a megadott valódi/assumed modellcímke szerinti Feature-predikció.
- `_enforce_physical_dummy_states(states, model_labels)` — Inferencia közben kényszeríti a mesterséges állapotkoordináták fizikai értelmét.
- `_set_eval_mode()` — Az érintett modulokat eval módba helyezi.

**`TrainingPostProcessor`** — `einn_multimodel/inference/training_post_processor.py`  
Súlyok, skálázók és tanítási metrikák szerializálása. **Ős:** `nincs deklarált ősosztály`.

- `__init__(output_dir)` — Az objektum és közvetlen függőségeinek inicializálása.
- `save_models(models, prefix)` — Modulonkénti PyTorch state_dict-ek mentése.
- `save_scaling_stats(scaling_stats, filename)` — A tanító skálázási statisztikák mentése.
- `save_metrics(metrics, filename)` — Fázisonkénti tanítási metrikák kiírása.

### 11.3. `EINNRunner` és fájlszintű komponensek

**`EINNRunner`** — `einn_runner.py`. Az `__init__(output_dir, model_cfg, train_cfg, seed)` beállítja a konfigurációt, magot és `TrainingPostProcessor` példányt. A `train_and_save(dataset, scaling_stats, model_type, target_idx, param_calibration, epochs, batch_size)` összeállítja a modelleket, futtatja az egymodelles trénert, majd menti a súlyokat, metrikákat és skálázókat. A jelenlegi, ajánlott CLI mindazonáltal a `entry_points.run_experiment` — nem az `einn_runner.py` közvetlen futtatása.

**Fájlszintű függvények:** Az `einn.analysis.saved_single_loader` tartalmazza a `load_experiment()`, `find_runs()` és az `_choose_file()`, `_load_completed()`, `_load_temporary()`, `_cosine()`, `_procrustes()` segédfüggvényeket; ezek a mentett jelentést és a belső diagnosztikákat állítják vissza. Az `einn_multimodel.model.model_labels` egy `validate_model_registry()` függvényt és a `MODEL_TO_ID` / `ID_TO_MODEL` nyilvántartást biztosít.

A három `experiments/*.py` fájl egyes speciális függvényei a következők: `single_model_experiment`: `select_device`, `make_data_cache_dir`, `create_model`, `load_training_feature_scaler`, `paired_cosine_similarity`, `extract_embeddings`, `evaluate_prefix`, `fit_shared_pca`, `json_write`, `save_completed_experiment`, `run_generalization_experiment`, `main`; `dual_inference_experiment`: `run_sir_dual_inference_experiment`; `multi_model_experiment`: `paired_cosine_similarity`, `hausdorff_statistics`, `extract_embeddings`, `reset_seeds`, `run_experiment`.

## 12. Reprodukálhatóság, ellenőrzések és ismert korlátok

### 12.1. Minimális környezet és ellenőrzés

A projekt gyökeréből, a megfelelő virtuális környezetben:

```bash
python -m pip install -r requirements.txt
python -m compileall -q einn einn_multimodel experiments entry_points
python -m unittest discover -s tests -v
python -m entry_points.run_experiment --experiment all --dry-run
```

Amennyiben a külön rendelkezésre álló `smoke_test_all_einn.py` már a repository gyökerében van, a teljes **11 konfigurációs** gyors működési vizsgálat elindítható:

```bash
python smoke_test_all_einn.py --device cuda:1
```

A korábbi szerveroldali ellenőrzésben mind a 11 konfiguráció sikeresen lefutott a rövidített tanítási és ábra-előállítási útvonalon. Ez **technikai integrációs teszt**, nem az előrejelzési pontosság vagy a látens tér tudományos érvényességének bizonyítéka.