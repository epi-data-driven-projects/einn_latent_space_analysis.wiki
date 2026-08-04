# Implementációs diagram és leírása

<img alt="einn_implementation drawio(3)" src="https://github.com/user-attachments/assets/c9e7189a-0388-4403-b274-1310d25c8f01" />

Segítség az ábrához:
- Szaggatott nyíl (A --> B): Az `A` osztályból a `B` osztályba pontosan akkor mutat szaggatott nyíl, ha az `A` osztály példányosításra kerül a `B` osztályban.
- Folytonos nyíl (A -> B): Az `A` osztály az öröklődés során a `B` ősosztályból származik.

## Struktúra
* `einn`:
    * `config`:
        * loss_weights.json
        * einn_config.py
    * `data`:
        * data_downloader.py
        * data_preprocessor.py
        * einn_dataset.py
    * `model`:
        * base_neural_network.py
        * time_module.py
        * feature_module.py
        * output_module.py
        * einn_builder.py
        * `interface`:
            * phase_context.py
            * ode_solution.py
            * training_metrics.py
    * `ode`:
        * base_ode_model.py
        * seirm_model.py
    * `loss`:
        * einn_loss.py
    * `training`:
        * einn_forward_engine.py
        * base_phase_optimizer.py
        * phase_one_optimizer.py
        * phase_two_optimizer.py
        * phase_three_optimizer.py
        * phase_four_optimizer.py
        * einn_trainer.py
    * `inference`:
        * inference_engine.py
        * training_post_processor.py
* einn_runner.py
* .gitignore
* README.md

## Az EINN algoritmus legfontosabb paraméterei

Bemeneti adatok:

* `X: torch.Tensor`: A megfigyelt, zajos szintetikus idősorok tenzora ($1 \times N \times d_x$ dimenzióval)
* `y: torch.Tensor`: A célváltozó (pl. halálozás) tenzora ($1 \times N \times 1$ dimenzióval)
* `t: torch.Tensor`: A diszkrét időlépéseket tartalmazó vektor ($1 \times N \times 1$ dimenzióval)

Példa a hiperparaméterek kezelésére, az `EINNConfig` dataclass fogja össze őket.

```python
from dataclasses import dataclass

@dataclass
class EINNConfig:
    d_x: int = 10         # Bemeneti feature-ök száma
    d_e: int = 20         # Beágyazás dimenziója
    d_s: int = 5          # ODE állapotok száma
    d_p: int = 4          # ODE paraméterek száma
    learning_rate: float = 0.001
    epochs_per_phase: int = 100
    loss_weights: dict = None

```

A veszteségfüggvények súlyai a `config` mappabeli `.json` fájlban találhatóak.


## Osztályok, metódusok részletezése

### 0. Adatstruktúrák és interfészek (`model/interface` mappa)
Az adatok és állapotok tiszta átadására `@dataclass` alapú objektumokat használunk.

* `PhaseContext`: Tartalmazza az éppen aktuális fázis állapotát. Ezt az objektumot kapják meg a fázis-optimalizálók (`BasePhaseOptimizer`) és a veszteségfüggvény-kalkulátor (`EINNLoss`). 
    * `phase_num: int`: Az aktuális optimalizációs fázis azonosítója (1, 2, 3 vagy 4).
    * `epoch: int`: Az aktuális tanítási ciklus (epoch) száma.
    * `X: torch.Tensor`: A bemeneti, zajos megfigyelések tenzora (az aktuális batch).
    * `y: torch.Tensor`: A célváltozó (pl. halálozás) tenzora.
    * `t: torch.Tensor`: A kiértékelendő idővektor.
    * `aux_targets: torch.Tensor`: Az "ideális trajektóriák" tenzora a kezdeti mankóhoz.
    * `models: dict`: Az `EINNBuilder` által legenerált neurális és ODE modellek referenciáit tartalmazó dictionary.
* `ODESolution`: Az ODE modellek kimeneti interfésze. 
    * `ds_dt: torch.Tensor`: A rekeszállapotok (S, E, I, R, M) idő szerinti analitikus deriváltjait tartalmazó tenzor.
    * `params: torch.Tensor`: A fizikai korlátok közé szorított ($\tanh$ trükkel kezelt) időfüggő ODE paraméterek ($\Omega_t$).
    * `t: torch.Tensor`: A számításhoz tartozó idővektor.
* `TrainingMetrics`: Az epoch-onkénti veszteségértékeket tároló adatstruktúra.
    * `epoch: int`: Az iteráció száma.
    * `phase: int`: Az aktuális fázis száma.
    * `total_loss: float`: Az optimalizáló által használt összesített, súlyozott végső veszteség.
    * `loss_data_T: float`
    * `loss_data_F: float`
    * `loss_aux: float`
    * `loss_ode_T: float`
    * `loss_ode_F: float`
    * `loss_mono: float`
    * `loss_param: float`
    * `loss_kd_target: float`
    * `loss_kd_emb: float`

### 1. Modellek (`model` mappa)
* `BaseNeuralNetwork` (absztrakt ősosztály, öröklődik a `torch.nn.Module`-ból):
Minden neurális modul ősosztálya.
    * `freeze_parameters():` Végigiterál a hálózat paraméterein, és beállítja a `requires_grad = False` értéket.
    * `unfreeze_parameters()`: Beállítja a paraméterekre a `requires_grad=True` értéket
    * `set_train_mode()` / `set_eval_mode()`: A PyTorch beépített `train()` és `eval()` metódusainak absztrakciója.

* `TimeModule` (öröklődik a `BaseNeuralNetwork`-ből)
    * `apply_fourier_mapping(t: torch.Tensor) -> torch.Tensor`: Elvégzi az idővektor spektrális kiterjesztését a rögzített Gauss mátrixszal.
        * Bemenet: $t$,
        * Kimenet: $\Gamma(t)$.
    * `forward(t: torch.Tensor) -> torch.Tensor`: A hálózat fő forward ága. Futtatja a Fourier mappinget, majd átengedi az MLP rétegeken. 
        * Kimenet: $\mathbf{e}_t$.

* `FeatureModule` (öröklődik a `BaseNeuralNetwork`-ből):
    * `encode(X: torch.Tensor) -> torch.Tensor`: A GRU és Attention rétegek futtatása. 
        * Kimenet: $\mathbf{h}$ kontextusvektor.
    * `decode(h: torch.Tensor, t: torch.Tensor) -> torch.Tensor`: A Decoder GRU futtatása a kontextusból indulva az adott időlépésekre. 
        * Kimenet: $\mathbf{e}\_t^F$.
    * `forward(X: torch.Tensor, t: torch.Tensor) -> torch.Tensor`: Futtatja az `encode`-ot, majd a `decode`-ot.

* `OutputModule` (öröklődik a `BaseNeuralNetwork`-ből):
    * `forward(e: torch.Tensor) -> torch.Tensor`: A beágyazást (akár $\mathbf{e}\_t$, akár $\mathbf{e}\_t^F$) átengedi a megosztott MLP rétegeken. 
        * Kimenet: $\mathbf{s}\_t$ (vagy $\mathbf{s}\_t^F$).

* `EINNBuilder`: (Ennek az osztálynak a feladata az összes tanulható paraméterrel rendelkező objektum létrehozása)
    * `build_einn(config: EINNConfig) -> dict`: Példányosítja a neurális hálózatok osztályait (`TimeModule`, `FeatureModule` és `OutputModule`) és az ODE modelleket (pl. `SEIRMModel`) a konfiguráció alapján
        * Kimenet: modulokat tartalmazó dictionary 


### 2. ODE (`ode` mappa)

* `BaseODEModel` (absztrakt ősosztály):
    * `get_derivatives(states: torch.Tensor, params: torch.Tensor) -> ODESolution`: Absztrakt metódus az ODE deriváltak számítására.
        * Kimenet: egy `ODESolution` dataclass

* `SEIRMModel` (öröklődik a `BaseODEModel`-ből):
    * `bound_parameters(raw_params: torch.Tensor) -> torch.Tensor`: Paraméterek korlátozása [tanh trükkel](https://github.com/epi-data-driven-projects/einn_latent_space_analysis/wiki/EINN#tanh-tr%C3%BCkk), hogy a [0,1] tartományban maradjanak.
    * `get_derivatives(states: torch.Tensor, params: torch.Tensor) -> ODESolution`: Kiszámolja a $dS/dt, dE/dt, \dots$ analitikus értékeket a SEIRM egyenletek alapján.
        * Bemenet: aktuális rekeszállapotok és az időfüggő $\Omega_t$ paraméterek.
        * Kimenet: egy `ODESolution` adatcsomagot ad vissza, amely tartalmazza a derivált tenzort és a kiértékelt paramétereket

_Megjegyzés: A későbbiek során, ha az algoritmust kiterjesztjük, a különböző járványmodelleknek (pl. SIR, SEIR) további osztályok lesznek létrehozva, melyek szintén a `BaseODEModel`-ből öröklődnek._

### 3. Veszteségfüggvények (`loss` mappa)
* `EINNLoss` (öröklődik a `torch.nn.Module`-ból):
    * Attribútumok: Inicializáláskor `(__init__(config: EINNConfig, ode_model: BaseODEModel, scalers: dict))` megkapja a teljes konfigurációs objektumot.
    * Metódusok:
        * `calc_data_loss(states: torch.Tensor, targets: torch.Tensor) -> torch.Tensor`: Kiszámolja a megfigyelt adatok és a predikciók közötti átlagos négyzetes hibát ($\mathcal{L}_{\textrm{data}}$).
        * `calc_aux_loss(states: torch.Tensor, aux_targets: torch.Tensor) -> torch.Tensor`: Kiszámolja a segédveszteséget az analitikus/numerikus ODE megoldáshoz viszonyítva ($\mathcal{L}_{\textrm{aux}}$).
        * `calc_ode_loss(ds_dt: torch.Tensor, states: torch.Tensor, params: torch.Tensor) -> torch.Tensor`: Kiszámolja a neurális hálózat deriváltja és az elméleti SEIRM derivált közötti eltérést ($\mathcal{L}_{\textrm{ODE}}$). Bemenetként a hálózat állapotait és az ODE paramétereket várja.
        * `calc_monotonicity_loss(ds_dt: torch.Tensor) -> torch.Tensor`: Kiszámolja az aszimmetrikus ReLU-alapú büntetést a biológiailag lehetetlen rekesz-növekedésekre ($\mathcal{L}^{\textrm{mono}}$).
        * `calc_parameter_smoothness_loss(params: torch.Tensor) -> torch.Tensor`: Minimalizálja az egymást követő időpontokhoz tartozó $\Omega_t$ ODE paraméterek közötti ugrásokat ($\mathcal{L}_{\textrm{param}}$).
        * `calc_knowledge_distillation_loss(s_t: torch.Tensor, s_t_F: torch.Tensor) -> torch.Tensor`: Kiszámolja a két modul (Time és Feature) állapotkimenetei közötti különbséget a tudástranszferhez ($\mathcal{L}_{\textrm{KD}}^{\textrm{target}}$).
        * `forward(phase_context: PhaseContext, states_dict: dict) -> torch.Tensor`: A megkapott `PhaseContext` alapján dönti el, mely veszteségkomponenseket kell súlyozva összeadni
            * Kimenet: teljes veszteség (skalár)

### 4. Tanítás (`training` mappa)

* `EINNForwardEngine`:
Ez az osztály fogja össze az autograd-ot igénylő bonyolult számításokat.
    * Attribútumok: Inicializáláskor megkapja és eltárolja a `models` dictionary-t, hogy hívni tudja a hálózatok `forward` metódusait.
    * `forward_time_and_ode(t: torch.Tensor)`: Bekapcsolja a `requires_grad=True` flag-et a $t$-n, lefutatja a `TimeModule`-t és az `OutputModule`-t, majd az `autograd` segítségével kiszámolja a $\frac{d\mathbf{s}_t}{dt}$ és $\frac{d\mathbf{e}_t}{dt}$ értékeket.
    * `forward_gradient_feature(X: torch.Tensor, t: torch.Tensor)`: Lefuttatja a `FeatureModule`-t és `OutputModule`-t, kiszámolja a $\frac{d\mathbf{s}_t^F}{d\mathbf{e}_t^F}$ Jacobi-mátrixot autograd-dal, majd elvégzi a szorzást (láncszabály) a `forward_time_and_ode` által eltárolt $\frac{d\mathbf{e}_t}{dt}$ tenzorral.

* `BasePhaseOptimizer` (absztrakt ősosztály):
    * `prepare_network_states(context: PhaseContext)`: Absztrakt metódus. Ennek feladata lefagyasztani és "kiolvasztani" a megfelelő hálózatokat az átadott "szabályok" szerint.
    * `step(context: PhaseContext) -> float`: Futtatja a fázisspecifikus forward pass-okat, kiszámítja az aktív loss-okat, majd végrehajtja az `optimizer.step()` hívást.

* *Fázis Optimalizálók* (`PhaseOneOptimizer`, `PhaseTwoOptimizer`, `PhaseThreeOptimizer`, `PhaseFourOptimizer`):
    * A `BasePhaseOptimizer` ősosztályból származnak. Például a `PhaseFourOptimizer.prepare_network_states()` metódusa lefuttatja a `freeze_parameters()`-t a `TimeModule`-on és `FeatureModule`-on, és csak az `OutputModule` (valamint az ODE paraméterek) paramétereit tartja aktívan. A `step()` metódusa meghívja az `EINNForwardEngine.forward_gradient_feature()`-t.

* `EINNTrainer`:
    * `__init__(models: dict, scalers: object, config: EINNConfig)`: Eltárolja a modelleket, majd ezekből példányosítja az EINNForwardEngine-t, az EINNLoss-t és a fázisoptimalizálókat.
    * `setup_optimizers()`: Inicializálja a 4 darab PyTorch Adam optimalizálót, rácsatlakoztatva őket a megfelelő modellek tanulható paramétereire.
    * `train(dataset: EINNDataset, config: EINNConfig)`: Ciklusonként meghívja a négy `PhaseOptimizer` `step()` metódusát a megadott epoch számnak megfelelően, biztosítva a fázisok sorendjét. Minden iterációban ő állítja össze az adatokat tartalmazó `PhaseContext` objektumot, és adja át a megfelelő fázis `step()` metódusának.

### 5. Előrejelzés és adatelőkészítés (`inference`, `data` mappák)

* `InferenceEngine` (`inference` mappa):
    * Attribútumok: Inicializáláskor megkapja a betanított `models` dictionary-t, hogy hozzáférjen a `FeatureModule`-hoz és az `OutputModule`-hoz.
    * `predict(X: torch.Tensor, future_t: torch.Tensor) -> torch.Tensor`: Átállítja a hálózatokat `eval()` módba. Meghívja a `FeatureModule.forward()` és `OutputModule.forward()` metódusokat a megfigyelt adat és a jövőbeli időlépések alapján. Bemenet: $\mathcal{X}$, jövőbeli $t$. 
        * Kimenet: $\mathbf{s}_{future}^F$.

* `DataDownloader` (`data` mappa): Technikai osztály, amely felelős a nyers (szintetikus vagy valós) adathalmazok letöltéséért, fájlból való beolvasásáért és alapszintű ellenőrzéséért.
* `EINNDataset` (öröklődik a `torch.utils.data.Dataset`-ből) (`data` mappa): Lehetővé teszi az adatok kompatibilitását a PyTorch `DataLoader` architektúrájával. Alapértelmezett esetben a teljes idősort egyetlen batchként adja vissza, de felépítése támogatja a csúszóablakos (sliding window) megközelítést is.

* `DataPreprocessor` (`data` mappa):
    * `scale_data(X: torch.Tensor, y: torch.Tensor, t: torch.Tensor)`: Elvégzi a Z-score skálázást az idősor(ok)on, az időt pedig $[0, 1]$ intervallumba skálázza (és eltárolja a paramétereket)
    * `inverse_scale_predictions(s_future: torch.Tensor) -> torch.Tensor`: Visszaalakítja az előrejelzett normalizált eredményeket eredeti darabszámokra.
    * `generate_aux_targets(t: torch.Tensor, ode_model: BaseODEModel) -> torch.Tensor`: Legenerálja a kezdeti mankóként szolgáló ideális ODE trajektóriát.

* `EINNRunner`:
    * `run()`: 
        1. Példányosítja a `DataDownloader`-t (nyers adat megszerzése).
        2. Példányosítja az `EINNBuilder`-t, ami a `config` alapján létrehozza a modelleket (beleértve az ODE modellt is).
        3. Példányosítja a `DataPreprocessor`-t, skálázza a nyers adatokat, és az ODE modell átadásával legenerálja az aux targeteket (ideális trajektóriák).
        4. Példányosítja az `EINNDataset`-et a már teljesen előkészített adatokkal.
        5. Példányosítja az `EINNTrainer`-t (átadva neki a modelleket és a scalereket) és lefuttatja a 4 fázisú tanítást.
        6. Példányosítja az `InferenceEngine`-t a jövőbeli becslésekhez.
        7. Meghívja a `TrainingPostProcessor`-t az eredmények aggregálására és lementésére.

* `TrainingPostProcessor`: 
    * Két fő feladata van:
        1. Adat aggregálása: Megkapja a tanítás során feltöltött `TrainingMetrics` dataclass-t és az inverz-skálázott előrejelzéseket, majd ezeket pl. Pandas DataFrame-ekké alakítja.
        2. Mentés: Lementi a tanított hálózatok súlyait, az előrejelzett idősorokat és a hiperparamétereket tartalmazó `EINNConfig` állapotát.
