# Implementációs diagram és leírása


<img alt="einn_implementation drawio(1)" src="https://github.com/user-attachments/assets/be9e8e7e-1381-401d-b046-70b27e74d4a9" />

Jelölés az ábrákhoz:
- Szaggatott nyíl (A --> B): Az `A` osztáylból a `B` osztályba pontosan akkor mutat szaggatott nyíl, ha az `A` osztály példányosításra kerül a `B` osztályban.
- Folytonos nyíl (A -> B): Az `A` osztály az öröklődés során a `B` ősosztályból származik.

## Struktúra
* einn
    * core:
        * einn_runner.py
    * data:
        * data_preprocessor.py
    * models:
        * base_neural_network.py
        * time_module.py
        * feature_module.py
        * output_module.py
        * einn_builder.py
    * ode_models:
        * base_ode_model.py
        * seirm_model.py
    * losses:
        * einn_loss_calculator.py
    * training:
        * einn_forward_engine.py
        * base_phase_optimizer.py
        * phase_one_optimizer.py
        * phase_two_optimizer.py
        * phase_three_optimizer.py
        * phase_four_optimizer.py
        * einn_trainer.py
    * inference:
        * inference_engine.py

## Az EINN algoritmus legfontosabb paraméterei

Bemeneti adatok:

* `X: torch.Tensor`: A megfigyelt, zajos szintetikus idősorok tenzora ($1 \times N \times d_x$ dimenzióval)
* `y: torch.Tensor`: A célváltozó (pl. halálozás) tenzora ($1 \times N \times 1$ dimenzióval)
* `t: torch.Tensor`: A diszkrét időlépéseket tartalmazó vektor ($1 \times N \times 1$ dimenzióval)

Példa a `EINNBuilder` és az `EINNTrainer` konfigurációs argumentumára (`config`) (ezt lehet egy `.json` fájlban kellene tárolni):

```python
config = {
    'd_x': 10, # Bemeneti feature-ök száma (pl. zajszintek száma)
    'd_e': 20, # Beágyazás dimenziója
    'd_s': 5,  # ODE állapotok száma (SEIRM = 5)
    'd_p': 4,  # ODE paraméterek száma (SEIRM = 4)
    'learning_rate': 0.001,
    'epochs_per_phase': 100,
    'loss_weights': {
        'data_T': 1.0,
        'data_F': 1.0,
        'aux': 0.1,
        'ode_T': 10.0,
        'ode_F': 10.0,
        'mono': 1.0,
        'param': 0.001,
        'kd_target': 1.0,
        'kd_emb': 5.0
    }
}

```

## Osztályok, metódusok részletezése

### 1. Modellek (`models` mappa)
* `BaseNeuralNetwork` (absztrakt ősosztály):
Minden neurális modul ősosztálya.
    * `freeze_parameters():` Végigiterál a hálózat paraméterein, és beállítja a `requires_grad = False` értéket.
    * `unfreeze_parameters()`: Beállítja a paraméterekre a `requires_grad=True` értéket
    * `set_train_mode()` / `set_eval_mode()`: A PyTorch beépített `train()` és `eval()` metódusainak absztrakciója.

* TimeModule (öröklődik a `BaseNeuralNetwork`-ből)
    * `apply_fourier_mapping(t: torch.Tensor) -> torch.Tensor`: Elvégzi az idővektor spektrális kiterjesztését a rögzített Gauss mátrixszal. Bemenet: $t$, Kimenet: $\Gamma(t)$.
    * `forward(t: torch.Tensor) -> torch.Tensor`: A hálózat fő forward ága. Futtatja a Fourier mappinget, majd átengedi az MLP rétegeken. Kimenet: $\mathbf{e}_t$.

* `FeatureModule` (öröklődik a `BaseNeuralNetwork`-ből):
    * `encode(X: torch.Tensor) -> torch.Tensor`: A GRU és Attention rétegek futtatása. Kimenet: $\mathbf{h}$ kontextusvektor.
    * `decode(h: torch.Tensor, t: torch.Tensor) -> torch.Tensor`: A Decoder GRU futtatása a kontextusból indulva az adott időlépésekre. Kimenet: $\mathbf{e}\_t^F$.
    * `forward(X: torch.Tensor, t: torch.Tensor) -> torch.Tensor`: Futtatja az `encode`-ot, majd a `decode`-ot.

* `OutputModule` (öröklődik a `BaseNeuralNetwork`-ből):
    * `forward(e: torch.Tensor) -> torch.Tensor`: A beágyazást (akár $\mathbf{e}\_t$, akár $\mathbf{e}\_t^F$) átengedi a megosztott MLP rétegeken. Kimenet: $\mathbf{s}\_t$ (vagy $\mathbf{s}\_t^F$).

* `EINNBuilder`: (Ennek az osztálynak a feladata az összes tanulható paraméterrel rendelkező objektum létrehozása)
    * `build_einn() -> dict`: Példányosítja a neurális hálózatok osztályait (`TimeModule`, `FeatureModule` és `OutputModule`) és az ODE modelleket (pl. `SEIRMModel`) a konfiguráció alapján, majd visszatér velük egy dictionary-ben. 


### 2. ODE (`ode_models` mappa)

* `BaseODEModel` (absztrakt ősosztály):
    * `get_derivatives(states: torch.Tensor, params: torch.Tensor) -> torch.Tensor`: Absztrakt metódus az ODE deriváltak számítására.

* `SEIRMModel` (öröklődik a `BaseODEModel`-ből):
    * `bound_parameters(raw_params: torch.Tensor) -> torch.Tensor`: Paraméterek korlátozása [tanh trükkel](https://github.com/epi-data-driven-projects/einn_latent_space_analysis/wiki/EINN#tanh-tr%C3%BCkk), hogy a [0,1] tartományban maradjanak.
    * `get_derivatives(states: torch.Tensor, params: torch.Tensor) -> torch.Tensor`: Kiszámolja a $dS/dt, dE/dt, \dots$ analitikus értékeket a SEIRM egyenletek alapján. Bemenet: aktuális rekeszállapotok és az időfüggő $\Omega_t$ paraméterek. Kimenet: az analitikus derivált tenzor.

_Megjegyzés: A későbbiek során, ha az algoritmust kiterjesztjük, a különböző járványmodelleknek (pl. SIR, SEIR) további osztályok lesznek létrehozva, melyek szintén a `BaseODEModel`-ből öröklődnek._

### 3. Veszteségfüggvények (`losses` mappa)
* `EINNLossCalculator`:
    * **Attribútumok (Állapot):** Inicializáláskor (`__init__`) eltárolja a `config` dictionary-ből a veszteségfüggvények súlyait (`loss_weights`), megkapja a referenciát az ODE modellre (`SEIRMModel`), valamint az inverz transzformációhoz szükséges skálázó objektumokat (`scalers`).
    * **Metódusok:**
        * `calc_data_loss(states: torch.Tensor, targets: torch.Tensor) -> torch.Tensor`: Kiszámolja a megfigyelt adatok és a predikciók közötti átlagos négyzetes hibát ($\mathcal{L}_{\textrm{data}}$).
        * `calc_aux_loss(states: torch.Tensor, aux_targets: torch.Tensor) -> torch.Tensor`: Kiszámolja a segédveszteséget az analitikus/numerikus ODE megoldáshoz viszonyítva ($\mathcal{L}_{\textrm{aux}}$).
        * `calc_ode_loss(ds_dt: torch.Tensor, states: torch.Tensor, params: torch.Tensor) -> torch.Tensor`: Kiszámolja a neurális hálózat deriváltja és az elméleti SEIRM derivált közötti eltérést ($\mathcal{L}_{\textrm{ODE}}$). Bemenetként a hálózat állapotait és az ODE paramétereket várja.
        * `calc_monotonicity_loss(ds_dt: torch.Tensor) -> torch.Tensor`: Kiszámolja az aszimmetrikus ReLU-alapú büntetést a biológiailag lehetetlen rekesz-növekedésekre ($\mathcal{L}^{\textrm{mono}}$).
        * `calc_parameter_smoothness_loss(params: torch.Tensor) -> torch.Tensor`: Minimalizálja az egymást követő időpontokhoz tartozó $\Omega_t$ ODE paraméterek közötti ugrásokat ($\mathcal{L}_{\textrm{param}}$).
        * `calc_knowledge_distillation_loss(s_t: torch.Tensor, s_t_F: torch.Tensor) -> torch.Tensor`: Kiszámolja a két modul (Time és Feature) állapotkimenetei közötti különbséget a tudástranszferhez ($\mathcal{L}_{\textrm{KD}}^{\textrm{target}}$).
        * `calculate_total_loss(phase: int, states_dict: dict) -> torch.Tensor`: Ez a központi metódus. Paraméterként megkapja az aktuális optimalizációs fázis azonosítóját (1, 2, 3 vagy 4), és a hálózatok által visszaadott állapotokat, deriváltakat. A fázisnak megfelelően meghívja a fenti specifikus loss-számító függvényeket, majd a súlyaikkal beszorozva összegzi őket, visszaadva az optimalizálónak a végső skalár `total_loss` értéket.

### 4. Tanítás (`training` mappa)

* `EINNForwardEngine`:
Ez az osztály fogja össze az autograd-ot igénylő bonyolult számításokat.
    * `forward_time_and_ode(t: torch.Tensor)`: Bekapcsolja a `requires_grad=True` flag-et a $t$-n, lefutatja a `TimeModule`-t és az `OutputModule`-t, majd az `autograd` segítségével kiszámolja a $\frac{d\mathbf{s}_t}{dt}$ és $\frac{d\mathbf{e}_t}{dt}$ értékeket.
    * `forward_gradient_feature(X: torch.Tensor, t: torch.Tensor)`: Lefuttatja a `FeatureModule`-t és `OutputModule`-t, kiszámolja a $\frac{d\mathbf{s}_t^F}{d\mathbf{e}_t^F}$ Jacobi-mátrixot autograd-dal, majd elvégzi a szorzást (láncszabály) a `forward_time_and_ode` által eltárolt $\frac{d\mathbf{e}_t}{dt}$ tenzorral.

* `BasePhaseOptimizer` (absztrakt ősosztály):
    * `prepare_network_states(modules: dict)`: Absztrakt metódus. Ennek feladata lefagyasztani és "kiolvasztani" a megfelelő hálózatokat az adott fázis szabályai szerint.
    * `step(data: dict) -> float`: Futtatja a fázis specifikus forward pass-okat, kiszámítja az aktív loss-okat, majd végrehajtja az `optimizer.step()` hívást.

* *Fázis Optimalizálók* (`PhaseOneOptimizer`, `PhaseTwoOptimizer`, `PhaseThreeOptimizer`, `PhaseFOurOptimizer`):
    * A `BasePhaseOptimizer` ősosztályból származnak. Például a `Phase4Optimizer.prepare_network_states()` metódusa lefuttatja a `freeze_parameters()`-t a `TimeModule`-on és `FeatureModule`-on, és csak az `OutputModule` (valamint az ODE paraméterek) paramétereit tartja aktívan. A `step()` metódusa meghívja az `EINNForwardEngine.forward_gradient_feature()`-t.

* `EINNTrainer`:
    * `setup_optimizers()`: Inicializálja a 4 darab PyTorch Adam optimalizálót a fázisokhoz.
    * `train()`: Ciklusonként meghívja a négy `PhaseOptimizer` `step()` metódusát a megadott epoch számnak megfelelően, biztosítva a fázisok sorendjét.

### 5. Előrejelzés és adatelőkészítés (`inference`, `data`, `core` mappák)

* `InferenceEngine` (`inference` mappa):
    * `predict(X: torch.Tensor, future_t: torch.Tensor) -> torch.Tensor`: Átállítja a hálózatokat `eval()` módba. Meghívja a `FeatureModule.forward()` és `OutputModule.forward()` metódusokat a megfigyelt adat és a jövőbeli időlépések alapján. Bemenet: $\mathcal{X}$, jövőbeli $t$. Kimenet: $\mathbf{s}_{future}^F$.

* `DataPreprocessor` (`data` mappa):
    * `scale_data(X: torch.Tensor, y: torch.Tensor)`: Elvégzi a Z-score skálázást(, és eltárolja a skálázó paramétereket ($\mu, \sigma$)).
    * `inverse_scale_predictions(s_future: torch.Tensor) -> torch.Tensor`: Visszaalakítja a előrejelzett normalizált eredményeket eredeti darabszámokra.

* `EINNRunner` (`core` mappa):
    * `run()`: 
        1. Példányosítja a `DataPreprocessor`-t és előkészíti az adatokat.
        2. Példányosítja a `EINNBuilder`-t, ami létrehozza a modulokat.
        3. Példányosítja az `EINNTrainer`-t és elindítja a 4 fázisú tanítást.
        4. A tanítás végén példányosítja az `InferenceEngine`-t, és kigenerálja a jövőbeli "inverz-skálázott" eredményeket.