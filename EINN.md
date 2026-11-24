# Az EINN algoritmus működése

A következőkben az EINN (Epidemiologically-Informed Neural Networks) algoritmus tanítási ciklusának részletes, leírása következik.

[Eredeti cikk](https://arxiv.org/pdf/2202.10446)
---

## Bevezetés

### Jelölések
*   $B$: A "kötegelt feldolgozási méret" (batch size). A gyakorlati implementáció során a folytonos idősort több ablakra bontjuk, így a hálózat egyszerre $B$ darab szekvenciát dolgoz fel.
*   $N$: A vizsgált idősor hossza. (Minden vizsgált szintetikus idősor hossza ugyanakkora)
*   $\Omega_t$: Adott $t$ időponthoz számolt ODE paraméterei
*   $d_x$: A bemeneti megfigyelések száma (pl. összesen hány idősort alkalmazunk).
*   $d_e$: A látens beágyazás (embedding) dimenziója ($d_e=20$).
*   $d_s$: Az elméleti ODE modell állapotainak száma (SEIRM esetén $d_s=5$).
*   $d_p$: A tanulható, időben változó ODE paraméterek száma (SEIRM esetén $d_p=4$) ($d_p = |\Omega_t|$).

*   $t \in \mathbb{R}^{B \times N \times 1}$: A min-max normalizációval $\tilde{t} \in \[0, 1\]$ intervallumba skálázott idővektor.
*   $\mathcal{X} \in \mathbb{R}^{B \times N \times d_x}$: A megfigyelt idősorok.
*   $\mathcal{Y} \in \mathbb{R}^{B \times N \times 1}$: A járványügyi célváltozó (pl. halálozás) normalizált megfigyelése.

Megjegyzés: Az EINN célja alapjvetően az, hogy valós idejű előrejelzést tudjon adni és ebben az esetben érdemes beállítani valamekkora $B$ értéket, azonban a mi esetünkben elég az, ha $B= 1$.

## A használt neurális hálózatok architektúrája

Definiáljuk a keretrendszert alkotó neurális hálózatok felépítését.

1.  *Time Modul* ($f\_{\textrm{time}}$): Ez a komponens egy MLP (Multilayer Perceptron) neurális hálózat. A bemeneti $t \in \mathbb{R}$ idő Fourier-transzformációja után a jel áthalad négy teljesen összekötött (fully connected) lineáris rétegen. A rejtett rétegek dimenziója 40, mielőtt egy 20 dimenziós kimeneti szűkületet érne el ($\mathbf{e}_t$). A nemlinearitást minden rejtett réteg után hiperbolikus tangens ($\tanh$) aktivációs függvények biztosítják.
    - Leképezés: $f\_{\textrm{time}}: \mathbb{R}^{B \times N \times 1} \rightarrow \mathbb{R}^{B \times N \times 20}$

<img alt="image" src="https://github.com/user-attachments/assets/f65abfec-eff4-48b6-8eab-cea893b71433" />

2.  *Feature Modul* ($f\_{\textrm{feat}}$): Ez a rész egy összetett Encoder-Decoder architektúrájú RNN (Recurrent Neural Network).
    *   Az Encoder egy kétrétegű, kétirányú kapuzott rekurrent egység (Bidirectional GRU (Gated Recurrent Unit)). Ez a hálózat feldolgozza az idősorokat ($\mathcal{X}$), majd a kimenetére egy Transformer-alapú self-attention réteg illeszkedik, ami egyetlen rögzített $h \in \mathbb{R}^{B \times 32}$ kontextusvektorba sűríti az információt.
    *   A Decoder egy egyrétegű, kétirányú GRU hálózat, amely a $h$ kontextusvektort inicializálási állapotként (hidden state) használva állítja elő a saját látens beágyazását. A Decoder kimenetén lineáris rétegek és $\tanh$ aktivációk formálják a végső 20 dimenziós reprezentációt ($\mathbf{e}_t^F$).
    * Leképezés: $f\_{\textrm{feat}}: \mathbb{R}^{B \times N \times d_x} \times \mathbb{R}^{B \times N \times 1} \rightarrow \mathbb{R}^{B \times N \times 20}$

<img alt="einn_feature_module" src="https://github.com/user-attachments/assets/8ea2cde1-c1ed-41ab-8081-0db8d6788650" />

3.  *Output Modul* ($g\_{\textrm{out}}$): Egy közös, megosztott súlyú MLP neurális hálózat, amely összeköti a fenti két modult az ODE állapotokkal. Ez négy előrecsatolt (feedforward) lineáris réteget tartalmaz, amely a 20 dimenziós bemenetet fokozatosan 40, majd a végén az $d_s$ (5) dimenziós állapottérre képezi le ($s_t$), a köztes lépéseknél $\tanh$ aktivációs függvényeket használva. 

<img alt="image" src="https://github.com/user-attachments/assets/6edf1a94-50fb-4625-9ce4-6e58783652f6" />


## A legfontosabb leképezések (forward passes)

A tanítás iterációs ciklusa négy alapvető leképezési lépésre (forward pass) épül. Jelöljük a Time Modult $f\_{\textrm{time}}(\cdot)$-al, a Feature Modult (Encoder-Decoder) $f\_{\textrm{feat}}(\cdot)$-tal, a közös Output Modult pedig $g_{\textrm{out}}(\cdot)$-tal. 

### Idő leképezése (Time forward)

Mivel a hálózatok (spektrális torzítás miatt) alacsony dimenziós bemenetekből nehezen tanulnak nagyfrekvenciás jelenségeket, az algoritmus először egy Fourier-transzformációt hajt végre. Ehhez definiálunk egy rögzített Gauss-mátrixot: $\mathbf{B}\_{\textrm{gauss}} \in \mathbb{R}^{20 \times 1}$

$$\Gamma(t) = [\sin(2\pi \cdot t \cdot \mathbf{B}\_{\textrm{gauss}}) || \cos(2\pi \cdot t \cdot \mathbf{B}\_{\textrm{gauss}})] \in \mathbb{R}^{B \times N \times 40}$$

(Ahol a $||$ operátor a tenzorok utolsó (`dim=-1`) dimenziója mentén történő konkatenációját jelöli, így a $20 + 20$ dimenzióból $40$ lesz.)

Ezt a kiterjesztett jelet az $f\_{\textrm{time}}$ MLP rétegei egy látens beágyazássá sűrítik, majd a $g\_{\textrm{out}}$ modul előállítja a fizikai állapotokat:

$$\mathbf{e}\_t = f\_{\textrm{time}}(\Gamma(t)) \in \mathbb{R}^{B \times N \times 20}$$
$$\mathbf{s}\_t = g\_{\textrm{out}}(\mathbf{e}\_t) \in \mathbb{R}^{B \times N \times 5}$$

### Analitikus gradiens számolása (ODE forward)

A neurális hálózatokba integrált autograd mechanizmus segítségével a kimeneti állapotok egzakt módon deriválhatók az idő bemenet szerint. Ezt az operátort $\nabla_t$-vel jelöljük:

$$\frac{d\mathbf{s}\_t}{dt} = \nabla_t \mathbf{s}\_t \in \mathbb{R}^{B \times N \times 5}$$
$$\frac{d\mathbf{e}\_t}{dt} = \nabla_t \mathbf{e}\_t \in \mathbb{R}^{B \times N \times 20}$$

### Adatvezérelt leképezés (Feature forward)

Az adatvezérelt $f\_{\textrm{feat}}$ ág a megfigyeléseket dolgozza fel:

1. Az adat ($\mathcal{X}$) áthalad az Encoderen és az Attention mechanizmuson, amely a múltbeli időablakot egy rögzített kontextusvektorrá ($\mathbf{h} \in \mathbb{R}^{B \times 32}$) aggregálja.
2. A Decoder a $\mathbf{h}$ kontextusból és a kiértékelendő $t$ időlépésekből generálja a Feature Modul beágyazását ($e\_t^F$).
3. Végül a megosztott $g\_{\textrm{out}}$ modul adja meg az állapotokat.

$$\mathbf{e}\_t^F = f\_{feat}(\mathcal{X}, t) \in \mathbb{R}^{B \times N \times 20}$$
$$\mathbf{s}\_t^F = g\_{out}(\mathbf{e}\_t^F) \in \mathbb{R}^{B \times N \times 5}$$

### A gradiens-illesztési transzformáció (Gradient feature forward)

Mivel a Feature Modul közvetlenül a zajos $\mathcal{X}$ adatból állítja elő az eredményt, a valós idő szerinti derivált nem definiálható explicit módon. A láncszabály értelmében azonban a hálózati rétegek belső parciális deriváltja kiszámítható:

$$ J = \frac{d\mathbf{s}\_t^F}{d\mathbf{e}\_t^F} \in \mathbb{R}^{B \times N \times 5 \times 20}$$

Ez a $J$ Jacobi-mátrix egy rögzített batch és rögzített $t$ esetén így néz ki:

$$
\mathbf{J}_t = \frac{\partial \mathbf{s}_t^F}{\partial \mathbf{e}_t^F} = 
\begin{bmatrix}
\frac{\partial S}{\partial (e\_t^F)\_1} & \frac{\partial S}{\partial (e\_t^F)\_2} & \dots & \frac{\partial S}{\partial (e\_t^F)\_{20}} \\
\frac{\partial E}{\partial (e\_t^F)\_1} & \frac{\partial E}{\partial (e\_t^F)\_2} & \dots & \frac{\partial E}{\partial (e\_t^F)\_{20}} \\
\frac{\partial I}{\partial (e\_t^F)\_1} & \frac{\partial I}{\partial (e\_t^F)\_2} & \dots & \frac{\partial I}{\partial (e\_t^F)\_{20}} \\
\frac{\partial R}{\partial (e\_t^F)\_1} & \frac{\partial R}{\partial (e\_t^F)\_2} & \dots & \frac{\partial R}{\partial (e\_t^F)\_{20}} \\
\frac{\partial M}{\partial (e\_t^F)\_1} & \frac{\partial M}{\partial (e\_t^F)\_2} & \dots & \frac{\partial M}{\partial (e\_t^F)\_{20}} 
\end{bmatrix}
$$

Ezt a belső (autograd által szolgáltatott) Jacobi-mátrixot megszorozva a Time Modul által korábban kiszámított $\frac{d\mathbf{e}_t}{dt}$ idő-deriválttal, egy analitikus becslést kapunk a Feature Modul "fizikai dinamikájára":

$$\frac{d\mathbf{s}\_t^F}{dt} \approx \sum_{k=1}^{20} \left( \frac{d\mathbf{s}\_t^F}{d(\mathbf{e}\_t^F)_k} \odot \frac{d(\mathbf{e}\_t)\_k}{dt} \right) \in \mathbb{R}^{B \times N \times 5}$$

ahol $k$ a 20 dimenziós beágyazási tér indexe (Az $(e\_t)\_k$​ jelöli az időalapú látens beágyazás $k$-adik skalár komponensét). A képletben szereplő szorzás elemnkénti szorzást ($\odot$) jelent a batch és a szekvencia dimenziók mentén, majd a láncszabály ezen a $20$ beágyazási dimenzión szummázza a szorzatokat (ami egyenértékű a tenzor utolsó dimenziója mentén vett skaláris szorzattal).

Megjegyzés: Itt kihasználtuk azt a feltételezést, hogy $\mathbf{e}_t \approx \mathbf{e}_t^F$.

## Veszteségfüggvények definiálása

Az alábbi veszteségfüggvények pontos képleteit itt nem részletezzük, az eredeti cikkben megtalálhatóak. Az $\mathcal{L}^{\textrm{mono}}$-n kívül mindenhol MSE van használva.
A teljes célfüggvény az alábbi komponensek súlyozott lineáris kombinációja (együtthatókat előre kell megadni):

*   **Adatillesztés ($\mathcal{L}\_{\textrm{data}}^{T}$, $\mathcal{L}\_{\textrm{data}}^{F}$):** A modell releváns dimenziója (halálozás) és a megfigyelt $\mathcal{Y}$ célváltozó közötti átlagos négyzetes hiba (MSE).
*   **Segédveszteség ($\mathcal{L}\_{\textrm{aux}}$):** A Time Modul kimenetének rögzítése a tiszta, analitikus ODE megoldásokhoz. Ez azt jelenti, hogy az ODE egyenletek hagyományos matematikai/numerikus módszerrel megoldott (előre kiszámolt) ideális trajektóriáját használjuk mankóként, felgyorsítva a neurális hálózat kezdeti konvergenciáját.
*   **Fizikai (ODE) kényszer ($\mathcal{L}\_{\textrm{ODE}}^T$ és $\mathcal{L}\_{\textrm{ODE}}^{T, \textrm{future}}$):** Az autograd által számított $\frac{d\mathbf{s}\_t}{dt}$ és a SEIRM egyenletrendszer által (az időfüggő $\Omega\_t$ paraméterekkel) meghatározott derivált közötti eltérés. Az algoritmus implementációja nemcsak a tanítási időablakon (a múltban) alkalmazza ezt a korlátozást ($\mathcal{L}\_{\textrm{ODE}}^T$) hanem külön kikényszeríti az extrapolációs tartományban (az előrejelzési intervallumon, a jövőben) is, amit a $\mathcal{L}\_{\textrm{ODE}}^{T, \textrm{future}}$ veszteség fejez ki. Ez megakadályozza, hogy a hálózat a jövőre vonatkozóan fizikaiptelenségeket (pl. exponenciális robbanást) jelezzen előre.
*   **Paraméter simaság ($\mathcal{L}\_{\textrm{param}}$):** Regulációs tag, amely bünteti az egymást követő időpontokhoz tartozó paraméterek közötti ugrásokat ($||\Omega\_t - \Omega\_{t-1}||^2$).
*   **Monotonitás ($\mathcal{L}^{mono}$):** Aszimmetrikus ReLU-alapú kényszer. Mivel a zárt populációban a fogékonyak (S) száma csak csökkenhet, a felgyógyultak (R) száma pedig csak nőhet, a függvény megbünteti a $\frac{dS\_t}{dt} > 0$ és a $\frac{dR\_t}{dt} < 0$ eseteket.
$$\mathcal{L}^{\textrm{mono}} = \frac{1}{N+1} \left( \sum_{t=t_0}^{t_N} \left[ \frac{dS_t}{dt} \text{ReLU}\left( \frac{dS_t}{dt} \right) \right]^2 + \sum_{t=t_0}^{t_N} \left[ -\frac{dR_t}{dt} \text{ReLU}\left( -\frac{dR_t}{dt} \right) \right]^2 \right)$$

*   **"Tudástranszfer" ($\mathcal{L}\_{\textrm{KD}}^{\textrm{target}}$ és $\mathcal{L}\_{\textrm{KD}}^{\textrm{emb}}$):** Elméletileg ez kényszeríti az euklideszi közelséget az $\mathbf{e}_t$ és $\mathbf{e}_t^F$, valamint az $\mathbf{s}_t$ és $\mathbf{s}_t^F$ között. Fontos strukturális "sajátosság", hogy az algoritmus eredeti implementációjában az embedding-ek közötti közvetlen távolság ($\mathcal{L}\_{\textrm{KD}}^{\textrm{emb}}$) matematikailag nullára van rögzítve, és a transzfert kizárólag az állapotkimenetek hasonlósága és a láncszabályos gradiens biztosítja. (Az embedding-ek közötti távolság minimalizálásának elhagyása egyelőre nem megalapozott. A szerzők már értesítve lettek, válaszra várunk.)
*   **Adatvezérelt gradiens-illesztés ($\mathcal{L}\_{\textrm{ODE}}^F$ és $\mathcal{L}\_{\textrm{ODE}}^{F, \textrm{future}}$):** A láncszabállyal közelített derivált ($\frac{d\mathbf{s}\_t^F}{dt}$) illesztése az SEIRM modellhez, szintén külön tagként alkalmazva a tanulási és az extrapolációs (jövőbeli) tartományra.

Megjegyzés: Bár az eredeti cikk képletei az ODE kényszereket csak a megfigyelt időablakra $(t\_0, \dots, t\_N)$ írják fel, a gyakorlati implementáció (a stabilitás érdekében) külön veszteségtagként kikényszeríti az extrapolációs (jövőbeli) tartományokon is a gradiens-illesztést.

## A négyfázisú optimalizáció

A tanítás megkezdése előtt a bemeneti adatokat $Z$-score normalizációval (standardizálással) skálázzuk. A fázisok közötti váltás explicit, hiperparaméterek (`NUM_EPOCH`) alapján történik. Mindegyik fázishoz ugyanaz az epoch szám tartozik.

_Fontos, hogy az első két fázis valójában "egybetartozik", vagyis miután lefutott az első fázis egyszer, akkor utána lemegy a második fázis egyszer és ekkor van vége az első epoch-nak._

### I. Fázis: Idő alapján tanulás (Time solo)
*   Aktív modulok: $f\_{\textrm{time}}, g\_{\textrm{out}}$. (az adott neurális hálók `train` módban vannak)
*   Fagyasztott: $f\_{\textrm{feat}}$. ("fagyasztott" a kódban azt jelenti, hogy ezen modulok paramétereire: `requires_grad = False` - illetve ezek a neurális hálók `eval` módban vannak)
* Aktív veszteségfüggvények: $\mathcal{L}\_{\textrm{data}}^T, \mathcal{L}\_{\textrm{aux}}, \mathcal{L}^{\textrm{mono}}$

### II. Fázis: Fizikai kényszerítés (Time + ODE)
*   Aktív modulok: $f\_{\textrm{time}}, g\_{\textrm{out}}$.
*   Fagyasztott: $f\_{\textrm{feat}}$.
* Aktív veszteségfüggvények: $\mathcal{L}\_{\textrm{data}}^T, \mathcal{L}\_{\textrm{aux}}, \mathcal{L}^{\textrm{mono}}, \mathcal{L}\_{\textrm{ODE}}^T, \mathcal{L}\_{\textrm{ODE}}^{T, \textrm{future}} \mathcal{L}\_{\textrm{param}}$

### III. Fázis: Tudástranszfer (Feat + Time Jointly)
*   Aktív modulok: A teljes architektúra ($f\_{\textrm{time}}, f\_{\textrm{feat}}, g\_{\textrm{out}}$).
* Aktív veszteségfüggvények: $\mathcal{L}\_{\textrm{data}}^T, \mathcal{L}\_{\textrm{aux}}, \mathcal{L}^{\textrm{mono}}, \mathcal{L}\_{\textrm{ODE}}^T, \mathcal{L}\_{\textrm{ODE}}^{T, \textrm{future}} \mathcal{L}\_{\textrm{param}}, \mathcal{L}\_{\textrm{data}}^F, \mathcal{L}\_{\textrm{KD}}^{\textrm{target}}, \mathcal{L}\_{\textrm{KD}}^{\textrm{emb}}$

(A Feature Modul bekapcsolódik az optimalizációba. A modell minimalizálja az $\mathcal{L}\_{\textrm{data}}^F$ hibát, és elkezdi összehúzni a két látens teret a Tudástranszfer (Knowledge Distillation) veszteséggel ($\mathcal{L}\_{\textrm{KD}}^{\textrm{target}}$). (Tehát itt a $\mathcal{L}\_{\textrm{ODE}}^F$ veszteségfüggvényen kívül mindegyik benne van a célfüggvényben))

### IV. Fázis: Gradiens illesztés finomhangolása (Output Layer + ODE Params)
*   Aktív modulok: Csak a $g\_{\textrm{out}}$.
*   Fagyasztott: $f_{\textrm{time}}$ és $f\_{\textrm{feat}}$ (a látens beágyazások generálásáig: $\mathbf{e}\_t$ és $\mathbf{e}\_t^F$ konstansként viselkednek).
*   Működés: Bár a Time Modul és a Feature Modul súlyai nem frissülnek, a számítási gráfnak (a forward leképezésnek) végre kell hajtódnia, hogy az elméleti veszteségfüggvények kiértékelhetőek legyenek. A rendszer kiszámítja az láncszabályos gradiens-becslést, és alkalmazza az $\mathcal{L}\_{\textrm{ODE}}^F$ kényszert. Az optimalizáló kizárólag a közös $g\_{\textrm{out}}$ modult és az ODE paramétereket frissíti.
* Aktív veszteségfüggvények: (Az összes) $\mathcal{L}\_{\textrm{data}}^T, \mathcal{L}\_{\textrm{aux}}, \mathcal{L}^{\textrm{mono}}, \mathcal{L}\_{\textrm{ODE}}^T, \mathcal{L}\_{\textrm{ODE}}^{T, \textrm{future}} \mathcal{L}\_{\textrm{param}}, \mathcal{L}\_{\textrm{data}}^F, \mathcal{L}\_{\textrm{KD}}^{\textrm{target}}, \mathcal{L}\_{\textrm{KD}}^{\textrm{emb}}, \mathcal{L}\_{\textrm{ODE}}^F, \mathcal{L}\_{\textrm{ODE}}^{F, \textrm{future}}$

## Előrejelzés (Inference)

Amikor az optimalizációs ciklusok véget érnek, a teljes architektúra $\mathcal{M}\_{\textrm{eval}}$ (determinisztikus) állapotba kerül. A Time Modul, a mechanisztikus ODE egyenletek és a számítási gráfok teljes eldobásra kerülnek.

### Az előrejelzés folyamata:

1. A múltbeli, zajos szintetikus adatokat ($\mathcal{X}$) a hálózat átvezeti az Encoderen. A kinyert kontextusvektort, valamint az előrejelzési intervallumnak megfelelő jövőbeli időpontokat a Decoder kapja meg bemenetként, amely előállítja a jövőbeli látens beágyazást ($\mathbf{e}\_{\text{future}}^F$).
2. A beágyazás áthalad a finomhangolt, megosztott $g\_{\textrm{out}}$ modulon, amely legenerálja a jövőbeli ODE állapotokat ($\mathbf{s}\_{\textrm{future}}^F$).
3. Mivel a hálózat a transzformált $\tilde{t}$ és a normalizált $Z$-score terében dolgozik, az utolsó lépés az inverz skálázás (inverz transzformáció), amely a $\mathbf{s}\_{\textrm{future}}^F$ normalizált kimenetét visszavetíti az eredeti nagyságrendű, interpretálható esetszámokká. (Az időpontok nincsenek visszaskálázva az eredeti kódban.)

## Appendix

### `tanh` trükk
Annak érdekében, hogy az ODE paraméterei a $[0,1]$ intervallumban maradjanak a tanítás során, az alábbi trükköt alkalmazzuk:

A hálózat által kiadott "nyers" paramétereket ($\Omega\_{\textrm{raw}}$) átengedjük egy $\tanh$ függvényen, aminek értékkészlete $[-1, 1]$, így egy egyszerű transzformációval a nyers számokat beszoríthatjuk bármilyen $[a,b]$ intervallumba, miközben a függvény deriválható marad.

$$\Omega_{\textrm{bound}} = a + (b-a) \cdot \dfrac{\tanh{(\Omega\_{\textrm{raw}})}+1}{2}$$