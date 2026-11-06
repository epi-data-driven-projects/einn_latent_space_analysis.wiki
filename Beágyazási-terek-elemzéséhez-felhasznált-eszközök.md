## Procrustes

[Forrás](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.procrustes.html#id2)

Legyenek $A, B \in \mathbb{R}^{N\times M}$ mátrixok. Ezeknek hasonlóságát a _Procrustes módszerrel_ az alábbiak alapján számoljuk ki:

1. Eltoljuk mindkét mátrixot az origóba: kiszámoljuk a mátrixok oszlopainak átlagát, és ezt az átlagot kivonjuk az adott oszlop minden eleméből. Ezt az $A$ és a $B$ mátrix esetén is elvégezzük.
2. Skálázzuk az eltolt mátrixokat: kiszámoljuk mindkét mátrix Frobenius-normáját és elosztjuk a mátrixot a kapott normával
3. Megoldjuk az ún. "ortogonális Procrustes problémát" (lásd lentebb), így kapunk egy ortogonális $R \in \mathbb{R}^{M \times M}$ mátrixot és egy $s$ konstanst a skálázásra.
4. Megszorozzuk az $A$ mátrixot az $R$ mátrixszal és az eredményt felszorozzuk $s$-el. Ezzel megkapjuk a transzformált $A'$ mátrixot (amely már optimálisan illeszkedik $B$-re).
5. Kiszámoljuk az $A'$ és $B$ mátrixok eltérését (például a különbségük Frobenius-normáját), ami megadja a _Procrustes-távolságot_. 

### Az ortogonális Procrustes probléma és megoldása

A cél az, hogy a centralizált és skálázott $A, B \in \mathbb{R}^{N\times M}$ mátrixok esetén találjunk egy olyan $R \in \mathbb{R}^{M \times M}$ ortogonális mátrixot, amely "legjobban leképezi $A$-t $B$-be", vagyis

$$\underset{R \in \mathbb{R}^{M\times M}, R^{\intercal}R = I_{M}}{\min} \left|\left|A \cdot R - B\right|\right|_F^2$$

Elvégezzük az SVD-t a $C=A^{\intercal}B \in \mathbb{R}^{M \times M}$ mátrixon, amely a mátrixot három másik (négyzetes) mátrix szorzatára bontja: $C=U \cdot \Sigma \cdot V^{\intercal}$, ahol $U$ és $V$ ortogonális mátrixok (rendre a bal- és jobboldal szinguláris vektorokat tartalmazzák), $\Sigma$ pedig egy diagonális mátrixm amelynek főátlójában nemnegatív szinguláris értékek állnak.

Az $A$-t $B$-be vivő optimális $R$ ortogonális mátrixot ezután az $R = U\cdot V^{\intercal}$ szorzattal kapjuK meg. A skálázáshoz használt optimális $s$ konstans pedig a $\Sigma$ mátrix főátlójában lévő szinguláris értékek összege lesz.