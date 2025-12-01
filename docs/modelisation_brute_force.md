# Modélisation : Agent Force Brute (Random until done)

## 1. Définition Formelle
L'Agent Force Brute est une variante de l'agent aléatoire qui opère au niveau de l'épisode plutôt que du pas de temps. Son objectif est de trouver une séquence d'actions menant au but par pur hasard, en répétant les essais indéfiniment jusqu'au succès. Il ne retient pas les essais précédents (sans mémoire).

## 2. Modèle Mathématique
La politique $\pi(a|s)$ est identique à celle de l'agent aléatoire :

$$
\pi(a|s) = \frac{1}{|\mathcal{A}|}
$$

La probabilité de succès $P(\text{succès})$ dépend de la longueur du chemin optimal $k$ et de la topologie de la grille. Si le chemin optimal nécessite $k$ pas, la probabilité de le trouver par hasard en exactement $k$ pas est :

$$
P(\text{chemin optimal}) = \left(\frac{1}{|\mathcal{A}|}\right)^k
$$

Cependant, l'agent peut prendre des chemins plus longs. L'algorithme garantit (théoriquement) de trouver une solution si le temps tend vers l'infini, car la probabilité de visiter l'état but est non nulle (ergodicité).

## 3. Algorithme (Pseudo-code)

```text
Entrée : Environnement env

Procédure SolveBruteForce(env):
    Tant que Succès est Faux :
        1. Réinitialiser l'environnement (s = s_start)
        2. Tant que l'épisode n'est pas fini :
            a. Choisir a aléatoirement dans A
            b. Exécuter a, observer s', r, done
            c. Si done et r > 0 (But atteint) :
                Succès = Vrai
                Arrêter
            d. s = s'
    Fin Tant que
Fin Procédure
```
