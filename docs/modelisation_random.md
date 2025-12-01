# Modélisation : Agent Aléatoire (Random Agent)

## 1. Définition Formelle
L'Agent Aléatoire est l'agent le plus simple possible. Il ne possède aucune intelligence, aucune mémoire et aucun modèle de l'environnement. À chaque pas de temps $t$, il observe l'état $s_t$ (bien qu'il n'en tienne pas compte) et choisit une action $a_t$ uniformément au hasard parmi l'ensemble des actions disponibles $\mathcal{A}$.

## 2. Modèle Mathématique
Soit $\mathcal{A} = \{0, 1, 2, 3\}$ l'ensemble des actions discrètes (Droite, Haut, Gauche, Bas).
La politique $\pi(a|s)$ de l'agent est définie par une distribution uniforme :

$$
\pi(a|s) = \frac{1}{|\mathcal{A}|} = \frac{1}{4} = 0.25, \quad \forall a \in \mathcal{A}, \forall s \in \mathcal{S}
$$

Il n'y a pas de processus d'apprentissage ni de mise à jour.

## 3. Algorithme (Pseudo-code)

```text
Entrée : État actuel s
Sortie : Action a

Fonction GetAction(s):
    1. Récupérer la liste des actions possibles A
    2. Choisir a aléatoirement dans A
    3. Retourner a
Fin Fonction
```
