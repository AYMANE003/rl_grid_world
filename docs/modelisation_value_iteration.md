# Modélisation : Agent Value Iteration

## 1. Définition Formelle
L'Agent Value Iteration utilise la Programmation Dynamique pour résoudre le Processus de Décision Markovien (MDP). C'est une méthode **Model-Based**, ce qui signifie qu'elle nécessite la connaissance complète de la dynamique de l'environnement (fonction de transition $P$ et fonction de récompense $R$).

## 2. Modèle Mathématique
L'objectif est de trouver la fonction de valeur optimale $V^*(s)$, qui représente l'espérance des récompenses futures cumulées et actualisées (discounted) à partir de l'état $s$.

### Équation d'Optimalité de Bellman
$$
V^*(s) = \max_{a \in \mathcal{A}} \left[ R(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s'|s, a) V^*(s') \right]
$$

Dans notre environnement déterministe (GridWorld) :
*   $P(s'|s, a) = 1$ pour le $s'$ résultant du mouvement, et 0 sinon.
*   L'équation se simplifie en :

$$
V_{k+1}(s) = \max_{a} \left[ R(s, a, s') + \gamma V_k(s') \right]
$$

Où :
*   $\gamma$ (gamma) est le facteur d'actualisation ($0 \le \gamma < 1$).
*   $V_k$ est la valeur à l'itération $k$.

### Politique Optimale
Une fois $V^*$ convergé, la politique optimale $\pi^*(s)$ est obtenue par :

$$
\pi^*(s) = \arg\max_{a} \left[ R(s, a, s') + \gamma V^*(s') \right]
$$

## 3. Algorithme (Pseudo-code)

```text
Entrée : MDP (S, A, P, R), gamma, theta (seuil de convergence)
Sortie : Politique optimale pi

Procédure ValueIteration:
    1. Initialiser V(s) = 0 pour tout s
    2. Répéter :
        delta = 0
        Pour chaque état s dans S :
            v = V(s)
            V(s) = max_a ( R(s,a) + gamma * V(next_state(s,a)) )
            delta = max(delta, |v - V(s)|)
        Si delta < theta :
            Arrêter la boucle
    
    3. Extraire la politique pi :
        Pour chaque état s dans S :
            pi(s) = argmax_a ( R(s,a) + gamma * V(next_state(s,a)) )
            
    Retourner pi
Fin Procédure
```
