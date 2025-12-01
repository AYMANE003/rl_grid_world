# Modélisation : Agent Q-Learning

## 1. Définition Formelle
Le Q-Learning est un algorithme d'apprentissage par renforcement **Model-Free** (sans modèle) et **Off-Policy**. L'agent apprend la fonction de valeur d'action $Q(s, a)$ directement en interagissant avec l'environnement, sans connaître les probabilités de transition ni les récompenses à l'avance.

## 2. Modèle Mathématique
L'objectif est d'estimer $Q^*(s, a)$, qui est la récompense cumulée espérée en partant de $s$, en prenant l'action $a$, puis en suivant la politique optimale.

### Règle de Mise à Jour (Update Rule)
À chaque pas de temps, après avoir pris l'action $a_t$ dans l'état $s_t$, reçu la récompense $r_t$ et atteint l'état $s_{t+1}$, la Q-table est mise à jour selon :

$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \right]
$$

Où :
*   $\alpha$ (alpha) est le taux d'apprentissage ($0 < \alpha \le 1$).
*   $\gamma$ (gamma) est le facteur d'actualisation.
*   $\max_{a'} Q(s_{t+1}, a')$ est l'estimation de la valeur optimale du futur état (Target).
*   Le terme entre crochets est l'erreur de prédiction temporelle (TD Error).

### Politique d'Exploration (Epsilon-Greedy)
Pour assurer l'exploration, l'agent choisit ses actions selon :

$$
\pi(s) = 
\begin{cases} 
\text{action aléatoire} & \text{avec probabilité } \epsilon \\
\arg\max_a Q(s, a) & \text{avec probabilité } 1 - \epsilon 
\end{cases}
$$

## 3. Algorithme (Pseudo-code)

```text
Entrée : alpha, gamma, epsilon
Initialiser Q(s, a) arbitrairement (ex: 0)

Répéter pour chaque épisode :
    Initialiser s
    Répéter pour chaque pas de l'épisode :
        1. Choisir a en utilisant epsilon-greedy sur Q(s, .)
        2. Exécuter a, observer r, s'
        3. Mettre à jour Q(s, a) :
           Q(s, a) = Q(s, a) + alpha * (r + gamma * max(Q(s', .)) - Q(s, a))
        4. s = s'
    Jusqu'à ce que s soit terminal
Fin Répéter
```
