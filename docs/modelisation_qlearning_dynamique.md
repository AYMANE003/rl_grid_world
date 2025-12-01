# Modélisation : Q-Learning en Environnement Dynamique

## 1. Adaptation du Problème
Dans la phase 2, l'environnement devient dynamique. Cela signifie que la position du but (Goal) n'est plus fixe.

### Scénario A : But Aléatoire (Random Start)
Le but change de position au début de chaque épisode.
### Scénario B : Poursuite (Chasing)
Le but se déplace à chaque pas de temps.

## 2. Redéfinition de l'Espace d'États
Dans l'environnement statique, l'état était simplement la position de l'agent : $s = (x_{agent}, y_{agent})$.
Dans l'environnement dynamique, l'agent doit connaître la position du but pour décider de sa direction. L'état devient donc un vecteur de dimension 4 :

$$
s = (x_{agent}, y_{agent}, x_{goal}, y_{goal})
$$

### Taille de l'Espace d'États
*   **Statique** : $5 \times 5 = 25$ états.
*   **Dynamique** : $5 \times 5 \times 5 \times 5 = 625$ états.

L'espace d'états est 25 fois plus grand, ce qui nécessite beaucoup plus d'exploration et d'épisodes d'entraînement pour converger.

## 3. Fonction de Récompense
La fonction de récompense reste similaire :
*   $+100$ si $s_{agent} = s_{goal}$ (Capture).
*   $-1$ pour chaque mouvement (Coût de pas).

## 4. Hyperparamètres Recommandés
Pour compenser la complexité accrue :
*   **Nombre d'épisodes** : Augmenté significativement (ex: 2000 ou 3000) pour couvrir l'ensemble des combinaisons Agent-But.
*   **Alpha ($\alpha$)** : $0.1$ (Stable).
*   **Gamma ($\gamma$)** : $0.9$ (Vision long terme).
*   **Epsilon ($\epsilon$)** : $0.1$ (Exploration constante nécessaire, surtout pour le scénario B où le but bouge tout le temps).

## 5. Algorithme Modifié
L'algorithme Q-Learning reste le même, mais la Q-Table est maintenant un tenseur de dimension 5 :
`Q[x_agent, y_agent, x_goal, y_goal, action]`

La mise à jour se fait sur cet index 4D :

$$
Q(x_a, y_a, x_g, y_g, u) \leftarrow Q(...) + \alpha [r + \gamma \max_{u'} Q(x'_a, y'_a, x'_g, y'_g, u') - Q(...)]
$$
