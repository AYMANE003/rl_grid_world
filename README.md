# RL Grid World Project 🤖

Un projet modulaire d'Apprentissage par Renforcement (Reinforcement Learning) implémentant plusieurs agents dans un environnement de grille (GridWorld), avec des scénarios statiques et dynamiques.

## 📌 Fonctionnalités

### Phase 1 : Environnement Statique
*   **Environnement** : Grille 5x5 avec obstacles fixes, départ et arrivée fixes.
*   **Agents** :
    1.  **Random Agent** : Déplacement aléatoire.
    2.  **Brute Force** : Essais-erreurs jusqu'au succès.
    3.  **Value Iteration** : Planification optimale (Model-Based).
    4.  **Q-Learning** : Apprentissage par renforcement (Model-Free).

### Phase 2 : Environnement Dynamique
*   **Scénario A (Random Start)** : Le but change de position à chaque nouvel épisode.
*   **Scénario B (Chasing)** : Le but se déplace à chaque pas de temps (Poursuite).
*   **Agent** : Q-Learning adapté avec un espace d'états 4D `(Agent_X, Agent_Y, Goal_X, Goal_Y)`.

## 🛠️ Installation

1.  Clonez ce dépôt :
    ```bash
    git clone https://github.com/votre-username/rl-grid-world.git
    cd rl-grid-world
    ```

2.  Créez un environnement virtuel (recommandé) :
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  Installez les dépendances :
    ```bash
    pip install -r requirements.txt
    ```

## 🚀 Utilisation

### Lancer la Phase 1 (Statique)
```bash
python main_static.py
```
*Suivez les instructions à l'écran pour choisir un agent.*

### Lancer la Phase 2 (Dynamique)
```bash
python main_dynamic.py
```
*Choisissez le scénario A ou B.*

## 📂 Structure du Projet

*   `agents.py` : Classes des agents (Random, VI, Q-Learning...).
*   `environment.py` : Classe `GridWorldEnv` (Gymnasium).
*   `dynamic_env.py` : Classe `DynamicGridWorldEnv`.
*   `utils.py` : Visualisation avec Matplotlib (Heatmaps, Grille).
*   `docs/` : Documentation mathématique et théorique.

## 📝 Auteur
Projet réalisé dans le cadre d'un cours de RL.
