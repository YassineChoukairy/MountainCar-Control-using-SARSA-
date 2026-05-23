# MountainCar Control using True Online SARSA(λ)

## Objectif du projet

Ce projet a pour but d'apprendre les concepts du Reinforcement Learning (RL) dans un environnement plus complexe que GridWorld.

L'environnement utilisé est MountainCar-v0.

L'objectif de l'agent est d'apprendre à contrôler une voiture placée dans une vallée afin d'atteindre un drapeau situé au sommet d'une montagne.

Le défi principal est que la voiture ne possède pas assez de puissance pour monter directement. Elle doit apprendre à prendre de l'élan en se déplaçant d'abord dans la direction opposée.

---

## Bibliothèques utilisées

- mushroom_rl
- numpy

Modules principaux :

```python
TrueOnlineSARSALambda
Gym
Tiles
Features
EpsGreedy
Core
Logger
compute_J
```

---

## Compréhension de l'environnement MountainCar

Représentation simplifiée :

                Drapeau 🚩
                   |
                 /\
                /  \
               /    \
______________/      \________
             🚗

L'agent démarre dans la vallée.

Objectif :

Atteindre le drapeau.

Problème :

La puissance du moteur seule n'est pas suffisante.

Mauvaise stratégie :

```text
droite → droite → droite
```

La voiture monte légèrement puis retombe.

Bonne stratégie :

```text
gauche
↓

prendre de l'élan

↓

droite

↓

objectif
```

L'agent doit découvrir cela seul.

---

## Etat (State Space)

Chaque état contient :

```python
[position, vitesse]
```

Exemple :

```python
[-0.52, 0.01]
```

Interprétation :

Position :

```text
-1.2 --------------------- 0.6
gauche                objectif
```

Vitesse :

```text
négative → vers gauche

positive → vers droite
```

L'environnement est continu.

Contrairement à GridWorld :

```text
GridWorld :

Etat 0
Etat 1
Etat 2
...

MountainCar :

(-0.52,0.01)

(-0.48,0.02)

(-0.47,0.019)
```

Les états sont presque infinis.

---

## Action Space

Actions possibles :

```text
0 → pousser gauche

1 → ne rien faire

2 → pousser droite
```

---

## Reward Function

Récompense :

```text
-1 à chaque étape
```

Objectif :

Terminer rapidement.

Exemple :

100 étapes :

Reward totale = -100

200 étapes :

Reward totale = -200

Plus proche de zéro = meilleur résultat.

---

## Structure du code

### 1. Initialisation aléatoire

```python
np.random.seed()
```

Permet d'initialiser le générateur aléatoire.

Utilisé pour :

- exploration
- choix aléatoires
- reproductibilité potentielle

---

### 2. Création de l'environnement

```python
mdp = Gym(
    name='MountainCar-v0',
    horizon=np.inf,
    gamma=1.
)
```

Paramètres :

name :

```text
MountainCar-v0
```

horizon :

```text
nombre maximal d'étapes
```

gamma :

```text
facteur d'actualisation
```

Ici :

```text
γ = 1
```

Le futur compte autant que le présent.

---

### 3. Politique epsilon-greedy

```python
epsilon = Parameter(value=0.2)

pi = EpsGreedy(epsilon=epsilon)
```

Méthode utilisée :

Epsilon-Greedy

Principe :

```text
20 % exploration

80 % exploitation
```

Exploration :

```text
action aléatoire
```

Exploitation :

```text
meilleure action connue
```

Objectif :

Trouver un équilibre entre :

```text
tester

et

utiliser ce qui fonctionne déjà
```

---

## Pourquoi pas une Q-table classique ?

Dans GridWorld :

```text
9 états

4 actions
```

Q-table simple :

Etat x Action

Possible.

Dans MountainCar :

```text
position continue

vitesse continue
```

Impossible de stocker :

Q(-0.52391,0.00483)

Q(-0.52390,0.00484)

Q(-0.52389,0.00482)

Il y aurait énormément d'états.

Solution :

Feature Approximation.

---

## Tile Coding

Code :

```python
n_tilings = 10

tilings = Tiles.generate(
    n_tilings,
    [10,10],
    low,
    high
)
```

Méthode utilisée :

Tile Coding

Principe :

Découper l'espace position-vitesse en plusieurs grilles.

Exemple simplifié :

Grille 1 :

```text
□ □ □
□ □ □
□ □ □
```

Grille 2 légèrement décalée :

```text
 □ □ □
 □ □ □
 □ □ □
```

L'état active plusieurs cases simultanément.

Avantages :

- généralisation
- moins de mémoire
- approximation continue

Ici :

```text
10 tilings

10×10 cases chacune
```

---

## Feature Representation

```python
features = Features(tilings=tilings)
```

Transforme :

```text
(position,vitesse)
```

en :

```text
vecteur de features
```

Exemple conceptuel :

Avant :

```text
(-0.52,0.01)
```

Après :

```text
[0 0 1 0 0 1 0 0 0 ...]
```

L'algorithme apprend sur ces features.

---

## Learning Rate

```python
learning_rate=0.1/n_tilings
```

Ici :

```text
0.1 / 10

=

0.01
```

Pourquoi diviser ?

Car plusieurs tilings sont activés simultanément.

On réduit la force des mises à jour.

---

## Algorithme : True Online SARSA(λ)

Code :

```python
agent=TrueOnlineSARSALambda(...)
```

Méthode utilisée :

SARSA(λ)

SARSA signifie :

```text
State

Action

Reward

State

Action
```

Mise à jour :

```text
(s,a,r,s',a')
```

Contrairement à Q-Learning :

Q-Learning :

```text
"Quelle est la meilleure action possible ?"
```

SARSA :

```text
"Quelle action vais-je réellement effectuer ?"
```

---

## Eligibility Traces (λ)

Paramètre :

```python
lambda_coeff=0.9
```

Concept :

Mémoire courte des états précédents.

Sans λ :

```text
seul le dernier état apprend
```

Avec λ :

```text
plusieurs états récents apprennent
```

Exemple :

```text
Etat1

↓

Etat2

↓

Etat3

↓

Reward importante
```

SARSA(λ) propage une partie du signal vers :

```text
Etat3

Etat2

Etat1
```

Apprentissage plus rapide.

---

## True Online SARSA

Version améliorée de SARSA(λ).

Avantages :

- meilleure stabilité
- meilleure approximation
- correction plus précise des traces d'éligibilité

Particulièrement utile avec :

```text
feature approximation
```

comme Tile Coding.

---

## Entraînement

```python
core.learn(
n_episodes=40,
n_steps_per_fit=1
)
```

Boucle d'apprentissage :

Observer état :

```text
(position,vitesse)
```

↓

Choisir action

↓

Effectuer action

↓

Recevoir reward

↓

Nouvel état

↓

Nouvelle action

↓

Mise à jour SARSA(λ)

↓

Continuer

Répété pendant :

```text
40 épisodes
```

---

## Evaluation

```python
dataset=core.evaluate(
n_episodes=1,
render=True
)
```

Permet :

- tester agent
- visualiser voiture

---

## Score final

```python
J=np.mean(
compute_J(dataset,1.)
)
```

J :

Reward cumulée.

Exemple :

```text
J=-200

mauvais
```

```text
J=-120

mieux
```

Objectif :

```text
maximiser J
```

---

## Logger

```python
logger.info(...)
```

Affiche :

- algorithme utilisé
- score obtenu

---

## Concepts Reinforcement Learning appris

- Continuous State Space
- Feature Approximation
- Tile Coding
- SARSA(λ)
- Eligibility Traces
- Epsilon-Greedy
- Exploration vs Exploitation
- Policy Learning
- Reward Optimization
- Online Learning
- Function Approximation

---

## Différence avec le projet GridWorld

GridWorld :

```text
Q-Learning

Q-table simple

Etats discrets
```

MountainCar :

```text
True Online SARSA(λ)

Tile Coding

Approximation continue

Etats continus
```

---

## Pistes d'amélioration

- augmenter épisodes
- epsilon decay
- comparaison SARSA vs Q-Learning
- visualisation métriques
- courbe reward par épisode
- Deep Q Learning (DQN)
