# Description du Programme Solveur Simplexe avec Interface Graphique

## Objectif du Programme
Ce programme résout des problèmes de programmation linéaire (minimisation et maximisation) en utilisant la **méthode du simplexe**. Il propose une interface graphique moderne pour que l'utilisateur puisse entrer ses données facilement et visualiser les résultats.

---

## Structure du Programme : 3 Composantes Principales

### 1️⃣ **Fonction `solveur_simplexe_manuel()`**
**Rôle** : Implémente l'algorithme du simplexe

- Prend en entrée :
  - `nb_vars` : nombre de variables décision (x1, x2, etc.)
  - `nb_cons` : nombre de contraintes
  - `c` : coefficients de la fonction objectif (Z)
  - `A` : matrice des coefficients des contraintes
  - `b` : termes constants des contraintes
  - `type_prob` : type de problème ('max' ou 'min')
  - `log_widget` : zone de texte pour afficher les résultats

**Ce qu'elle fait** :
1. Transforme les minimisations en maximisations (si nécessaire)
2. Construit le tableau du simplexe avec variables d'écart
3. Effectue itérativement des pivotages jusqu'à l'optimalité
4. Affiche chaque étape (tableau d'itération)
5. Retourne les valeurs optimales des variables et la valeur de Z

**Résultat** : Solutions finales (x1, x2, ..., xN) et valeur optimale Z*

---

### 2️⃣ **Fonction `tracer_2d()`**
**Rôle** : Crée un graphique pour visualiser la solution (problèmes à 2 variables)

- Prend en entrée :
  - Mêmes paramètres que le solveur + `frame_graph` (zone d'affichage du graphe)

**Ce qu'elle fait** :
1. Utilise `scipy.optimize.linprog` pour résoudre le problème automatiquement
2. Trace les droites de contraintes
3. Colore la zone réalisable en vert (intersection de toutes les contraintes)
4. Marque la solution optimale avec un point rouge
5. Intègre le graphique dans la fenêtre Tkinter

**Résultat** : Visualisation 2D de la région réalisable et du point optimal

---

### 3️⃣ **Classe `SimplexApp()` - Interface Graphique**
**Rôle** : Crée l'interface utilisateur avec Tkinter

**Architecture de l'interface** :
- **Panneau gauche** : Saisie des paramètres
  - Type du problème (MAX/MIN)
  - Nombre de variables et contraintes
  - Bouton "Générer les champs" pour créer les champs d'entrée
  - Champs pour les coefficients de Z
  - Champs pour chaque contrainte
  - Bouton "RÉSOUDRE"

- **Panneau droit haut** : Zone de log (journal)
  - Affiche le tableau du simplexe à chaque itération
  - Affiche les résultats finaux (valeurs des variables et Z*)

- **Panneau droit bas** : Graphique 2D
  - Affiche la région réalisable et la solution optimale
  - Apparaît après la résolution d'un problème à 2 variables

**Méthodes principales** :
- `_build_styles()` : Configure les couleurs et fonts (thème sombre moderne)
- `_build_ui()` : Construit la structure générale de la fenêtre
- `_build_input_panel()` : Crée le panneau de saisie
- `_build_log_panel()` : Crée la zone de log
- `_build_graph_panel()` : Crée l'espace pour le graphique
- `_generer_champs()` : Génère dynamiquement les champs selon le nombre de variables/contraintes
- `_resoudre()` : Lit les données, appelle le solveur et affiche le graphe

---

## Flux d'Exécution Général

```
Utilisateur lance le programme
         ↓
Interface SimplexApp s'affiche
         ↓
Utilisateur choisit : MAX ou MIN
         ↓
Utilisateur entre : nb variables, nb contraintes
         ↓
Clic sur "Générer les champs"
         ↓
Champs d'entrée apparaissent
         ↓
Utilisateur remplit les coefficients
         ↓
Clic sur "RÉSOUDRE"
         ↓
solveur_simplexe_manuel() résout le problème
         ↓
Résultats affichés dans la zone de log
         ↓
Si 2 variables : tracer_2d() affiche le graphique
```

---

## Bibliothèques Utilisées

| Bibliothèque | Rôle |
|---|---|
| `numpy` | Calculs numériques et gestion des matrices |
| `tkinter` | Interface graphique (fenêtres, boutons, champs) |
| `matplotlib` | Création de graphiques |
| `scipy.optimize.linprog` | Résolution automatique pour vérification/graphe |

---

## Avantages de ce Programme

✅ **Interface conviviale** : Plus facile que la version console  
✅ **Visualisation immédiate** : Graphique 2D pour comprendre la solution  
✅ **Traçabilité complète** : Chaque itération du simplexe est affichée  
✅ **Flexible** : Supporte n variables et m contraintes  
✅ **Thème moderne** : Interface sombre agréable à regarder  

---

## Exemple d'Utilisation

**Problème** :
```
Maximiser : Z = 100x₁ + 150x₂
Sous les contraintes :
  2x₁ + x₂ ≤ 100
  x₁ + x₂ ≤ 80
  x₁, x₂ ≥ 0
```

**Actions utilisateur** :
1. Sélectionner MAX
2. Entrer 2 variables, 2 contraintes
3. Cliquer "Générer les champs"
4. Remplir :
   - Coefficients Z : 100  150
   - Contrainte 1 : 2  1  100
   - Contrainte 2 : 1  1  80
5. Cliquer "RÉSOUDRE"

**Résultats affichés** :
- Tableau du simplexe itération 0, 1, 2...
- x₁ = 20, x₂ = 60
- Z* = 11000
- Graphique avec zone verte et point rouge
