import numpy as np  # manipulation des tableaux
import matplotlib.pyplot as plt  #affichage de graphiques
from scipy.optimize import linprog  # uttiliser pour importer des fonction pour les calule
import time  # gestion du temps pour les pauses

def afficher_tableau(tableau, iteration):
    """Affichage de tableau du simplexe pour chaque itération.

    """
    print(f"\n--- TABLEAU simplex: Itération {iteration} ---")
    # Arrondit les valeurs à deux décimales pour un affichage plus propre
    print(np.round(tableau, 2))


def solveur_simplexe_manuel(nb_vars, nb_cons, c, A, b, type_prob):
    """Applique la méthode du simplexe à un problème de programmation linéaire.

    Pour traiter les minimisations avec la même logique que les maximisations,
    nous multiplions les coefficients de la fonction objectif par -1.
    """
    c_sign = 1 if type_prob == 'max' else -1
    c_travail = np.array(c) * c_sign

    """ Création d'un tableau avec nb_cons lignes + 1 ligne objectif
     et nb_vars + nb_cons colonnes + 1 colonne de terme constant."""
    tab = np.zeros((nb_cons + 1, nb_vars + nb_cons + 1))

    for i in range(nb_cons):
        tab[i, :nb_vars] = A[i]          # Coefficients des variables x1..xN
        tab[i, nb_vars + i] = 1          # Variable d'écart associée à la contrainte i
        tab[i, -1] = b[i]                # Terme constant de la contrainte i

    # La dernière ligne est la fonction objectif. On met -c_travail pour la forme standard
    tab[-1, :nb_vars] = -c_travail

    it = 0
    afficher_tableau(tab, it)

    """ Tant que des coefficients négatifs sont présents dans la ligne objectif,
    # le tableau n'est pas optimal et on doit pivoter."""
    while any(tab[-1, :-1] < -1e-9):
        it += 1
        # Choix de la colonne entrante (coefficient le plus négatif)
        col_p = np.argmin(tab[-1, :-1])

        # Calcul des ratios b_i / a_ij pour déterminer la ligne pivot.
        ratios = []
        for i in range(nb_cons):
            val = tab[i, col_p]
            ratios.append(tab[i, -1] / val if val > 0 else np.inf)

        row_p = np.argmin(ratios)
        if ratios[row_p] == np.inf:
            print(" Erreur : Le problème est non borné.")
            return

        # Normalisation de la ligne pivot pour que le pivot devienne 1.
        piv_val = tab[row_p, col_p]
        tab[row_p, :] /= piv_val

        # Élimination de la variable entrante dans toutes les autres lignes.
        for i in range(nb_cons + 1):
            if i != row_p:
                tab[i, :] -= tab[i, col_p] * tab[row_p, :]

        afficher_tableau(tab, it)

    # Lorsque la boucle se termine, le tableau est optimal.
    print("\n" + "=" * 30)
    print("      RÉSULTATS FINAUX")
    print("=" * 30)

    # Recherche des variables de base dans les colonnes correspondantes.
    sol = np.zeros(nb_vars)
    for j in range(nb_vars):
        colonne = tab[:-1, j]
        if np.count_nonzero(np.round(colonne, 5)) == 1 and np.isclose(np.sum(colonne), 1):
            idx = np.where(np.isclose(colonne, 1))[0][0]
            sol[j] = tab[idx, -1]
            print(f"Variable x{j+1} = {round(sol[j], 2)}")
        else:
            print(f"Variable x{j+1} = 0.0")

    # Le terme objectif est stocké dans le coin inférieur droit du tableau.
    val_z = tab[-1, -1] * (1 if type_prob == 'max' else -1)
    print(f"Fonction Objectif Z = {round(val_z, 2)}")


def tracer_2d(nb_vars, nb_cons, c, A, b, type_prob):
    """Trace la région réalisable et la solution optimale pour un problème à 2 variables.

    Ce graphique est utile pour visualiser la zone des contraintes et la solution
    trouvée par un solveur linéaire (scipy.optimize.linprog).
    """
    print("\n[INFO] Génération du graphique...")

    # linprog minimise toujours. Si on veut maximiser, on inverse les coefficients.
    c_sign = -1 if type_prob == "max" else 1
    res = linprog([c_sign * x for x in c], A_ub=A, b_ub=b, bounds=(0, None), method='highs')

    plt.figure("Visualisation", figsize=(9, 6))
    limit = max(b) * 1.3 if b else 10
    x = np.linspace(0, limit, 500)

    # Tracé de chaque droite de contrainte
    for i in range(nb_cons):
        a1, a2 = A[i]
        val_b = b[i]
        if a2 != 0:
            plt.plot(x, (val_b - a1 * x) / a2, label=f'Contrainte {i+1}')
        else:
            plt.axvline(x=val_b / a1, color='red', label=f'Contrainte {i+1}')

    # Remplissage de la zone réalisable : intersection de toutes les contraintes
    d = np.linspace(0, limit, 500)
    x1, x2 = np.meshgrid(d, d)
    zone = (x1 >= 0) & (x2 >= 0)
    for i in range(nb_cons):
        zone &= (A[i][0] * x1 + A[i][1] * x2 <= b[i])

    plt.imshow(zone.astype(int), extent=(0, limit, 0, limit), origin="lower", cmap="YlGn", alpha=0.3)

    # Affichage de la solution optimale si elle est trouvée.
    if res.success:
        plt.scatter(res.x[0], res.x[1], color='red', s=100, label='Solution Optimale', zorder=5)

    plt.xlim(0, limit)
    plt.ylim(0, limit)
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.legend()
    plt.grid(True, linestyle=':')
    plt.show()


# --- BLOC D'EXÉCUTION PRINCIPAL ---
if __name__ == "__main__":
    try:
        print("------")
        time.sleep(0.5)

        # Lecture des dimensions du problème
        # v = nombre de variables décidées par l'utilisateur
        # k = nombre de contraintes décidées par l'utilisateur
        # m = type du problème ('max' ou 'min')
        v = int(input("1. Entrez le nombre de VARIABLES (ex: 2) : "))
        k = int(input("2. Entrez le nombre de CONTRAINTES (ex: 2) : "))
        m = input("3. Tapez 'max' ou 'min' : ").strip().lower()

        # Lecture des coefficients de la fonction objectif Z
        # Exemple pour Z = 100 x1 + 150 x2 : l'utilisateur entre "100 150"
        print(f"\n4. Entrez les {v} coefficients de Z séparés par un espace (ex: 100 150) :")
        obj = [float(x) for x in input().split()]

        # Lecture des contraintes ligne par ligne
        # Chaque contrainte doit fournir v coefficients suivis du terme constant b.
        # Exemple : pour 2x1 + 1x2 <= 100, entrer "2 1 100".
        mat_A, vec_b = [], []
        for i in range(k):
            print(f"\nContrainte {i+1} : Entrez les {v} coefficients ET le résultat (ex: 2 1 100) :")
            donnees = [float(x) for x in input().split()]
            mat_A.append(donnees[:v])
            vec_b.append(donnees[-1])

        # Exécution du solveur simplexe manuel
        # Le solveur construit le tableau initial puis effectue le pivotage jusqu'à l'optimalité.
        solveur_simplexe_manuel(v, k, obj, mat_A, vec_b, m)

        # Si le problème contient exactement deux variables, on affiche aussi le graphe 2D.
        if v == 2:
            tracer_2d(v, k, obj, mat_A, vec_b, m)

    except Exception as e:
        print(f"\n[ERREUR] Quelque chose s'est mal passé : {e}")
        print("Assurez-vous de bien taper des nombres séparés par des espaces.")