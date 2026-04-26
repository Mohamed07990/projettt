import numpy as np
import matplotlib.pyplot as plt

def afficher_tableau(T, basis, var_names, n_total, c_obj=None, titre=""):
    """
    Affiche le tableau du simplexe de manière formatée.
    
    Paramètres:
    - T: Liste des lignes du tableau (coefficients des contraintes)
    - basis: Liste des indices des variables de base
    - var_names: Liste des noms des variables (x1, s1, a1, etc.)
    - n_total: Nombre total de variables (originales + slack + artificielles)
    - c_obj: Coefficients de la fonction objectif (optionnel)
    - titre: Titre du tableau (optionnel)
    """
    col_w = 10
    separateur = "-" * (8 + col_w * (n_total + 1))
    if titre:
        print(f"\n{'=' * len(separateur)}")
        print(f"  {titre}")
        print(f"{'=' * len(separateur)}")
    else:
        print(f"\n{separateur}")

    header = f"{'Base':<8}" + "".join(f"{v:>{col_w}}" for v in var_names) + f"{'RHS':>{col_w}}"
    print(header)
    print(separateur)

    for j, row in enumerate(T):
        ligne = f"{var_names[basis[j]]:<8}"
        for val in row:
            ligne += f"{round(val, 4):>{col_w}}"
        print(ligne)

    print(separateur)

    if c_obj is not None:
        ligne_z = f"{'Z':<8}"
        for val in c_obj:
            ligne_z += f"{round(val, 4):>{col_w}}"
        print(ligne_z)
        print(separateur)


# ─────────────────────────────────────────────
#  ALGORITHME DU SIMPLEXE
# ─────────────────────────────────────────────

def simplexe(n_vars, n_cons, obj_type, obj_coeffs, contraintes):
    """
    Implémente l'algorithme du simplexe pour résoudre un problème d'optimisation linéaire.
    
    Paramètres:
    - n_vars: Nombre de variables de décision
    - n_cons: Nombre de contraintes
    - obj_type: Type d'objectif ('max' ou 'min')
    - obj_coeffs: Liste des coefficients de la fonction objectif
    - contraintes: Liste des contraintes, chaque contrainte est un dict avec 'coeffs', 'type', 'rhs'
    
    Retourne:
    - x_vals: Valeurs optimales des variables
    - z: Valeur optimale de la fonction objectif
    - historique: Tuple (historique_z, historique_x) pour les graphes
    """
    BIG_M = 1_000_000
    n_slack = n_cons
    n_artif = n_cons
    n_total = n_vars + n_slack + n_artif

    var_names = [f"x{i+1}" for i in range(n_vars)]
    var_names += [f"s{j+1}" for j in range(n_slack)]
    var_names += [f"a{j+1}" for j in range(n_artif)]

    slot_s = n_vars
    slot_a = n_vars + n_slack

    T = []
    basis = []

    for j, c in enumerate(contraintes):
        row = [0.0] * (n_total + 1)
        for i, coef in enumerate(c['coeffs']):
            row[i] = float(coef)

        if c['type'] == '<=':
            row[slot_s + j] = 1.0
            basis.append(slot_s + j)
        elif c['type'] == '>=':
            row[slot_s + j] = -1.0
            row[slot_a + j] = 1.0
            basis.append(slot_a + j)
        elif c['type'] == '=':
            row[slot_a + j] = 1.0
            basis.append(slot_a + j)

        row[n_total] = float(c['rhs'])
        if row[n_total] < 0:
            row = [-x for x in row]
        T.append(row)

    c_obj = [0.0] * (n_total + 1)
    for i in range(n_vars):
        c_obj[i] = -float(obj_coeffs[i]) if obj_type == 'max' else float(obj_coeffs[i])

    for j, c in enumerate(contraintes):
        if c['type'] in ('>=', '='):
            c_obj[slot_a + j] = BIG_M

    for j in range(n_cons):
        if basis[j] >= slot_a:
            for k in range(n_total + 1):
                c_obj[k] -= BIG_M * T[j][k]

    # Tableau initial
    afficher_tableau(T, basis, var_names, n_total, c_obj, titre="TABLEAU INITIAL")

    iteration = 0
    max_iter = 100
    historique_z = []
    historique_x = []

    while iteration < max_iter:
        col_pivot = -1
        val_min = -1e-9
        for k in range(n_total):
            if c_obj[k] < val_min:
                val_min = c_obj[k]
                col_pivot = k

        if col_pivot == -1:
            print("\n✔  Solution optimale atteinte !")
            break

        ligne_pivot = -1
        ratio_min = float('inf')
        for j in range(n_cons):
            if T[j][col_pivot] > 1e-9:
                ratio = T[j][n_total] / T[j][col_pivot]
                if ratio < ratio_min:
                    ratio_min = ratio
                    ligne_pivot = j

        if ligne_pivot == -1:
            print("\n✘  Problème non borné (solution infinie) !")
            return None, None, None

        iteration += 1

        print(f"\n  ► Itération {iteration}")
        print(f"    Variable entrante : {var_names[col_pivot]}")
        print(f"    Variable sortante : {var_names[basis[ligne_pivot]]}")
        print(f"    Élément pivot     : {round(T[ligne_pivot][col_pivot], 4)}")

        # Pivot
        pivot_val = T[ligne_pivot][col_pivot]
        T[ligne_pivot] = [x / pivot_val for x in T[ligne_pivot]]

        for j in range(n_cons):
            if j != ligne_pivot:
                f = T[j][col_pivot]
                T[j] = [T[j][k] - f * T[ligne_pivot][k] for k in range(n_total + 1)]

        f_obj = c_obj[col_pivot]
        c_obj = [c_obj[k] - f_obj * T[ligne_pivot][k] for k in range(n_total + 1)]

        basis[ligne_pivot] = col_pivot

        afficher_tableau(T, basis, var_names, n_total, c_obj,
                         titre=f"TABLEAU — ITÉRATION {iteration}")

        # Historique pour les graphes
        z_courant = -c_obj[n_total] if obj_type == 'max' else c_obj[n_total]
        historique_z.append(z_courant)
        x_courant = [0.0] * n_vars
        for j in range(n_cons):
            if basis[j] < n_vars:
                x_courant[basis[j]] = T[j][n_total]
        historique_x.append(x_courant[:])

    # Vérifier faisabilité
    for j in range(n_cons):
        if basis[j] >= slot_a and abs(T[j][n_total]) > 1e-6:
            print("\n✘  Problème infaisable (aucune solution admissible) !")
            return None, None, None

    x_vals = [0.0] * n_vars
    for j in range(n_cons):
        if basis[j] < n_vars:
            x_vals[basis[j]] = T[j][n_total]

    z = -c_obj[n_total] if obj_type == 'max' else c_obj[n_total]
    return x_vals, z, (historique_z, historique_x)


# ─────────────────────────────────────────────
#  GRAPHE MATPLOTLIB
# ─────────────────────────────────────────────

def tracer_graphe(n_vars, obj_type, obj_coeffs, contraintes,
                  x_vals, z_opt, historique_z, historique_x):
    """
    Trace des graphes matplotlib pour visualiser les résultats du simplexe.
    
    Paramètres:
    - n_vars: Nombre de variables
    - obj_type: Type d'objectif ('max' ou 'min')
    - obj_coeffs: Coefficients de la fonction objectif
    - contraintes: Liste des contraintes
    - x_vals: Valeurs optimales des variables
    - z_opt: Valeur optimale de Z
    - historique_z: Historique des valeurs de Z par itération
    - historique_x: Historique des valeurs des variables par itération
    """
    ACCENTS = ['#7c83ff', '#43e97b', '#f7971e', '#c471ed', '#12c2e9', '#f64f59']
    GREEN = '#43e97b'
    WHITE = '#ffffff'

    n_iters = len(historique_z)
    iters   = list(range(n_iters))

    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    plt.suptitle('Méthode du Simplexe — Résultats',
                 color=TXT, fontsize=15, fontweight='bold', y=0.98)

    def style_ax(ax, title):
        ax.set_facecolor(AX_BG)
        ax.set_title(title, color=TXT, fontsize=11, pad=8)
        ax.tick_params(colors=DIM)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID)
        ax.grid(color=GRID, linewidth=0.5, linestyle='--', alpha=0.7)

    # ── Graphe 1 : Évolution de Z ──────────────────────────────
    ax1 = fig.add_subplot(2, 3, 1)
    style_ax(ax1, 'Évolution de Z par itération')

    if n_iters > 0:
        ax1.plot(iters, historique_z, color=ACCENTS[0], linewidth=2.5,
                 marker='o', markersize=8, markerfacecolor=WHITE, zorder=5)
        ax1.fill_between(iters, historique_z, alpha=0.12, color=ACCENTS[0])
        ax1.axhline(y=z_opt, color=GREEN, linestyle='--', linewidth=1.8,
                    alpha=0.9, label=f'Z* = {z_opt:.4f}')
        for i, z in enumerate(historique_z):
            ax1.annotate(f'{z:.2f}', (i, z),
                         textcoords="offset points", xytext=(0, 11),
                         ha='center', fontsize=8, color=DIM)
        ax1.set_xticks(iters)
        ax1.set_xticklabels([f'It.{i+1}' for i in iters], color=DIM, fontsize=8)
        ax1.legend(facecolor=AX_BG, edgecolor=GRID, labelcolor=TXT, fontsize=8)
    else:
        ax1.text(0.5, 0.5, 'Solution initiale\ndéjà optimale',
                 ha='center', va='center', color=DIM,
                 fontsize=11, transform=ax1.transAxes)

    ax1.set_xlabel('Itération', color=DIM, fontsize=9)
    ax1.set_ylabel(f'Z ({obj_type.upper()})', color=DIM, fontsize=9)

    # ── Graphe 2 : Évolution des variables xi ──────────────────
    ax2 = fig.add_subplot(2, 3, 2)
    style_ax(ax2, 'Évolution des variables xi')

    if n_iters > 0:
        for i in range(n_vars):
            vals = [hx[i] for hx in historique_x]
            ax2.plot(iters, vals, color=ACCENTS[i % len(ACCENTS)],
                     linewidth=2, marker='s', markersize=6, label=f'x{i+1}')
        ax2.set_xticks(iters)
        ax2.set_xticklabels([f'It.{i+1}' for i in iters], color=DIM, fontsize=8)
        ax2.legend(facecolor=AX_BG, edgecolor=GRID, labelcolor=TXT, fontsize=8)
    else:
        for i in range(n_vars):
            ax2.bar(f'x{i+1}', x_vals[i], color=ACCENTS[i % len(ACCENTS)])

    ax2.set_xlabel('Itération', color=DIM, fontsize=9)
    ax2.set_ylabel('Valeur', color=DIM, fontsize=9)

    # ── Graphe 3 : Barres solution optimale ────────────────────
    ax3 = fig.add_subplot(2, 3, 3)
    style_ax(ax3, 'Solution optimale x*')
    ax3.grid(axis='y', color=GRID, linewidth=0.5, linestyle='--')
    ax3.grid(axis='x', visible=False)

    labels = [f'x{i+1}' for i in range(n_vars)]
    bar_colors = [ACCENTS[i % len(ACCENTS)] for i in range(n_vars)]
    bars = ax3.bar(labels, x_vals, color=bar_colors,
                   edgecolor=WHITE, linewidth=0.5, width=0.5)

    max_val = max(x_vals) if max(x_vals) > 0 else 1
    for bar, val in zip(bars, x_vals):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + max_val * 0.03,
                 f'{val:.4f}', ha='center', va='bottom',
                 color=TXT, fontsize=9, fontweight='bold')

    ax3.tick_params(axis='x', colors=TXT, labelsize=10)
    ax3.set_ylabel('Valeur', color=DIM, fontsize=9)

    # Annoter Z*
    ax3.text(0.97, 0.97, f'Z* = {z_opt:.4f}',
             ha='right', va='top', color=GREEN,
             fontsize=10, fontweight='bold', transform=ax3.transAxes,
             bbox=dict(boxstyle='round,pad=0.4', facecolor=AX_BG, edgecolor=GRID))

    # ── Graphe 4 : Région faisable 2D ─────────────────────────
    ax4 = fig.add_subplot(2, 3, (4, 5))
    style_ax(ax4, 'Région faisable & contraintes (2D)')

    if n_vars == 2:
        con_colors = ['#f7971e', '#c471ed', '#12c2e9', '#f64f59', '#43e97b']

        # Bornes du graphe
        vals_rhs = [c['rhs'] for c in contraintes if c['rhs'] > 0]
        lim = max(vals_rhs) * 1.4 if vals_rhs else 10
        lim = max(lim, x_vals[0] * 1.5, x_vals[1] * 1.5, 1)

        x1 = np.linspace(0, lim, 600)
        x1g, x2g = np.meshgrid(np.linspace(0, lim, 400),
                                np.linspace(0, lim, 400))

        feasible = np.ones(x1g.shape, dtype=bool)
        for c in contraintes:
            a1, a2 = c['coeffs'][0], c['coeffs'][1]
            lhs_g = a1 * x1g + a2 * x2g
            if c['type'] == '<=':
                feasible &= (lhs_g <= c['rhs'] + 1e-9)
            elif c['type'] == '>=':
                feasible &= (lhs_g >= c['rhs'] - 1e-9)
            else:
                feasible &= (np.abs(lhs_g - c['rhs']) <= lim * 0.01)
        feasible &= (x1g >= 0) & (x2g >= 0)

        # Zone faisable colorée
        ax4.contourf(x1g, x2g, feasible.astype(float),
                     levels=[0.5, 1.5], colors=[ACCENTS[0]], alpha=0.15)
        ax4.contour(x1g, x2g, feasible.astype(float),
                    levels=[0.5], colors=[ACCENTS[0]], linewidths=0.8, alpha=0.4)

        # Droites des contraintes
        for idx, c in enumerate(contraintes):
            a1, a2 = c['coeffs'][0], c['coeffs'][1]
            rhs = c['rhs']
            col = con_colors[idx % len(con_colors)]
            lbl = f"C{idx+1}: {a1}x1 + {a2}x2 {c['type']} {rhs}"
            if abs(a2) > 1e-9:
                x2_line = (rhs - a1 * x1) / a2
                mask = (x2_line >= -lim * 0.05) & (x2_line <= lim * 1.05)
                ax4.plot(x1[mask], x2_line[mask], color=col,
                         linewidth=2, label=lbl)
            elif abs(a1) > 1e-9:
                xv = rhs / a1
                ax4.axvline(x=xv, color=col, linewidth=2, label=lbl)

        # Droite Z optimale
        if abs(obj_coeffs[1]) > 1e-9:
            x2_opt = (z_opt - obj_coeffs[0] * x1) / obj_coeffs[1]
            ax4.plot(x1, x2_opt, color=GREEN, linewidth=2.5,
                     linestyle='--', label=f'Z* = {z_opt:.4f}')

        # Chemin des itérations
        if len(historique_x) >= 2:
            px = [0.0] + [hx[0] for hx in historique_x]
            py = [0.0] + [hx[1] for hx in historique_x]
            ax4.plot(px, py, color=WHITE, linewidth=1.5, linestyle=':',
                     marker='D', markersize=5, markerfacecolor=WHITE,
                     alpha=0.55, label='Chemin simplexe', zorder=8)
            for k in range(len(px)):
                ax4.annotate(f'It.{k}', (px[k], py[k]),
                             textcoords="offset points", xytext=(6, 6),
                             fontsize=7, color=DIM)

        # Point optimal
        ax4.plot(x_vals[0], x_vals[1], '*', color=GREEN, markersize=18,
                 zorder=10, label=f'Optimal ({x_vals[0]:.3f}, {x_vals[1]:.3f})')

        ax4.set_xlim(0, lim)
        ax4.set_ylim(0, lim)
        ax4.set_xlabel('x1', color=DIM, fontsize=10)
        ax4.set_ylabel('x2', color=DIM, fontsize=10)
        ax4.legend(facecolor=AX_BG, edgecolor=GRID, labelcolor=TXT,
                   fontsize=8, loc='upper right',
                   framealpha=0.85)

    else:
        ax4.axis('off')
        ax4.text(0.5, 0.5,
                 f"Graphe 2D disponible\nseulement avec 2 variables.\n\n"
                 f"Vous avez {n_vars} variables.\n"
                 f"Consultez les graphes\nci-dessus pour les résultats.",
                 ha='center', va='center', color=DIM, fontsize=12,
                 transform=ax4.transAxes,
                 bbox=dict(boxstyle='round,pad=1', facecolor=AX_BG,
                           edgecolor=GRID, linewidth=1))

    # ── Graphe 5 : Récapitulatif ───────────────────────────────
    ax5 = fig.add_subplot(2, 3, 6)
    ax5.set_facecolor(AX_BG)
    ax5.axis('off')
    ax5.set_title('Récapitulatif', color=TXT, fontsize=11, pad=8)

    lignes = [
        ('Objectif',    obj_type.upper(),         ACCENTS[0]),
        ('Itérations',  str(len(historique_z)),   ACCENTS[2]),
        ('Contraintes', str(len(contraintes)),     ACCENTS[2]),
        ('',            '',                        TXT),
        ('Z*',          f'{z_opt:.6f}',            GREEN),
        ('',            '',                        TXT),
    ]
    for i in range(n_vars):
        lignes.append((f'x{i+1}', f'{x_vals[i]:.6f}',
                       ACCENTS[i % len(ACCENTS)]))

    y = 0.95
    for key, val, col in lignes:
        if not key and not val:
            y -= 0.03
            continue
        ax5.text(0.05, y, key, color=DIM, fontsize=9.5,
                 transform=ax5.transAxes, va='top')
        ax5.text(0.58, y, val, color=col, fontsize=9.5, fontweight='bold',
                 transform=ax5.transAxes, va='top')
        y -= 0.09

    # Bordure
    from matplotlib.patches import FancyBboxPatch
    ax5.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96,
                                  boxstyle="round,pad=0.01",
                                  linewidth=1, edgecolor=GRID,
                                  facecolor='none',
                                  transform=ax5.transAxes))

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('simplexe_graphe.png', dpi=150, bbox_inches='tight',
                facecolor=BG)
    print("\n  📊 Graphe sauvegardé  →  simplexe_graphe.png")
    plt.show()


# ─────────────────────────────────────────────
#  SAISIE UTILISATEUR
# ─────────────────────────────────────────────

def saisir_float(msg):
    """
    Demande à l'utilisateur de saisir un nombre flottant avec validation.
    
    Paramètre:
    - msg: Message à afficher pour la saisie
    
    Retourne:
    - Le nombre flottant saisi
    """
    while True:
        try:
            return float(input(msg))
        except ValueError:
            print("  ⚠  Entrez un nombre valide (ex: 3  ou  2.5).")

def saisir_int(msg, min_val=1, max_val=10):
    """
    Demande à l'utilisateur de saisir un entier dans une plage donnée avec validation.
    
    Paramètres:
    - msg: Message à afficher pour la saisie
    - min_val: Valeur minimale acceptée (défaut: 1)
    - max_val: Valeur maximale acceptée (défaut: 10)
    
    Retourne:
    - L'entier saisi
    """
    while True:
        try:
            val = int(input(msg))
            if min_val <= val <= max_val:
                return val
            print(f"  ⚠  Entrez un entier entre {min_val} et {max_val}.")
        except ValueError:
            print("  ⚠  Entrez un entier valide.")

def saisir_type(msg):
    """
    Demande à l'utilisateur de saisir un type de contrainte (<=, >=, =) avec validation.
    
    Paramètre:
    - msg: Message à afficher pour la saisie
    
    Retourne:
    - Le type de contrainte saisi
    """
    while True:
        val = input(msg).strip()
        if val in ('<=', '>=', '='):
            return val
        print("  ⚠  Tapez  <=  ou  >=  ou  =")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():
    """
    Fonction principale qui gère l'interface utilisateur pour saisir le problème
    d'optimisation et lancer la résolution par la méthode du simplexe.
    """
    print("\n╔══════════════════════════════════════════════╗")
    print("║      SOLVEUR SIMPLEXE  —  MIN & MAX          ║")
    print("║      Tableaux + Graphe matplotlib            ║")
    print("╚══════════════════════════════════════════════╝\n")

    while True:
        obj_type = input("Maximiser ou Minimiser ? (max/min) : ").strip().lower()
        if obj_type in ('max', 'min'):
            break
        print("  ⚠  Tapez 'max' ou 'min'.")

    n_vars = saisir_int("Nombre de variables  (1-6) : ", 1, 6)
    n_cons = saisir_int("Nombre de contraintes(1-8) : ", 1, 8)

    print(f"\n─── Fonction objectif  {obj_type.upper()} Z ───")
    obj_coeffs = []
    for i in range(n_vars):
        obj_coeffs.append(saisir_float(f"  Coefficient de x{i+1} : "))
    termes = "  +  ".join(f"{obj_coeffs[i]}·x{i+1}" for i in range(n_vars))
    print(f"  → {obj_type.upper()} Z  =  {termes}\n")

    print("─── Contraintes ───")
    contraintes = []
    for j in range(n_cons):
        print(f"\n  Contrainte {j+1} :")
        coeffs = []
        for i in range(n_vars):
            coeffs.append(saisir_float(f"    Coefficient de x{i+1} : "))
        ctype = saisir_type(f"    Type  (<=  >=  =)     : ")
        rhs   = saisir_float(f"    Membre droit (RHS)    : ")
        contraintes.append({'coeffs': coeffs, 'type': ctype, 'rhs': rhs})
        t = "  +  ".join(f"{coeffs[i]}·x{i+1}" for i in range(n_vars))
        print(f"    → {t}  {ctype}  {rhs}")

    print("\n" + "═" * 62)
    print("  RÉSOLUTION  —  MÉTHODE DU SIMPLEXE")
    print("═" * 62)

    x_vals, z_opt, historique = simplexe(n_vars, n_cons, obj_type,
                                          obj_coeffs, contraintes)
    if x_vals is None:
        return

    historique_z, historique_x = historique

    print("\n╔══════════════════════════════════════════════╗")
    print("║         ✔  SOLUTION OPTIMALE                 ║")
    print("╚══════════════════════════════════════════════╝")
    for i in range(n_vars):
        print(f"   x{i+1}  =  {round(x_vals[i], 6)}")
    print(f"\n   Z*  ({obj_type.upper()})  =  {round(z_opt, 6)}")
    print(f"   Itérations           : {len(historique_z)}\n")

    choix = input("Afficher le graphe matplotlib ? (o/n) : ").strip().lower()
    if choix in ('o', 'oui', 'y', 'yes', ''):
        tracer_graphe(n_vars, obj_type, obj_coeffs, contraintes,
                      x_vals, z_opt, historique_z, historique_x)


if __name__ == "__main__":
    main()