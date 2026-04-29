"""
Méthode du Simplexe — Min & Max
Tableaux affichés à chaque itération + Graphe région faisable 2D

Installation requise :
    pip install matplotlib numpy
"""

import numpy as np
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────
#  AFFICHAGE DU TABLEAU EN CONSOLE
# ─────────────────────────────────────────────

def afficher_tableau(T, basis, var_names, n_total, c_obj=None, titre=""):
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

def simplexe(n_vars, n_cons, obj_type, obj_coeffs, contraintes):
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

        z_courant = -c_obj[n_total] if obj_type == 'max' else c_obj[n_total]
        historique_z.append(z_courant)
        x_courant = [0.0] * n_vars
        for j in range(n_cons):
            if basis[j] < n_vars:
                x_courant[basis[j]] = T[j][n_total]
        historique_x.append(x_courant[:])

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
#  GRAPHE — RÉGION FAISABLE 2D UNIQUEMENT
# ─────────────────────────────────────────────

def tracer_graphe(n_vars, obj_type, obj_coeffs, contraintes,
                  x_vals, z_opt, historique_z, historique_x):

    BG      = '#0f1117'
    AX_BG   = '#1a1d27'
    GRID    = '#2a2d3a'
    TXT     = '#e8eaf6'
    DIM     = '#8892b0'
    ACCENTS = ['#7c83ff', '#43e97b', '#f7971e', '#c471ed', '#12c2e9', '#f64f59']
    GREEN   = '#43e97b'
    WHITE   = '#ffffff'

    if n_vars != 2:
        print("\n  ⚠  Le graphe 2D est disponible uniquement avec 2 variables.")
        return

    fig, ax = plt.subplots(figsize=(10, 8), facecolor=BG)
    ax.set_facecolor(AX_BG)
    ax.set_title('Région faisable & contraintes — Méthode du Simplexe',
                 color=TXT, fontsize=13, fontweight='bold', pad=14)
    ax.tick_params(colors=DIM)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.grid(color=GRID, linewidth=0.5, linestyle='--', alpha=0.7)

    con_colors = ['#f7971e', '#c471ed', '#12c2e9', '#f64f59', '#43e97b',
                  '#7c83ff', '#ff6b6b', '#ffd93d']

    # Bornes du graphe
    vals_rhs = [c['rhs'] for c in contraintes if c['rhs'] > 0]
    lim = max(vals_rhs) * 1.4 if vals_rhs else 10
    lim = max(lim, x_vals[0] * 1.5, x_vals[1] * 1.5, 1)

    x1 = np.linspace(0, lim, 800)
    x1g, x2g = np.meshgrid(np.linspace(0, lim, 500),
                            np.linspace(0, lim, 500))

    # Calculer la région faisable
    feasible = np.ones(x1g.shape, dtype=bool)
    for c in contraintes:
        a1, a2 = c['coeffs'][0], c['coeffs'][1]
        lhs_g  = a1 * x1g + a2 * x2g
        if c['type'] == '<=':
            feasible &= (lhs_g <= c['rhs'] + 1e-9)
        elif c['type'] == '>=':
            feasible &= (lhs_g >= c['rhs'] - 1e-9)
        else:
            feasible &= (np.abs(lhs_g - c['rhs']) <= lim * 0.01)
    feasible &= (x1g >= 0) & (x2g >= 0)

    # Zone faisable colorée
    ax.contourf(x1g, x2g, feasible.astype(float),
                levels=[0.5, 1.5], colors=[ACCENTS[0]], alpha=0.18)
    ax.contour(x1g, x2g, feasible.astype(float),
               levels=[0.5], colors=[ACCENTS[0]], linewidths=1.0, alpha=0.5)

    # Droites des contraintes
    for idx, c in enumerate(contraintes):
        a1, a2 = c['coeffs'][0], c['coeffs'][1]
        rhs    = c['rhs']
        col    = con_colors[idx % len(con_colors)]
        lbl    = f"C{idx+1} : {a1}·x1 + {a2}·x2  {c['type']}  {rhs}"

        if abs(a2) > 1e-9:
            x2_line = (rhs - a1 * x1) / a2
            mask = (x2_line >= -lim * 0.05) & (x2_line <= lim * 1.1)
            ax.plot(x1[mask], x2_line[mask], color=col,
                    linewidth=2.2, label=lbl)
        elif abs(a1) > 1e-9:
            xv = rhs / a1
            ax.axvline(x=xv, color=col, linewidth=2.2, label=lbl)

    # Droite Z optimale
    if abs(obj_coeffs[1]) > 1e-9:
        x2_opt = (z_opt - obj_coeffs[0] * x1) / obj_coeffs[1]
        ax.plot(x1, x2_opt, color=GREEN, linewidth=2.5,
                linestyle='--', label=f'Z* = {z_opt:.4f}  ({obj_type.upper()})')

    # Chemin parcouru par le simplexe
    if len(historique_x) >= 1:
        px = [0.0] + [hx[0] for hx in historique_x]
        py = [0.0] + [hx[1] for hx in historique_x]
        ax.plot(px, py, color=WHITE, linewidth=1.8, linestyle=':',
                marker='D', markersize=6, markerfacecolor=WHITE,
                alpha=0.6, label='Chemin simplexe', zorder=8)
        for k in range(len(px)):
            label_it = f'It.{k}' if k > 0 else 'Départ'
            ax.annotate(label_it, (px[k], py[k]),
                        textcoords="offset points", xytext=(8, 8),
                        fontsize=8, color=DIM,
                        bbox=dict(boxstyle='round,pad=0.2',
                                  facecolor=AX_BG, edgecolor='none', alpha=0.7))

    # Point optimal (étoile)
    ax.plot(x_vals[0], x_vals[1], '*', color=GREEN, markersize=20,
            zorder=10,
            label=f'Point optimal  x1={x_vals[0]:.4f},  x2={x_vals[1]:.4f}')

    # Axes et limites
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel('x1', color=DIM, fontsize=11)
    ax.set_ylabel('x2', color=DIM, fontsize=11)
    ax.axhline(0, color=GRID, linewidth=1)
    ax.axvline(0, color=GRID, linewidth=1)

    # Légende
    ax.legend(facecolor=AX_BG, edgecolor=GRID, labelcolor=TXT,
              fontsize=9, loc='upper right', framealpha=0.9)

    # Annotation Z* dans le coin
    ax.text(0.02, 0.98,
            f"Z* ({obj_type.upper()}) = {z_opt:.6f}\nx1 = {x_vals[0]:.4f}\nx2 = {x_vals[1]:.4f}",
            ha='left', va='top', color=GREEN, fontsize=10, fontweight='bold',
            transform=ax.transAxes,
            bbox=dict(boxstyle='round,pad=0.6', facecolor=AX_BG,
                      edgecolor=GRID, linewidth=1))

    plt.tight_layout()
    plt.savefig('simplexe_graphe.png', dpi=150, bbox_inches='tight',
                facecolor=BG)
    print("\n  📊 Graphe sauvegardé  →  simplexe_graphe.png")
    plt.show()


# ─────────────────────────────────────────────
#  SAISIE UTILISATEUR
# ─────────────────────────────────────────────
 
def saisir_float(msg):
    while True:
        try:
            return float(input(msg))
        except ValueError:
            print("  ⚠  Entrez un nombre valide (ex: 3  ou  2.5).")

def saisir_int(msg, min_val=1, max_val=10):
    while True:
        try:
            val = int(input(msg))
            if min_val <= val <= max_val:
                return val
            print(f"   Entrez un entier entre{min_val} et {max_val}.")
        except ValueError:
            print("  l'entier choisis et invalide.")

def saisir_type(msg):
    while True:
        val = input(msg).strip()
        if val in ('<=', '>=', '='):
            return val
        print("Vous devez choisis l'un des operateur suivent <=  ou  >=  ou  =")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():

    while True:
        obj_type = input("Maximiser ou Minimiser ? : ").strip().lower()
        if obj_type in ('max', 'min'):
            break
        print("  Tapez 'max' ou 'min'.")

    n_vars = saisir_int("Nombre de variables   : ")
    n_cons = saisir_int("Nombre de contraintes : ")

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
    print("  MÉTHODE DU SIMPLEXE")
    print("═" * 62)

    x_vals, z_opt, historique = simplexe(n_vars, n_cons, obj_type,
                                          obj_coeffs, contraintes)
    if x_vals is None:
        return

    historique_z, historique_x = historique
    for i in range(n_vars):
        print(f"   x{i+1}  =  {round(x_vals[i], 6)}")
    print(f"\n   Z*  ({obj_type.upper()})  =  {round(z_opt, 6)}")
    print(f"   Itérations  : {len(historique_z)}\n")

    if n_vars == 2:
        choix = input("Afficher le graphe région faisable ? (o/n) : ").strip().lower()
        if choix in ('o', 'oui', 'y', 'yes', ''):
            tracer_graphe(n_vars, obj_type, obj_coeffs, contraintes,
                          x_vals, z_opt, historique_z, historique_x)
    else:
        print("  ℹ  Graphe disponible uniquement avec 2 variables.")


if __name__ == "__main__":
    main()