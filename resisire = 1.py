import numpy as np  # Bibliothèque pour amnipuler les tableaux 
import tkinter as tk  # Bibliothèque pour créer l'interface graphique 
from tkinter import ttk, messagebox, scrolledtext  # Extensions de Tkinter pour les (boutons stylisés, boîtes de dialogue, texte défilant)
import matplotlib.pyplot as plt  # Bibliothèque pour tracer des graphiques 
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # Intégration de matplotlib dans Tkinter pour afficher les graphiques dans la fenaitre
from scipy.optimize import linprog  # bibliotheque qui importe les fonction pour aider a calculer avec simplex

def solveur_simplexe_manuel(nb_vars, nb_cons, c, A, b, type_prob, log_widget):
    """ 
    Cette fonction implémente l'algorithme du simplexe pour résoudre un problème
    de programmation linéaire. Elle construit le tableau initial, effectue les
    pivotages jusqu'à l'optimalité
    """
    # Fonction interne pour ajouter du texte au widget de log (zone de texte défilante)
    def log(texte):
        log_widget.config(state='normal')  # Active le widget 
        log_widget.insert(tk.END, texte + "\n")  # Ajoute le texte à la fin
        log_widget.see(tk.END)  # Fait défiler automatiquement vers le bas
        log_widget.config(state='disabled')  # Désactive l'édition pour éviter les modifications manuelles

    """Fonction interne pour afficher le tableau du simplexe dans le log"""
    def afficher_tableau(tab, iteration):
        log(f"\n--- TABLEAU SIMPLEX : Itération {iteration} ---")
        lignes = np.round(tab, 2)  # Arrondit les valeurs pour un affichage propre
        for ligne in lignes:
            # Formate chaque ligne avec des espaces fixes pour l'alignement
            log("  " + "  ".join(f"{v:8.2f}" for v in ligne))

    # Préparation pour gérer les minimisations : transforme en maximisation si nécessaire
    c_sign = 1 if type_prob == 'max' else -1  # Signe pour ajuster la fonction objectif
    c_travail = np.array(c, dtype=float) * c_sign  # Coefficients ajustés

    """Construction du tableau du simplexe : nb_cons lignes + 1 ligne objectif
     Colonnes : nb_vars variables + nb_cons variables d'écart + 1 colonne constante"""
    tab = np.zeros((nb_cons + 1, nb_vars + nb_cons + 1))
    for i in range(nb_cons):
        tab[i, :nb_vars]     = A[i]  # Coefficients des variables dans la contrainte i
        tab[i, nb_vars + i]  = 1     # Variable d'écart s_i = 1 (forme standard <=)
        tab[i, -1]           = b[i]  # Terme constant b_i
    tab[-1, :nb_vars] = -c_travail  # Ligne objectif (négative pour maximisation)

    it = 0
    afficher_tableau(tab, it)  # Affiche le tableau initial

    # Boucle de pivotage : continue tant qu'il y a des coefficients négatifs dans la ligne objectif
    while any(tab[-1, :-1] < -1e-9):
        it += 1
        col_p = int(np.argmin(tab[-1, :-1]))  # Colonne pivot 

        # Calcul des ratios pour déterminer la ligne pivot (contrainte la plus limitante)
        ratios = []
        for i in range(nb_cons):
            val = tab[i, col_p]
            ratios.append(tab[i, -1] / val if val > 0 else np.inf)  # Évite division par zéro

        row_p = int(np.argmin(ratios))  # Ligne pivot (ratio minimum positif)
        if ratios[row_p] == np.inf:
            log("\n Erreur : Le problème est non borné.")  # Pas de solution finie
            return None, None

        # Pivotage : normalise la ligne pivot par la devision sur le pivot 
        piv_val = tab[row_p, col_p]
        tab[row_p, :] /= piv_val  # Normalisation
        for i in range(nb_cons + 1):
            if i != row_p:
                tab[i, :] -= tab[i, col_p] * tab[row_p, :]  # Élimination de lancienne ligne du tableux

        afficher_tableau(tab, it)  # Affiche le tableau après pivotage

    # Affichage des résultats finaux
    log("\n" + "=" * 40)
    log("         RÉSULTATS FINAUX")
    log("=" * 40)

    # Extraction des valeurs des variables de base
    sol = np.zeros(nb_vars)
    for j in range(nb_vars):
        colonne = tab[:-1, j]  # Colonne de la variable j
        if np.count_nonzero(np.round(colonne, 5)) == 1 and np.isclose(np.sum(colonne), 1):
            # La variable est en base si sa colonne a un 1 et des 0 ailleurs
            idx = int(np.where(np.isclose(colonne, 1))[0][0])
            sol[j] = tab[idx, -1]  # Valeur de la variable
            log(f"  x{j+1} = {round(sol[j], 4)}")
        else:
            log(f"  x{j+1} = 0.0")  # Variable non en base

    # Valeur de la fonction objectif
    val_z = tab[-1, -1] * (1 if type_prob == 'max' else -1)  # Ajuste le signe
    log(f"\n  Z* ({type_prob.upper()}) = {round(val_z, 4)}")
    log("=" * 40)
    return sol, val_z  # Retourne la solution et la valeur optimale


def tracer_2d(nb_vars, nb_cons, c, A, b, type_prob, frame_graph):
    """cest la fonction responsable de tracer le graphe

    Cette fonction crée un graphique matplotlib pour visualiser la région réalisable
    et la solution optimale. Le graphique est intégré dans un cadre Tkinter.
    """
    # Supprime les anciens widgets dans le cadre du graphique
    for widget in frame_graph.winfo_children():
        widget.destroy()

    # Préparation pour linprog : transforme maximisation en minimisation si nécessaire
    c_sign = -1 if type_prob == "max" else 1
    # Appel à linprog pour résoudre le problème et obtenir la solution optimale
    res = linprog([c_sign * x for x in c], A_ub=A, b_ub=b,
                  bounds=[(0, None)] * nb_vars, method='highs')

    # Création de la figure matplotlib avec un thème sombre
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor('#1e1e2e')  # Couleur de fond de la figure
    ax.set_facecolor('#1e1e2e')  # Couleur de fond des axes
    ax.tick_params(colors='white')  # Couleur des graduations
    ax.spines[:].set_color('#444')  # Couleur des bords des axes

    # Définition des limites du graphique
    limit = max(b) * 1.3 if b else 10
    x = np.linspace(0, limit, 500)  # Points pour tracer les droites

    # Couleurs pour différencier les contraintes
    colors = ['#00d4ff', '#ff6b35', '#a78bfa', '#34d399', '#f472b6']

    # Tracé des droites de contraintes
    for i in range(nb_cons):
        a1, a2 = A[i]
        val_b  = b[i]
        color  = colors[i % len(colors)]  # Couleur cyclique
        if a2 != 0:
            # Droite normale : a1*x1 + a2*x2 = b => x2 = (b - a1*x1)/a2
            ax.plot(x, (val_b - a1 * x) / a2, color=color,
                    label=f'C{i+1}', linewidth=2)
        else:
            # Droite verticale si a2 = 0
            ax.axvline(x=val_b / a1, color=color,
                       label=f'C{i+1}', linewidth=2)

    # Remplissage de la zone réalisable : intersection de toutes les contraintes
    d  = np.linspace(0, limit, 500)
    x1, x2 = np.meshgrid(d, d)  # Grille de points
    zone = (x1 >= 0) & (x2 >= 0)  # Variables non négatives
    for i in range(nb_cons):
        zone &= (A[i][0] * x1 + A[i][1] * x2 <= b[i])  # Chaque contrainte
    # Affiche la zone en vert avec transparence
    ax.imshow(zone.astype(int), extent=(0, limit, 0, limit),
              origin="lower", cmap="YlGn", alpha=0.25)

    # Affichage de la solution optimale si trouvée
    if res.success:
        ax.scatter(res.x[0], res.x[1], color='#ff4444', s=120,
                   zorder=5, label='Optimal')  # Point rouge pour l'optimum

    # Configuration des axes et légendes
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel('x1', color='white')  # Étiquette axe x
    ax.set_ylabel('x2', color='white')  # Étiquette axe y
    ax.legend(facecolor='#2a2a3e', labelcolor='white', fontsize=8)  # Légende stylisée
    ax.grid(True, linestyle=':', color='#333')  # Grille
    ax.set_title('Région réalisable', color='white', fontsize=10)  # Titre
    fig.tight_layout()  # Ajuste la mise en page

    # Intégration du graphique dans Tkinter
    canvas = FigureCanvasTkAgg(fig, master=frame_graph)  # Crée le canvas
    canvas.draw()  # Dessine le graphique
    canvas.get_tk_widget().pack(fill='both', expand=True)  # Ajoute à la fenêtre


# ─────────────────────────────────────────────
#  INTERFACE GRAPHIQUE
# ─────────────────────────────────────────────

class SimplexApp(tk.Tk):
    """Classe principale de l'application Tkinter pour le solveur simplexe.

    Cette classe crée une fenêtre avec une interface utilisateur moderne :
    Utilise ttk pour des widgets stylisés et matplotlib pour les graphiques.
    """
    def __init__(self):
        super().__init__()
        self.title("Solveur Simplexe")  # Titre de la fenêtre
        self.geometry("1050x720")  # Taille initiale de la fenêtre
        self.configure(bg='#0f0f1a')  # Couleur de fond sombre
        self.resizable(True, True)  # Permet le redimensionnement

        self._build_styles()  # Configure les styles des widgets
        self._build_ui()  # Construit l'interface utilisateur 

    # ── Styles ──────────────────────────────
    def _build_styles(self):
        style = ttk.Style(self)
        style.theme_use('clam')

        style.configure('TFrame',       background='#0f0f1a')
        style.configure('Card.TFrame',  background='#1a1a2e', relief='flat')
        style.configure('TLabel',       background='#0f0f1a',
                        foreground='#e2e8f0', font=('Courier New', 10))
        style.configure('Title.TLabel', background='#0f0f1a',
                        foreground='#00d4ff', font=('Courier New', 11, 'bold'))
        style.configure('Header.TLabel',background='#0f0f1a',
                        foreground='#a78bfa', font=('Courier New', 16, 'bold'))
        style.configure('TButton',
                        background='#00d4ff', foreground='#0f0f1a',
                        font=('Courier New', 10, 'bold'),
                        relief='flat', borderwidth=0, padding=(12, 6))
        style.map('TButton',
                  background=[('active', '#00b8d9')])
        style.configure('Danger.TButton',
                        background='#ff6b35', foreground='white',
                        font=('Courier New', 10, 'bold'), relief='flat')
        style.map('Danger.TButton',
                  background=[('active', '#e05a28')])
        style.configure('TRadiobutton',
                        background='#1a1a2e', foreground='#e2e8f0',
                        font=('Courier New', 10))
        style.configure('TEntry',
                        fieldbackground='#0d0d1f', foreground='#00ff88',
                        insertcolor='white', font=('Courier New', 10),
                        relief='flat')
        style.configure('TSpinbox',
                        fieldbackground='#0d0d1f', foreground='#00ff88',
                        font=('Courier New', 10))

    # ── UI principale ────────────────────────
    def _build_ui(self):
        # ── Titre ──
        ttk.Label(self, text="✦ SOLVEUR SIMPLEXE ✦",
                  style='Header.TLabel').pack(pady=(18, 4))
        ttk.Label(self, text="Minimisation  &  Maximisation",
                  foreground='#64748b', background='#0f0f1a',
                  font=('Courier New', 9)).pack(pady=(0, 14))

        # ── Panneau principal ──
        main = ttk.Frame(self)
        main.pack(fill='both', expand=True, padx=18, pady=(0, 18))
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(0, weight=1)

        # ── Colonne gauche : saisie ──
        left = tk.Frame(main, bg='#0f0f1a')
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 10))

        self._build_input_panel(left)

        # ── Colonne droite : log + graphe ──
        right = tk.Frame(main, bg='#0f0f1a')
        right.grid(row=0, column=1, sticky='nsew')
        right.rowconfigure(0, weight=3)
        right.rowconfigure(1, weight=2)
        right.columnconfigure(0, weight=1)

        self._build_log_panel(right)
        self._build_graph_panel(right)

    # ── Panneau de saisie ───────────────────
    def _build_input_panel(self, parent):
        card = tk.Frame(parent, bg='#1a1a2e', bd=0, relief='flat')
        card.pack(fill='both', expand=True, pady=(0, 10))

        tk.Label(card, text="PARAMÈTRES", fg='#00d4ff', bg='#1a1a2e',
                 font=('Courier New', 10, 'bold')).pack(anchor='w', padx=14, pady=(14, 8))

        sep = tk.Frame(card, bg='#00d4ff', height=1)
        sep.pack(fill='x', padx=14, pady=(0, 14))

        # ── Type : max / min ──
        row = tk.Frame(card, bg='#1a1a2e')
        row.pack(fill='x', padx=14, pady=4)
        tk.Label(row, text="Type :", fg='#94a3b8', bg='#1a1a2e',
                 font=('Courier New', 10), width=14, anchor='w').pack(side='left')

        self.type_var = tk.StringVar(value='max')
        for txt, val in [('MAX', 'max'), ('MIN', 'min')]:
            tk.Radiobutton(row, text=txt, variable=self.type_var, value=val,
                           bg='#1a1a2e', fg='#e2e8f0', selectcolor='#0d0d1f',
                           activebackground='#1a1a2e',
                           font=('Courier New', 10, 'bold')).pack(side='left', padx=6)

        # ── Nb variables ──
        self._spin_row(card, "Variables :", 'nb_vars', 1, 6, 2)

        # ── Nb contraintes ──
        self._spin_row(card, "Contraintes :", 'nb_cons', 1, 8, 2)

        # ── Bouton générer champs ──
        ttk.Button(card, text="▶  Générer les champs",
                   command=self._generer_champs).pack(fill='x', padx=14, pady=12)

        # ── Zone dynamique ──
        self.dyn_frame = tk.Frame(card, bg='#1a1a2e')
        self.dyn_frame.pack(fill='both', expand=True, padx=14, pady=(0, 10))

        # ── Bouton résoudre ──
        self.btn_solve = ttk.Button(card, text="⚡  RÉSOUDRE",
                                    command=self._resoudre)
        self.btn_solve.pack(fill='x', padx=14, pady=(4, 6))

        ttk.Button(card, text="🗑  Réinitialiser",
                   style='Danger.TButton',
                   command=self._reset).pack(fill='x', padx=14, pady=(0, 14))

        self.entries_obj  = []
        self.entries_cons = []

    def _spin_row(self, parent, label, attr, mn, mx, default):
        row = tk.Frame(parent, bg='#1a1a2e')
        row.pack(fill='x', padx=14, pady=4)
        tk.Label(row, text=label, fg='#94a3b8', bg='#1a1a2e',
                 font=('Courier New', 10), width=14, anchor='w').pack(side='left')
        var = tk.IntVar(value=default)
        setattr(self, attr, var)
        sb = tk.Spinbox(row, from_=mn, to=mx, textvariable=var, width=5,
                        bg='#0d0d1f', fg='#00ff88', insertbackground='white',
                        relief='flat', font=('Courier New', 10),
                        buttonbackground='#1a1a2e')
        sb.pack(side='left', padx=6)

    # ── Génération dynamique des champs ─────
    def _generer_champs(self):
        for w in self.dyn_frame.winfo_children():
            w.destroy()
        self.entries_obj  = []
        self.entries_cons = []

        nb_v = self.nb_vars.get()
        nb_c = self.nb_cons.get()

        # ── Objectif ──
        tk.Label(self.dyn_frame,
                 text=f"Coefficients Z (c1..c{nb_v}) :",
                 fg='#a78bfa', bg='#1a1a2e',
                 font=('Courier New', 9, 'bold')).pack(anchor='w', pady=(8, 3))

        row_obj = tk.Frame(self.dyn_frame, bg='#1a1a2e')
        row_obj.pack(fill='x')
        for j in range(nb_v):
            tk.Label(row_obj, text=f"c{j+1}", fg='#64748b', bg='#1a1a2e',
                     font=('Courier New', 8)).pack(side='left')
            e = tk.Entry(row_obj, width=6, bg='#0d0d1f', fg='#00ff88',
                         insertbackground='white', relief='flat',
                         font=('Courier New', 10), justify='center')
            e.pack(side='left', padx=3, pady=2)
            self.entries_obj.append(e)

        # ── Contraintes ──
        tk.Label(self.dyn_frame,
                 text=f"Contraintes (coefficients  |  b) :",
                 fg='#a78bfa', bg='#1a1a2e',
                 font=('Courier New', 9, 'bold')).pack(anchor='w', pady=(12, 3))

        for i in range(nb_c):
            tk.Label(self.dyn_frame, text=f"C{i+1} ≤",
                     fg='#ff6b35', bg='#1a1a2e',
                     font=('Courier New', 9, 'bold')).pack(anchor='w', pady=(4, 0))

            row_c = tk.Frame(self.dyn_frame, bg='#1a1a2e')
            row_c.pack(fill='x')
            ligne = []
            for j in range(nb_v):
                tk.Label(row_c, text=f"x{j+1}", fg='#64748b', bg='#1a1a2e',
                         font=('Courier New', 8)).pack(side='left')
                e = tk.Entry(row_c, width=5, bg='#0d0d1f', fg='#00ff88',
                             insertbackground='white', relief='flat',
                             font=('Courier New', 10), justify='center')
                e.pack(side='left', padx=2)
                ligne.append(e)

            # membre droit b
            tk.Label(row_c, text=" b:", fg='#64748b', bg='#1a1a2e',
                     font=('Courier New', 8)).pack(side='left', padx=(6, 0))
            eb = tk.Entry(row_c, width=6, bg='#0d1929', fg='#fbbf24',
                          insertbackground='white', relief='flat',
                          font=('Courier New', 10), justify='center')
            eb.pack(side='left', padx=3)
            ligne.append(eb)
            self.entries_cons.append(ligne)

    # ── Résolution ──────────────────────────
    def _resoudre(self):
        if not self.entries_obj:
            messagebox.showwarning("Attention", "Cliquez d'abord sur 'Générer les champs'.")
            return

        try:
            nb_v = self.nb_vars.get()
            nb_c = self.nb_cons.get()
            c    = [float(e.get()) for e in self.entries_obj]
            A, b = [], []
            for ligne in self.entries_cons:
                coeffs = [float(e.get()) for e in ligne[:-1]]
                bi     = float(ligne[-1].get())
                A.append(coeffs)
                b.append(bi)
        except ValueError:
            messagebox.showerror("Erreur de saisie",
                                 "Veuillez remplir tous les champs avec des nombres valides.")
            return

        # Vider le log
        self.log_box.config(state='normal')
        self.log_box.delete('1.0', tk.END)
        self.log_box.config(state='disabled')

        type_prob = self.type_var.get()
        sol, z = solveur_simplexe_manuel(nb_v, nb_c, c, A, b, type_prob, self.log_box)

        if sol is not None and nb_v == 2:
            tracer_2d(nb_v, nb_c, c, A, b, type_prob, self.graph_frame)

    # ── Log ─────────────────────────────────
    def _build_log_panel(self, parent):
        frame = tk.Frame(parent, bg='#0f0f1a')
        frame.grid(row=0, column=0, sticky='nsew', pady=(0, 8))
        frame.rowconfigure(1, weight=1)
        frame.columnconfigure(0, weight=1)

        tk.Label(frame, text="SIMPLEXE",
                 fg='#00d4ff', bg='#0f0f1a',
                 font=('Courier New', 10, 'bold')).grid(row=0, column=0,
                                                         sticky='w', pady=(0, 4))

        self.log_box = scrolledtext.ScrolledText(
            frame, state='disabled', wrap='none',
            bg='#050510', fg='#00ff88',
            font=('Courier New', 9),
            insertbackground='white',
            relief='flat', bd=0,
            selectbackground='#1e3a5f'
        )
        self.log_box.grid(row=1, column=0, sticky='nsew')

        # Colorisation des lignes "RÉSULTATS"
        self.log_box.tag_config('result', foreground='#fbbf24')
        self.log_box.tag_config('error',  foreground='#ff4444')

    # ── Graphe ──────────────────────────────
    def _build_graph_panel(self, parent):
        frame = tk.Frame(parent, bg='#0f0f1a')
        frame.grid(row=1, column=0, sticky='nsew')
        frame.rowconfigure(1, weight=1)
        frame.columnconfigure(0, weight=1)

        tk.Label(frame, text="GRAPHE (2 variables uniquement)",
                 fg='#00d4ff', bg='#0f0f1a',
                 font=('Courier New', 10, 'bold')).grid(row=0, column=0,
                                                         sticky='w', pady=(0, 4))

        self.graph_frame = tk.Frame(frame, bg='#1e1e2e', relief='flat')
        self.graph_frame.grid(row=1, column=0, sticky='nsew')

        # Placeholder
        tk.Label(self.graph_frame,
                 text="Le graphe apparaîtra ici\naprès la résolution d'un\nproblème à 2 variables.",
                 fg='#334155', bg='#1e1e2e',
                 font=('Courier New', 9), justify='center').pack(expand=True)

    # ── Reset ────────────────────────────────
    def _reset(self):
        for w in self.dyn_frame.winfo_children():
            w.destroy()
        self.entries_obj  = []
        self.entries_cons = []
        self.log_box.config(state='normal')
        self.log_box.delete('1.0', tk.END)
        self.log_box.config(state='disabled')
        for w in self.graph_frame.winfo_children():
            w.destroy()
        tk.Label(self.graph_frame,
                 text="Le graphe apparaîtra ici\naprès la résolution d'un\nproblème à 2 variables.",
                 fg='#334155', bg='#1e1e2e',
                 font=('Courier New', 9), justify='center').pack(expand=True)


"""l'ancement de l'aplication"""
if __name__ == "__main__":
    # Crée une instance de l'application SimplexApp
    app = SimplexApp()
    # Lance la boucle principale de Tkinter pour afficher la fenêtre et gérer les événements
    app.mainloop()