"""
Démo tkinter : architectures de systèmes multi-agents (SMA)

Problème : 8 agents ont chacun une valeur locale ; tous doivent connaître le
maximum. Les messages sont animés (points orange). Un message envoyé à un
agent en panne est perdu (point rouge).

Utilisation :
  - choisir une architecture dans la liste
  - cliquer sur un agent / coordinateur pour simuler sa PANNE (re-cliquer = réparer)
  - cliquer sur « Lancer » pour animer l'échange de messages
"""
import math
import random
import tkinter as tk
from tkinter import ttk

random.seed(7)
VAL = {f"A{i}": random.randint(10, 99) for i in range(8)}
AG = list(VAL)

BLEU, ORANGE, VERT, GRIS, ROUGE = "#2f5fa8", "#b5521b", "#2e9e5b", "#b8bcc6", "#d62828"
FOND, CARTE = "#f5f2ea", "#fffcf5"

DESC = {
    "Centralisée": "+ Simple, vision globale cohérente    − Point unique de défaillance, goulot d'étranglement",
    "Hiérarchique": "+ Passe à l'échelle, contrôle clair    − Rigide, remontée d'information lente",
    "Distribuée": "+ Robuste, flexible, ouverte    − Coordination coûteuse en messages",
    "Tableau noir": "+ Communication indirecte, modulaire    − Accès concurrents, contrôleur central",
    "Fédérée": "+ Interopérabilité, découverte de services    − Dépend des facilitateurs",
    "Holonique": "+ Récursive, adaptée aux systèmes complexes    − Conception délicate (ici : élection d'un nouveau chef)",
}


def cercle(cx, cy, r, n, start=-90):
    return [(cx + r * math.cos(math.radians(start + 360 * i / n)),
             cy + r * math.sin(math.radians(start + 360 * i / n))) for i in range(n)]


# ---------------------------------------------------------------- topologies
def topologie(arch):
    """Retourne (positions, arêtes, décors ovales, arêtes pointillées)."""
    pos, edges, ovals, dashed = {}, [], [], []
    if arch in ("Centralisée", "Tableau noir"):
        hub = "C" if arch == "Centralisée" else "BB"
        pos[hub] = (380, 230)
        for a, p in zip(AG, cercle(380, 230, 175, 8)):
            pos[a] = p
            edges.append((hub, a))
    elif arch == "Hiérarchique":
        pos.update({"R": (380, 50), "M1": (200, 160), "M2": (560, 160)})
        edges += [("R", "M1"), ("R", "M2")]
        for i, a in enumerate(AG):
            pos[a] = (80 + 80 * i + (120 if i >= 4 else 0), 330)
            edges.append(("M1" if i < 4 else "M2", a))
    elif arch == "Distribuée":
        for a, p in zip(AG, cercle(380, 230, 175, 8)):
            pos[a] = p
        edges += [(AG[i], AG[(i + 1) % 8]) for i in range(8)]
        edges += [("A0", "A4"), ("A2", "A6")]
    elif arch == "Fédérée":
        pos.update({"F1": (230, 230), "F2": (530, 230)})
        dashed.append(("F1", "F2"))
        for a, p in zip(AG[:4], cercle(230, 230, 130, 4, -135)):
            pos[a] = p
            edges.append(("F1", a))
        for a, p in zip(AG[4:], cercle(530, 230, 130, 4, -135)):
            pos[a] = p
            edges.append(("F2", a))
    elif arch == "Holonique":
        ovals = [(30, 90, 730, 370), (135, 115, 365, 345), (395, 115, 625, 345)]
        for a, p in zip(AG[:4], cercle(250, 230, 70, 4, -135)):
            pos[a] = p
        for a, p in zip(AG[4:], cercle(510, 230, 70, 4, -135)):
            pos[a] = p
    return pos, edges, ovals, dashed


# ----------------------------------------------------------------- protocole
class Sim:
    """Calcule les tours de messages (max-merge) pour une architecture."""

    def __init__(self, arch, failed, edges):
        self.failed, self.rounds, self.heads = failed, [], []
        self.know = {a: VAL[a] for a in AG}
        getattr(self, "p_" + {"Centralisée": "centre", "Tableau noir": "centre",
                              "Hiérarchique": "hier", "Distribuée": "distrib",
                              "Fédérée": "fede", "Holonique": "holon"}[arch])(arch, edges)

    def rnd(self, pairs, titre=""):
        snap, new, msgs = dict(self.know), dict(self.know), []
        for a, b in pairs:
            if a in self.failed or snap.get(a) is None:
                continue
            ok = b not in self.failed
            msgs.append((a, b, ok))
            if ok:
                new[b] = max(new.get(b) or 0, snap[a])
        changed = new != self.know
        self.know = new
        if msgs:
            self.rounds.append((msgs, dict(new), titre))
        return changed

    def p_centre(self, arch, edges):
        hub = "C" if arch == "Centralisée" else "BB"
        bb = arch == "Tableau noir"
        self.rnd([(a, hub) for a in AG],
                 "Les agents écrivent leur valeur sur le tableau noir" if bb
                 else "Les agents envoient leur valeur au centre")
        self.rnd([(hub, a) for a in AG],
                 "Les agents lisent le tableau noir (maximum)" if bb
                 else "Le centre rediffuse le maximum à tous")

    def p_hier(self, arch, edges):
        mid = lambda a: "M1" if AG.index(a) < 4 else "M2"
        self.rnd([(a, mid(a)) for a in AG], "Les feuilles remontent leur valeur à leur chef")
        self.rnd([("M1", "R"), ("M2", "R")], "Les chefs intermédiaires remontent à la racine")
        self.rnd([("R", "M1"), ("R", "M2")], "La racine redescend le maximum aux chefs")
        self.rnd([(mid(a), a) for a in AG], "Les chefs redescendent le maximum aux feuilles")

    def p_distrib(self, arch, edges):
        nb = {a: [] for a in AG}
        for x, y in edges:
            nb[x].append(y)
            nb[y].append(x)
        for i in range(20):
            if not self.rnd([(a, b) for a in AG for b in nb[a]],
                            f"Échange pair-à-pair (tour {i + 1}) : chaque agent envoie son max à ses voisins"):
                break

    def p_fede(self, arch, edges):
        fac = lambda a: "F1" if AG.index(a) < 4 else "F2"
        self.rnd([(a, fac(a)) for a in AG], "Les agents envoient au facilitateur de leur groupe")
        self.rnd([("F1", "F2"), ("F2", "F1")], "Les facilitateurs échangent entre groupes")
        self.rnd([(fac(a), a) for a in AG], "Les facilitateurs redistribuent à leur groupe")

    def p_holon(self, arch, edges):
        groupes = [AG[:4], AG[4:]]
        # un holon dont le chef tombe en panne élit un nouveau chef parmi ses membres
        heads = [next((a for a in g if a not in self.failed), None) for g in groupes]
        self.heads = [h for h in heads if h]
        self.rnd([(a, h) for g, h in zip(groupes, heads) for a in g if h and a != h],
                 f"Les membres envoient au chef de leur holon (chefs élus : {', '.join(self.heads) or 'aucun'})")
        if heads[0] and heads[1]:
            self.rnd([(heads[0], heads[1]), (heads[1], heads[0])], "Les chefs de holons échangent (niveau usine)")
        self.rnd([(h, a) for g, h in zip(groupes, heads) for a in g if h and a != h],
                 "Les chefs redistribuent à leurs membres")


# ------------------------------------------------------------------ interface
class App:
    W, H = 760, 460

    def __init__(self, root):
        self.root = root
        root.title("Démo SMA — architectures")
        root.configure(bg=FOND)
        top = tk.Frame(root, bg=FOND)
        top.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(top, text="Architecture :", bg=FOND).pack(side="left")
        self.combo = ttk.Combobox(top, values=list(DESC), state="readonly", width=14)
        self.combo.current(0)
        self.combo.pack(side="left", padx=6)
        self.combo.bind("<<ComboboxSelected>>", lambda e: self.reset(clear_failures=True))
        ttk.Button(top, text="▶ Lancer", command=self.run).pack(side="left", padx=4)
        ttk.Button(top, text="↺ Réinitialiser", command=lambda: self.reset(True)).pack(side="left")
        tk.Label(top, text="Vitesse :", bg=FOND).pack(side="left", padx=(16, 4))
        self.speed = tk.Scale(top, from_=1, to=5, orient="horizontal", length=90,
                              bg=FOND, highlightthickness=0, showvalue=False)
        self.speed.set(3)
        self.speed.pack(side="left")

        self.desc = tk.Label(root, bg=FOND, fg="#444", font=("Helvetica", 10, "italic"))
        self.desc.pack(fill="x", padx=12)
        milieu = tk.Frame(root, bg=FOND)
        milieu.pack(fill="both", expand=True, padx=12, pady=6)
        gauche = tk.Frame(milieu, bg=FOND)
        gauche.pack(side="left", anchor="n")
        self.canvas = tk.Canvas(gauche, width=self.W, height=self.H, bg=CARTE,
                                highlightthickness=1, highlightbackground="#ddd")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.click)
        self.status = tk.Label(gauche, bg=FOND, font=("Helvetica", 11, "bold"))
        self.status.pack(pady=(4, 0))
        # journal des traitements : grand panneau à droite, même hauteur que le dessin
        zone = tk.Frame(milieu, bg=FOND)
        zone.pack(side="left", fill="both", expand=True, padx=(12, 0))
        tk.Label(zone, text="Journal des traitements", bg=FOND, anchor="w",
                 font=("Helvetica", 12, "bold")).pack(fill="x")
        cadre = tk.Frame(zone)
        cadre.pack(fill="both", expand=True)
        self.journal = tk.Text(cadre, width=70, height=26, wrap="word", state="disabled",
                               font=("Courier", 12), bg="#1f2433", fg="#e8e8e8", relief="flat",
                               padx=8, pady=6)
        barre = ttk.Scrollbar(cadre, command=self.journal.yview)
        self.journal.config(yscrollcommand=barre.set)
        self.journal.pack(side="left", fill="both", expand=True)
        barre.pack(side="right", fill="y")
        for tag, opts in {"tour": dict(foreground="#f0a35e", font=("Courier", 12, "bold")),
                          "perdu": dict(foreground="#ff6b6b"),
                          "appris": dict(foreground="#6fd69a"),
                          "info": dict(foreground="#8fb4ff"),
                          "fin": dict(foreground="#ffffff", font=("Courier", 12, "bold"))}.items():
            self.journal.tag_config(tag, **opts)
        tk.Label(root, bg=FOND, fg="#666", font=("Helvetica", 9),
                 text="Clic sur un nœud = panne / réparation · points orange = messages, rouges = messages perdus"
                 ).pack(pady=(0, 8))
        self.failed, self.job = set(), None
        self.reset(True)

    # -- journal
    def log(self, texte, tag=None):
        self.journal.config(state="normal")
        self.journal.insert("end", texte + "\n", tag)
        self.journal.config(state="disabled")
        self.journal.see("end")

    def journal_clear(self):
        self.journal.config(state="normal")
        self.journal.delete("1.0", "end")
        self.journal.config(state="disabled")

    # -- état
    @property
    def arch(self):
        return self.combo.get()

    def reset(self, clear_failures=False):
        if self.job:
            self.root.after_cancel(self.job)
            self.job = None
        if clear_failures:
            self.failed = set()
        self.running, self.finished = False, False
        self.know = {a: VAL[a] for a in AG}
        self.msgs, self.ri, self.rounds, self.heads = 0, 0, [], []
        self.pos, self.edges, self.ovals, self.dashed = topologie(self.arch)
        self.desc.config(text=DESC[self.arch])
        self.journal_clear()
        self.log(f"Architecture : {self.arch}", "info")
        self.log("Valeurs : " + ", ".join(f"{a}={VAL[a]}" for a in AG), "info")
        self.log("Pannes : " + (", ".join(sorted(self.failed)) or "aucune"), "info")
        self.log("Cliquez sur « Lancer » pour démarrer.", "info")
        self.redraw()

    def target(self):
        vivants = [VAL[a] for a in AG if a not in self.failed]
        return max(vivants) if vivants else None

    # -- dessin
    def redraw(self):
        c = self.canvas
        c.delete("all")
        for x0, y0, x1, y1 in self.ovals:
            c.create_oval(x0, y0, x1, y1, outline=ORANGE if (x1 - x0) > 300 else BLEU, width=2)
        for a, b in self.edges:
            c.create_line(*self.pos[a], *self.pos[b], fill="#a0a6b8", width=2)
        for a, b in self.dashed:
            c.create_line(*self.pos[a], *self.pos[b], fill=ORANGE, width=2, dash=(6, 4))
        tgt = self.target()
        for n, (x, y) in self.pos.items():
            if n == "BB":
                c.create_rectangle(x - 50, y - 24, x + 50, y + 24, fill="#1f2433",
                                   outline="#ff6b6b" if n in self.failed else "#1f2433", width=3)
                c.create_text(x, y, text="Tableau noir", fill="white", font=("Helvetica", 10, "bold"))
                continue
            coord = n in ("C", "R", "M1", "M2", "F1", "F2")
            r = 24 if coord else 20
            if n in self.failed:
                fill = GRIS
            elif not coord and self.know.get(n) == tgt:
                fill = VERT
            else:
                fill = ORANGE if coord else BLEU
            outline = "#f0a35e" if (self.finished and n in self.heads) else "white"
            c.create_oval(x - r, y - r, x + r, y + r, fill=fill, outline=outline,
                          width=4 if outline != "white" else 2)
            if n in self.failed:
                c.create_text(x, y, text="✕", fill="#444", font=("Helvetica", 16, "bold"))
            elif coord:
                c.create_text(x, y, text=n, fill="white", font=("Helvetica", 10, "bold"))
            else:
                c.create_text(x, y, text=str(VAL[n]), fill="white", font=("Helvetica", 11, "bold"))
                k = self.know.get(n)
                if k != VAL[n] and k is not None:
                    c.create_text(x, y + r + 10, text=f"max={k}", fill=VERT, font=("Helvetica", 9, "bold"))
        self.update_status()

    def update_status(self):
        vivants = [a for a in AG if a not in self.failed]
        inf = sum(1 for a in vivants if self.know.get(a) == self.target())
        txt = f"Messages : {self.msgs}   ·   Tours : {self.ri}/{len(self.rounds)}   ·   Agents informés : {inf}/{len(vivants)}"
        if self.finished:
            txt += "   ✔ succès" if inf == len(vivants) else "   ✘ échec partiel"
        self.status.config(text=txt, fg=VERT if self.finished and inf == len(vivants) else
                           (ROUGE if self.finished else "#222"))

    # -- interaction
    def click(self, e):
        if self.running:
            return
        for n, (x, y) in self.pos.items():
            if abs(e.x - x) < 28 and abs(e.y - y) < 28:
                self.failed ^= {n}
                self.reset()
                return

    # -- animation
    def run(self):
        if self.running:
            return
        self.reset()
        self.log("— Démarrage de la simulation —", "fin")
        sim = Sim(self.arch, self.failed, self.edges)
        self.rounds, self.heads = sim.rounds, sim.heads
        self.running = True
        self.next_round()

    def next_round(self):
        if self.ri >= len(self.rounds):
            self.running, self.finished = False, True
            self.redraw()
            vivants = [a for a in AG if a not in self.failed]
            inf = sum(1 for a in vivants if self.know.get(a) == self.target())
            self.log(f"Fin : {self.msgs} messages en {len(self.rounds)} tours ; "
                     f"{inf}/{len(vivants)} agents vivants connaissent le maximum ({self.target()}).", "fin")
            if inf < len(vivants):
                self.log("→ Certains agents n'ont pas été informés (message perdu ou nœud isolé).", "perdu")
            return
        msgs, self.snap, titre = self.rounds[self.ri]
        self.log(f"Tour {self.ri + 1} : {titre}", "tour")
        for a, b, ok in msgs:
            if ok:
                self.log(f"  {a:>3} → {b:<3} envoie max connu = {self.know[a]}")
            else:
                self.log(f"  {a:>3} → {b:<3} PERDU ({b} en panne)", "perdu")
        self.dots = []
        for a, b, ok in msgs:
            item = self.canvas.create_oval(0, 0, 0, 0, fill=ORANGE if ok else ROUGE, outline="white")
            self.dots.append((item, self.pos[a], self.pos[b]))
        self.frame, self.nframes = 0, max(10, int(80 / self.speed.get()))
        self.step()

    def step(self):
        self.frame += 1
        t = self.frame / self.nframes
        for item, (x0, y0), (x1, y1) in self.dots:
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            self.canvas.coords(item, x - 5, y - 5, x + 5, y + 5)
        if self.frame < self.nframes:
            self.job = self.root.after(16, self.step)
        else:
            self.msgs += len(self.dots)
            for n, v in self.snap.items():
                if self.know.get(n) != v:
                    self.log(f"  ✓ {n} met à jour son max : {self.know.get(n) or '—'} → {v}", "appris")
            self.know = self.snap
            self.ri += 1
            self.redraw()
            self.job = self.root.after(250, self.next_round)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()