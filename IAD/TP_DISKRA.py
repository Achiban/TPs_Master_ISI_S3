
import turtle
import heapq
from collections import deque
from itertools import count

# ==========================================
# 1. CONFIGURATION DE LA GRILLE
# ==========================================

LIGNES = 25
COLONNES = 35
TAILLE = 25

S = (0, 0)
G = (24, 33)

grille = [["." for _ in range(COLONNES)] for _ in range(LIGNES)]

obstacles = set()

for c in range(4, 11):
    obstacles.add((2, c))

for r in range(3, 10):
    obstacles.add((r, 10))

for c in range(10, 20):
    obstacles.add((10, c))

for r in range(11, 19):
    obstacles.add((r, 19))

for c in range(19, 29):
    obstacles.add((18, c))

for r in range(19, 23):
    obstacles.add((r, 28))

for r, c in obstacles:
    grille[r][c] = "#"

grille[S[0]][S[1]] = "S"
grille[G[0]][G[1]] = "G"

# Coût initial de chaque cellule libre
couts = [[1 for _ in range(COLONNES)] for _ in range(LIGNES)]

# Deuxième expérience : cellules de coût élevé
# Décommenter pour tester Dijkstra et A*
# for c in range(12, 18):
#     couts[5][c] = 5
#     couts[6][c] = 5

# ==========================================
# 2. VOISINS VALIDES
# ==========================================

def get_neighbors(position):
    ligne, colonne = position

    directions = [
        (-1, 0),  # Haut
        (1, 0),   # Bas
        (0, -1),  # Gauche
        (0, 1)    # Droite
    ]

    voisins = []

    for dl, dc in directions:
        nl = ligne + dl
        nc = colonne + dc

        if 0 <= nl < LIGNES and 0 <= nc < COLONNES:
            if grille[nl][nc] != "#":
                voisins.append((nl, nc))

    return voisins


def reconstruire_chemin(predecessors):
    chemin = []
    position = G

    if position != S and position not in predecessors:
        return []

    while position is not None:
        chemin.append(position)
        if position == S:
            break
        position = predecessors[position]

    chemin.reverse()
    return chemin


# ==========================================
# 3. BFS : PARCOURS EN LARGEUR
# ==========================================

def bfs():
    file = deque([S])
    predecessors = {S: None}
    visites = 0

    while file:
        position = file.popleft()
        visites += 1

        if position == G:
            break

        for voisin in get_neighbors(position):
            if voisin not in predecessors:
                predecessors[voisin] = position
                file.append(voisin)

    chemin = reconstruire_chemin(predecessors)
    return chemin, len(chemin) - 1 if chemin else float("inf"), visites


# ==========================================
# 4. DFS : PARCOURS EN PROFONDEUR
# ==========================================

def dfs():
    pile = [S]
    predecessors = {S: None}
    visites = 0

    while pile:
        position = pile.pop()
        visites += 1

        if position == G:
            break

        for voisin in get_neighbors(position):
            if voisin not in predecessors:
                predecessors[voisin] = position
                pile.append(voisin)

    chemin = reconstruire_chemin(predecessors)
    return chemin, len(chemin) - 1 if chemin else float("inf"), visites


# ==========================================
# 5. DIJKSTRA
# ==========================================

def dijkstra():
    numero = count()
    file = [(0, next(numero), S)]
    distances = {S: 0}
    predecessors = {S: None}
    visites = 0

    while file:
        cout, _, position = heapq.heappop(file)

        if cout != distances[position]:
            continue

        visites += 1

        if position == G:
            break

        for voisin in get_neighbors(position):
            r, c = voisin

            nouveau_cout = cout + couts[r][c]

            if nouveau_cout < distances.get(voisin, float("inf")):
                distances[voisin] = nouveau_cout
                predecessors[voisin] = position
                heapq.heappush(
                    file, (nouveau_cout, next(numero), voisin)
                )

    chemin = reconstruire_chemin(predecessors)
    cout_final = distances.get(G, float("inf"))

    return chemin, cout_final, visites


# ==========================================
# 6. A* : MANHATTAN OU h(n) = 0
# ==========================================

def astar(utiliser_manhattan=True):
    def heuristique(position):
        if not utiliser_manhattan:
            return 0

        r, c = position
        return abs(r - G[0]) + abs(c - G[1])

    numero = count()
    file = [(heuristique(S), next(numero), S)]
    distances = {S: 0}
    predecessors = {S: None}
    visites = 0

    while file:
        _, _, position = heapq.heappop(file)

        visites += 1

        if position == G:
            break

        for voisin in get_neighbors(position):
            r, c = voisin
            nouveau_cout = distances[position] + couts[r][c]

            if nouveau_cout < distances.get(voisin, float("inf")):
                distances[voisin] = nouveau_cout
                predecessors[voisin] = position

                f = nouveau_cout + heuristique(voisin)

                heapq.heappush(
                    file, (f, next(numero), voisin)
                )

    chemin = reconstruire_chemin(predecessors)
    cout_final = distances.get(G, float("inf"))

    return chemin, cout_final, visites


# ==========================================
# 7. CHOIX DE L'ALGORITHME
# ==========================================

print("1. BFS")
print("2. DFS")
print("3. Dijkstra")
print("4. A* avec Manhattan")
print("5. A* avec h(n) = 0")

choix = input("Choisir un algorithme (1-5) : ")

if choix == "1":
    nom = "BFS"
    chemin, cout, visites = bfs()
elif choix == "2":
    nom = "DFS"
    chemin, cout, visites = dfs()
elif choix == "3":
    nom = "Dijkstra"
    chemin, cout, visites = dijkstra()
elif choix == "4":
    nom = "A* Manhattan"
    chemin, cout, visites = astar(True)
elif choix == "5":
    nom = "A* h(n)=0"
    chemin, cout, visites = astar(False)
else:
    raise ValueError("Choix invalide")


# ==========================================
# 8. AFFICHAGE DU RESULTAT
# ==========================================

print("\nAlgorithme :", nom)

if chemin:
    print("Nombre de déplacements :", len(chemin) - 1)
    print("Coût total :", cout)
    print("Cellules développées :", visites)
    print("Chemin :", chemin)
else:
    print("Aucun chemin trouvé.")


# ==========================================
# 9. AFFICHAGE AVEC TURTLE
# ==========================================

fenetre = turtle.Screen()
fenetre.title("Recherche de chemin - " + nom)
fenetre.setup(width=1100, height=750)
fenetre.bgcolor("white")
fenetre.tracer(0)

t = turtle.Turtle()
t.hideturtle()
t.speed(0)
t.penup()


def dessiner_cellule(ligne, colonne, symbole):
    x = -COLONNES * TAILLE / 2 + colonne * TAILLE
    y = LIGNES * TAILLE / 2 - ligne * TAILLE

    if symbole == "#":
        t.fillcolor("black")
    elif symbole == "S":
        t.fillcolor("green")
    elif symbole == "G":
        t.fillcolor("red")
    elif symbole == "*":
        t.fillcolor("lightgreen")
    else:
        t.fillcolor("white")

    t.color("gray")
    t.goto(x, y)
    t.setheading(0)
    t.pendown()
    t.begin_fill()

    for _ in range(4):
        t.forward(TAILLE)
        t.right(90)

    t.end_fill()
    t.penup()


# Dessiner les cellules
for r in range(LIGNES):
    for c in range(COLONNES):
        symbole = grille[r][c]

        if chemin and (r, c) in chemin and (r, c) not in (S, G):
            symbole = "*"

        dessiner_cellule(r, c, symbole)

fenetre.update()
turtle.done()

