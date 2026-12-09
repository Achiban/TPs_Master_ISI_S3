import turtle
import random
import math


# CONFIGURATION DU MONDE

wn = turtle.Screen()
wn.setup(width=800, height=800)
wn.bgcolor("lightgrey")
wn.title("Boucle Perception - Décision - Action")


# CRÉATION DU ROBOT

robot = turtle.Turtle()
robot.shape("triangle")
robot.color("blue")
robot.penup()
robot.speed(1)

# Position initiale
robot.goto(0, 0)
robot.setheading(0)



# CRÉATION DES OBSTACLES

obstacles = []

for _ in range(50):
    obstacle = turtle.Turtle()
    obstacle.shape("square")
    obstacle.color("red")
    obstacle.shapesize(stretch_wid=1, stretch_len=1)
    obstacle.penup()

    # Éviter de placer un obstacle trop près du robot
    x = random.randint(-350, 350)
    y = random.randint(-350, 350)

    obstacle.goto(x, y)
    obstacles.append(obstacle)





# PERCEPTION

def percevoir():
    """
    Détecte s'il existe un obstacle proche
    et situé dans la direction du robot.
    """

    for obstacle in obstacles:

        distance = robot.distance(obstacle)

        # Angle entre le robot et l'obstacle
        angle_obstacle = robot.towards(obstacle)

        # Différence angulaire normalisée entre -180 et 180
        angle_diff = abs(
            (angle_obstacle - robot.heading() + 180) % 360 - 180
        )

        # Zone de perception
        if distance < 60 and angle_diff < 45:
            return True

    return False




# DÉCISION

def decider(perception):
    """
    Prend une décision en fonction de la perception.
    """

    if perception:
        return "tourner"
    else:
        return "avancer"




# ACTION

def agir(action):
    """
    Exécute l'action choisie.
    """

    if action == "tourner":

        # Choisir aléatoirement gauche ou droite
        direction = random.choice([-1, 1])

        robot.left(45 * direction)

    elif action == "avancer":

        robot.forward(20)




# BOUCLE PERCEPTION - DÉCISION - ACTION


for _ in range(100):

    # 1. Perception
    perception = percevoir()

    # 2. Décision
    action = decider(perception)

    # 3. Action
    agir(action)


# Garder la fenêtre ouverte
wn.mainloop()