import turtle
import random
import math
import time


# configuration du monde

wn = turtle.Screen()
wn.setup(width=800, height=800)
wn.bgcolor("lightgrey")
wn.title("Robot explorateur intelligent")


# création du robot

robot = turtle.Turtle()
robot.shape("triangle")
robot.color("blue")
robot.penup()
robot.speed(0)

robot.goto(0, 0)
robot.setheading(0)


# création de la zone cible

Zone_cible = turtle.Turtle()
Zone_cible.shape("circle")
Zone_cible.color("green")
Zone_cible.shapesize(stretch_wid=1.5, stretch_len=1.5)
Zone_cible.penup()

Zone_cible.goto(
    random.randint(-320, 320),
    random.randint(-320, 320)
)


# création des obstacles

obstacles = []

for _ in range(30):

    obstacle = turtle.Turtle()
    obstacle.shape("square")
    obstacle.color("red")
    obstacle.shapesize(stretch_wid=1, stretch_len=1)
    obstacle.penup()

    x = random.randint(-350, 350)
    y = random.randint(-350, 350)

    # Éviter le robot
    while math.sqrt(x**2 + y**2) < 80:
        x = random.randint(-350, 350)
        y = random.randint(-350, 350)

    # Éviter la cible
    while math.sqrt(
        (x - Zone_cible.xcor()) ** 2 +
        (y - Zone_cible.ycor()) ** 2) < 50:
        x = random.randint(-350, 350)
        y = random.randint(-350, 350)

    obstacle.goto(x, y)

    obstacles.append(obstacle)




def obstacle_dans_direction(angle_direction, distance_max=70):

    """
    Vérifie s'il existe un obstacle dans une direction donnée.
    """

    for obstacle in obstacles:

        distance = robot.distance(obstacle)

        angle_obstacle = robot.towards(obstacle)

        angle_diff = abs(
            (angle_obstacle - angle_direction + 180) % 360 - 180
        )

        if distance < distance_max and angle_diff < 25:
            return True

    return False




def detecter_obstacles():

    direction = robot.heading()

    devant = obstacle_dans_direction(
        direction,
        70
    )

    gauche = obstacle_dans_direction(
        direction + 45,
        60
    )

    droite = obstacle_dans_direction(
        direction - 45,
        60
    )

    return devant, gauche, droite


# 

def direction_robot():

    angle_cible = robot.towards(Zone_cible)

    robot.setheading(angle_cible)


# definir la fonction de décision du robot

def decision():

    devant, gauche, droite = detecter_obstacles()

    

    if devant:

        print("Obstacle devant !")

        if not gauche and not droite:

            
            robot.left(45)

        
        elif gauche and not droite:

            print("Obstacle à gauche → tourner à droite")
            robot.right(60)

        elif droite and not gauche:

            print("Obstacle à droite → tourner à gauche")
            robot.left(60)

        # Les deux côtés sont occupés
        else:

            print("Obstacles des deux côtés → demi-tour")
            robot.left(120)

    else:

        direction_robot()


# Action du robot

def robot_step():


    devant, gauche, droite = detecter_obstacles()

    

    if devant:

        if gauche and droite:

            robot.left(120)

        elif gauche:

            robot.right(60)

        elif droite:

            robot.left(60)

        else:

            robot.left(45)

    else:

        direction_robot()


    robot.forward(10)


    if robot.distance(Zone_cible) < 20:

        print("Le robot a atteint la zone cible !")

        wn.bye()

        return False

    return True


#Boucle principale du robot

for step in range(2000):

    if not robot_step():
        break

    time.sleep(0.1)


wn.mainloop()