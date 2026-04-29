nb_cont=int(input("donner le nombre de contrainte que vous voulez  "))
print ("="*70)
nb_variable=int(input("donner le nombre de variable que vous voulez  "))
print("donner le type de de la fonction que vous voulez faire  ")
condition = 1 

while condition == 1 :
    type_fonction=input("ecrir max ou min  ")
    if type_fonction == "min" :
        condition = 0 
    elif type_fonction == "max" : 
        condition = 0 
    else : 
        print("vous devez ecrire min ou bien max")
liste= []
i=0 
for i in range(1,nb_variable+1 ) : 
    print(f"saisire les valeur de la contrainte{i} ")
    for j in range (1,nb_cont+1) : 
        valeur_variable=input(f"entre la valeure de la variable X{j} ")
        liste.append(valeur_variable)
        
print (liste)
def algorithme_de_simplexe(liste) : 
    