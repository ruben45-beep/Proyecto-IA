#importar
import random
import time



print("simulador de sensor de temperatura")
print("-----------------------------------")


#hacemos lecturas de temperatura

for vueltas in range(10):
    temperatura= random.randint(20,100) #genera numeros eneteros
    print(f"Lectura: {vueltas+1}:{temperatura}°C")

    if temperatura > 80:
        print("Alerta: Temperatura muy alta")


    time.sleep(3)


    print(" simulación finalizada")
    
        
