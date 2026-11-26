"""Calibra un canal de servo en vivo, mirando el mecanismo. No toca el firmware ni el codigo
del robot: solo manda pulsos crudos (comando U<canal>,<us>, agregado para esto mismo) y deja
que decidas a ojo donde esta cada extremo.

Uso: python3 calibrar_servo.py <canal> [puerto]
  canal   el numero del canal del PCA9685 (la boca es el 6, ver oso_andino.ino)
  puerto  por defecto el primero que encuentre en /dev/ttyUSB* o /dev/ttyACM*

En la sesion:
  escribe un numero          -> prueba ese pulso en microsegundos (500-2500)
  cerrada                    -> marca el ultimo numero como el extremo "cerrada / 0%"
  abierta                    -> marca el ultimo numero como el extremo "abierta / 100%"
  listo                      -> si ya marcaste los dos, imprime la linea para pegar en el .ino
  Ctrl+C                     -> salir en cualquier momento, sin perder lo ya marcado
"""
import glob
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import esp32


def encontrar_puerto() -> str:
    hallados = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    if not hallados:
        raise SystemExit("No hay ningun puerto serie. ¿Esta enchufado el ESP32?\n"
                         "Tras enchufarlo: ls /dev/ttyUSB* /dev/ttyACM*")
    return hallados[0]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(f"Uso: python3 {sys.argv[0]} <canal> [puerto]")
    canal = int(sys.argv[1])
    puerto = sys.argv[2] if len(sys.argv) > 2 else encontrar_puerto()

    import serial   # solo aqui: el resto del archivo no necesita hardware para importarse
    print(f"Abriendo {puerto}...")
    s = serial.Serial(puerto, 115200, timeout=0.3)
    import time
    time.sleep(2.0)   # el ESP32 se reinicia al abrir el puerto
    s.reset_input_buffer()

    cerrada = abierta = None
    actual = None
    print(f"Calibrando canal {canal}. Escribe un numero de microsegundos (500-2500) y Enter.")
    print("Luego 'cerrada' o 'abierta' para marcar ese valor, 'listo' para terminar.\n")
    try:
        while True:
            texto = input(f"[{canal}] us, 'cerrada', 'abierta' o 'listo' > ").strip().lower()
            if texto == "listo":
                if cerrada is None or abierta is None:
                    print("Todavia falta marcar cerrada y/o abierta.")
                    continue
                print(f"\nPega esto en inicializarLimites(), en oso_andino.ino:")
                print(f"  limites[{canal}] = {{true, {cerrada}, {abierta}}};  "
                     f"// CH{canal}: calibrado el {__import__('datetime').date.today()}")
                break
            if texto == "cerrada":
                if actual is None:
                    print("Primero prueba un numero.")
                    continue
                cerrada = actual
                print(f"  cerrada / 0% = {cerrada} us")
                continue
            if texto == "abierta":
                if actual is None:
                    print("Primero prueba un numero.")
                    continue
                abierta = actual
                print(f"  abierta / 100% = {abierta} us")
                continue
            try:
                us = int(texto)
            except ValueError:
                print("Eso no es un numero ni una de las palabras. Intenta de nuevo.")
                continue
            actual = max(500, min(2500, us))
            s.write(f"U{canal},{actual}\n".encode("ascii"))
            time.sleep(0.05)
            print("  " + (s.readline().decode(errors="replace").strip() or "(sin respuesta)"))
    except KeyboardInterrupt:
        print("\nSalida sin terminar. Lo que hayas marcado:",
             f"cerrada={cerrada}" if cerrada is not None else "cerrada=?",
             f"abierta={abierta}" if abierta is not None else "abierta=?")
    finally:
        s.close()


if __name__ == "__main__":
    main()
