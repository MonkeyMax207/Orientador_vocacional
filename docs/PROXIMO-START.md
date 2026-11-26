# Próximo arranque

Escrito el 2026-11-26 para la próxima vez que te sientes con el oso al frente: calibrar el
servo de la boca, ver la rutina de movimientos completa, y arrancar el sistema para hablarle de
verdad. En orden, sin tener que reconstruir el contexto.

---

## 0. Antes de tocar nada

- **Conecta el ESP32 por USB** a la Pi y comprueba que aparece:
  ```bash
  ls /dev/ttyUSB*
  ```
  Si no aparece nada, revisa el cable; nada de lo de abajo funciona sin esto.

- **Usa una terminal normal de la Raspberry, no la de VS Code.** El 2026-11-26 hablarle al
  robot con VS Code y una sesión de Claude Code abiertas al mismo tiempo dejó la Pi sin memoria
  (swap al 100%) y una transcripción que debía tardar 3 s tardó 30 s. Si puedes, **cierra
  VS Code** antes de probar tiempos reales; si no, al menos revisa que haya margen:
  ```bash
  free -h    # "available" deberia estar por encima de 2-3 GiB antes de arrancar
  ```

---

## 1. Calibrar un servo (el de la boca sigue pendiente)

El canal 6 (la boca) todavía tiene el valor genérico de seguridad
(`limites[6] = {true, 1300, 1700};` en `firmware/oso_andino/oso_andino.ino`), no uno calibrado
contra el mecanismo real. Los demás canales (párpados, mirada) sí están calibrados — no los
toques salvo que el párpado haga ruido o fuerce contra el tope.

1. Sube el firmware (ya trae el comando de calibración `U<canal>,<us>`):
   ```bash
   cd ~/Orientador_vocacional
   arduino-cli compile --fqbn esp32:esp32:esp32 firmware/oso_andino
   arduino-cli upload -p /dev/ttyUSB0 --fqbn esp32:esp32:esp32 firmware/oso_andino
   ```
2. Corre la calibración, viendo la boca en vivo:
   ```bash
   python3 calibrar_servo.py 6
   ```
   Escribe un número de microsegundos (500-2500) y Enter para probarlo. Cuando encuentres el
   punto donde queda **bien cerrada sin forzar**, escribe `cerrada`; donde quede **bien abierta
   sin forzar el tope**, escribe `abierta`. Al final, `listo` te da la línea exacta para pegar
   en `inicializarLimites()`.
3. Pega esa línea en el `.ino`, reemplazando la de `limites[6]`, y vuelve a subir (mismos dos
   comandos del paso 1). Esa es la última vez que hace falta recompilar para esto.
4. El mismo script sirve para cualquier otro canal (`python3 calibrar_servo.py <canal>`) si algún
   día hay que recalibrar párpados o mirada.

---

## 2. Ver la rutina de movimientos completa

Sin hablar nada, para confirmar que el mecanismo entero se mueve bien después de cualquier
cambio de firmware (nuevo o recién calibrado):

```bash
python3 probar_oso.py
```

Recorre párpados, mirada (izquierda/derecha/arriba), la boca de 0 a 100%, un ensayo de "cómo se
moverá al hablar", y los gestos con nombre (saludar, asentir, inclinar_cabeza, pensar,
despedir). Mira y escucha mientras corre — no se detiene solo si algo suena mal, así que para
con Ctrl+C apenas lo notes.

**Lo que probar_oso.py NO cubre todavía** (agregado el 2026-11-26, nunca probado contra
hardware real): el guiño (`oso.guinar("izq")` / `oso.guinar("der")`) y los gestos
`mirar_arriba` / `mirar_abajo`. Antes de confiarlos a una conversación en vivo, pruébalos a
mano una vez:
```bash
python3 -c "
import esp32, time
oso = esp32.Animatronico('/dev/ttyUSB0')
for cmd in [lambda: oso.guinar('izq'), lambda: oso.guinar('der'),
            lambda: oso.animacion('mirar_arriba'), lambda: oso.animacion('mirar_abajo')]:
    cmd(); time.sleep(1.5)
oso.reposo(); oso.cerrar()
"
```

---

## 3. Arrancar el sistema completo (hablarle)

1. Confirma que el modelo ya está en Ollama (no hace falta volver a importarlo):
   ```bash
   ollama list | grep orienta   # orienta-17b-q8, 1.8 GB
   ```
2. Arranca:
   ```bash
   cd ~/Orientador_vocacional
   uv run python main.py
   ```
   No hace falta escribir el perfil: en esta Pi se detecta solo (`pi`).
3. Espera `[esp32] conectado en /dev/ttyUSB0` y `Listo (perfil pi). Habla cuando quieras.` antes
   de hablar. Si en cambio dice `[esp32] no se pudo abrir...`, revisa `esp32_port` en
   `config.toml [pi]` contra lo que dio `ls /dev/ttyUSB*` en el paso 0.
4. `Ctrl+C` para salir.

Con la Pi libre (sección 0), una respuesta debería tardar unos 7-9 s hasta la primera palabra,
no 20-40 s. Si tarda mucho más, lo primero que revisar es `free -h`, no el código.

---

Para lo que no es arrancar — por qué está lento, qué sigue, qué se midió y qué no — ver
`ROADMAP.md`. Para instalar todo desde cero en una Pi nueva, ver `GUIA-PI.md`.
