#!/bin/bash
# Raspberry Pi 5 fan check: runs the fan at each speed and reads its real RPM.
# Run: bash fan_test.sh      (asks for your password: changing the fan speed needs sudo)
#
# The official fan (and the Active Cooler) report their RPM; a fan without the speed wire
# always reads 0 even while spinning, so if it reads 0, also LOOK at it.

FAN=$(ls -d /sys/devices/platform/cooling_fan/hwmon/hwmon* 2>/dev/null | head -1)
STATE=/sys/class/thermal/cooling_device0/cur_state
if [ -z "$FAN" ]; then
    echo "No encuentro el control del ventilador (¿es una Raspberry Pi 5?)"
    exit 1
fi

echo "Temperatura: $(vcgencmd measure_temp)"
BEFORE=$(cat "$STATE")
best=0
for level in 1 2 3 4; do                      # 1 = slowest, 4 = full speed
    echo "$level" | sudo tee "$STATE" > /dev/null
    sleep 3                                   # give it time to speed up
    rpm=$(cat "$FAN/fan1_input")
    [ "$rpm" -gt "$best" ] && best=$rpm
    echo "Velocidad $level/4: $rpm RPM"
done
echo "$BEFORE" | sudo tee "$STATE" > /dev/null   # hand control back to the automatic curve

if [ "$best" -gt 0 ]; then
    echo "OK: el ventilador gira (hasta $best RPM)."
else
    echo "FALLA: 0 RPM a todas las velocidades. Apaga la Pi y revisa que el cable esté"
    echo "bien metido en el conector FAN y que las aspas giren libres."
    echo "(Si lo VES girar, es un ventilador sin cable de RPM y está bien.)"
fi
