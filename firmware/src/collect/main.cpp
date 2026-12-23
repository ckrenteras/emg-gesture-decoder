#include <Arduino.h>

unsigned long START_TIME;
unsigned long last_print_time = 0;
const unsigned long SAMPLE_INTERVAL_MICROS = 500; // 2 kHz
unsigned long sample_no = 0;
const int EMG_INPUT_PIN = A0;

void setup()
{
  Serial.begin(115200);
  while (!Serial);

  analogReadResolution(10);

  START_TIME = micros();
  last_print_time = START_TIME;

  Serial.println("sample,time_ms,adc");
}

void loop()
{
  unsigned long current_time = micros();

  if (current_time - last_print_time >= SAMPLE_INTERVAL_MICROS) {
    last_print_time += SAMPLE_INTERVAL_MICROS;

    int sensor_value = analogRead(EMG_INPUT_PIN);
    unsigned long elapsed_ms = (current_time - START_TIME) / 1000;

    Serial.print(sample_no);
    Serial.print(",");
    Serial.print(elapsed_ms);
    Serial.print(",");
    Serial.println(sensor_value);

    sample_no++;
  }
}