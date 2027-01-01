#include <Arduino.h>

unsigned long START_TIME;
unsigned long lastPrintTime = 0;
const unsigned long SAMPLE_INTERVAL_MICROS = 500; // 2 kHz
unsigned long sampleNo = 0;
const int CH1_PIN = A0;
const int CH2_PIN = A1;

void setup()
{
  Serial.begin(115200);
  while (!Serial);

  analogReadResolution(10);

  START_TIME = micros();
  lastPrintTime = START_TIME;

  Serial.println("sample,time_ms,adc1,adc2");
}

void loop()
{
  unsigned long currentTime = micros();

  if (currentTime - lastPrintTime >= SAMPLE_INTERVAL_MICROS) {
    lastPrintTime += SAMPLE_INTERVAL_MICROS;

    int adc1 = analogRead(CH1_PIN); // posterior forearm
    int adc2 = analogRead(CH2_PIN); // anterior forearm
    unsigned long elapsedMs = (currentTime - START_TIME) / 1000;

    Serial.print(sampleNo);
    Serial.print(",");
    Serial.print(elapsedMs);
    Serial.print(",");
    Serial.print(adc1);
    Serial.print(",");
    Serial.println(adc2);

    sampleNo++;
  }
}