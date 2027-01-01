#pragma once
#include <WiFiNINA.h>
#include <WiFiUdp.h>
#include "protocol.h"

bool startHostNet(const char *ssid, const char *password);
void stopHostNetwork();
void pollClients();
bool sendPrediction(uint8_t gestureId, uint8_t confidence);
bool sendStatus(DeviceState state, uint8_t gestureId, uint8_t countdown, uint8_t error);
bool hasClients();

