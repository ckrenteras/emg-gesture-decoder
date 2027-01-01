#pragma once
#include <WiFiUdp.h>
#include "protocol.h"

bool startClientNetwork(const char *ssid, const char *password, WiFiUDP &udp, uint16_t port);
void stopClientNetwork(WiFiUDP &udp);
bool isHostTimedOut();
bool isHostConnected();
void sendClientCheck(WiFiUDP &udp);
int pollPacket(WiFiUDP &udp, StatusPacket &statusPkt, PredictionPacket &predictionPkt);
