#pragma once
#include <WiFiUdp.h>
#include "protocol.h"

bool start_client_network(const char *ssid, const char *password, WiFiUDP &udp, uint16_t port);
void stop_client_network(WiFiUDP &udp);
bool is_host_timed_out();
bool is_host_connected();
void send_client_check(WiFiUDP &udp);
int poll_packet(WiFiUDP &udp, StatusPacket &status_pkt, PredictionPacket &prediction_pkt);
