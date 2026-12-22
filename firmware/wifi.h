#pragma once
#include <WiFiS3.h>
#include <WiFiUdp.h>


static constexpr int MAX_HOST_ATTEMPTS = 5;
bool start_access_point(const char *ssid, const char *password);
bool start_host_net(const char *ssid, const char *password, WiFiUDP &udp, uint16_t port);
void stop_host_network(WiFiUDP &udp);
bool send_host_ptate(WiFiUDP &udp, const PredictionPacket &pkt);

