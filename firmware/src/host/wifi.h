#pragma once
#include <WiFiNINA.h>
#include <WiFiUdp.h>
#include "protocol.h"

bool start_host_net(const char *ssid, const char *password);
void stop_host_network();
void poll_clients();
bool send_prediction(uint8_t gesture_id, uint8_t confidence);
bool send_status(DeviceState state, uint8_t gesture_id, uint8_t countdown, uint8_t error);
bool has_clients();

