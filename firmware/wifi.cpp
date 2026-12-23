#include <SPI.h>
#include <WiFiNINA.h>
#include <WiFiUdp.h>
#include "wifi.h"

static constexpr int MAX_HOST_ATTEMPTS = 5;
static constexpr int MAX_CLIENTS = 4;

static WiFiUDP udp;
struct ClientSlot {
    IPAddress ip; 
    uint16_t port; 
    uint32_t last_seen_ms; 
    bool active;
};

static ClientSlot clients[MAX_CLIENTS];
static uint16_t tx_seq = 0;

#define SPIWIFI_SS 10
#define SPIWIFI_ACK 9  // BUSY
#define ESP32_RESETN 8
#define ESP32_GPIO0 -1 // not connected

static bool start_access_point(const char *ssid, const char *password)
{
    int status = WiFi.beginAP(ssid, password);
    return status == WL_AP_LISTENING;
}

bool start_host_net(const char *ssid, const char *password)
{
    bool accessPointReady = false;
    WiFi.setPins(SPIWIFI_SS, SPIWIFI_ACK, ESP32_RESETN, ESP32_GPIO0, &SPI);
    for (int i = 0; i < MAX_CLIENTS; i++) {
        clients[i].active = false;
    }
    for (int i = 0; i < MAX_HOST_ATTEMPTS; i++)
    {
        if (!accessPointReady)
        {
            accessPointReady = start_access_point(ssid, password);
        }
        if (accessPointReady && udp.begin(UDP_PORT))
        {
            Serial.print("AP started, host IP: ");
            Serial.println(WiFi.localIP());
            return true;
        }
        // arbitrary delay so we dont kill the signal
        delay(500);
    }

    if (!accessPointReady)
    {
        Serial.println("Could not start access point");
    }
    else
    {
        Serial.println("Could not open UDP port");
    }
    return false;
}

void stop_host_network()
{
    udp.stop(); // close socket
    WiFi.end(); // turn off the network, reset radio
    for (int i = 0; i < MAX_CLIENTS; i++) {
        clients[i].active = false;
    }
}

static int find_client(const IPAddress &ip, uint16_t port) {
    for (int i = 0; i < MAX_CLIENTS; i++) {
        if (clients[i].ip == ip && clients[i].port == port && clients[i].active) {
            return i;
        }
    }
    return -1;
}

static void register_client(const IPAddress &ip, uint16_t port) {
    int i = find_client(ip, port);
    if (i < 0) {
        for (int j = 0; j < MAX_CLIENTS; j++) {
            if (!clients[j].active) {
                i = j;
                break;
            }
        }
        if (i < 0) return;
        clients[i].ip = ip;
        clients[i].port = port;
        clients[i].active = true;
    }
    clients[i].last_seen_ms = millis();
}

static void prune_clients(){
    uint32_t now = millis();
    for (int i = 0; i < MAX_CLIENTS; i++) {
        if (now - clients[i].last_seen_ms > CLIENT_TIMEOUT_MS && clients[i].active) {
            clients[i].active = false;
        }
    }
}

void poll_clients() {
    int packet_size;
    while ((packet_size = udp.parsePacket()) > 0) {
        CheckPacket pkt;
        // if packet is malformed
        if (packet_size != static_cast<int>(sizeof(CheckPacket)))
        {
            // consume all of the garbage bytes from this malformed packet
            while (udp.read() >= 0)
            {
            }
            continue;
        }
        udp.read(reinterpret_cast<uint8_t *>(&pkt), sizeof(CheckPacket));
        if (pkt.header.type != PKT_CHECK) {
            continue;
        }
        register_client(udp.remoteIP(), udp.remotePort());
    }
    prune_clients();
}

static bool send_to_all(const uint8_t *data, size_t len) {
    bool sent_any = false;
    for (int i = 0; i < MAX_CLIENTS; i++) {
        if (!clients[i].active) {
            continue;
        }
        if (!udp.beginPacket(clients[i].ip, clients[i].port)) {
            continue;
        }
        udp.write(data, len);
        sent_any |= (udp.endPacket() == 1);
    }
    return sent_any;
}

bool send_prediction(uint8_t gesture_id, uint8_t confidence)
{
    PredictionPacket pkt{{PKT_PREDICT, tx_seq++}, gesture_id, confidence};
    return send_to_all(reinterpret_cast<const uint8_t *>(&pkt), sizeof(pkt));
}

bool send_status(DeviceState state, uint8_t gesture_id, uint8_t countdown, uint8_t error)
{
    StatusPacket pkt{{PKT_STATUS, tx_seq++}, state, gesture_id, countdown, error};
    return send_to_all(reinterpret_cast<const uint8_t *>(&pkt), sizeof(pkt));
}

bool has_clients() {
    for (int i = 0; i < MAX_CLIENTS; i++)
        if (clients[i].active) return true;
    return false;
}