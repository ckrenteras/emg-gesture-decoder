#include <WiFiUdp.h>
#include "wifi.h"
#include "protocol.h"
static bool host_connected = false;
static constexpr int MAX_CLIENT_ATTEMPTS = 5;
uint32_t last_packet_ms = 0;

CheckPacket check {
    .header = {.type = PKT_CHECK, .seq = 0},
    .check = 0xFF
};

/*
 * Given an SSID and password, attempts to join the associated, existing access point.
 * Returns true if the connection is successful, false otherwise. 
 */
static bool join_access_point(const char *ssid, const char *password)
{
    WiFi.begin(ssid, password);
    return WiFi.waitForConnectResult(10000) == WL_CONNECTED;
}

bool start_client_network(const char *ssid, const char *password, WiFiUDP &udp, uint16_t port) {
    bool accessPointJoined = false;
    host_connected = false;
    for (int i = 0; i < MAX_CLIENT_ATTEMPTS; i++) {
        if (!accessPointJoined)
        {
            accessPointJoined = join_access_point(ssid, password);
        }

        if (accessPointJoined)
        {
            delay(1000); // wait for host to assign an IP address
            if (udp.begin(port))
            {
                Serial.print("Connected to host, client IP: ");
                Serial.println(WiFi.localIP());
                return true;
            }
        }

        delay(500);
    }
    if (!accessPointJoined)
    {
        Serial.println("Could not connect to access point");
    }
    else
    {
        Serial.println("Could not open UDP port");
    }
    return false;
}

void stop_client_network(WiFiUDP &udp)
{
    udp.stop(); // close socket and flush unread packets
    WiFi.disconnect(); // turn off the network and reset radio
    host_connected = false;
}

int poll_packet(WiFiUDP &udp, StatusPacket &status_pkt, PredictionPacket &prediction_pkt) {
    int pkt_size = 0;

    while ((pkt_size = udp.parsePacket()) > 0) {
        if ((pkt_size == static_cast<int>(sizeof(StatusPacket)))) {
            udp.read(reinterpret_cast<uint8_t *>(&status_pkt), sizeof(StatusPacket));
            host_connected = true;
            last_packet_ms = millis();
            return static_cast<int>(status_pkt.header.type);
        }
        else if ((pkt_size == static_cast<int>(sizeof(PredictionPacket)))) {
            udp.read(reinterpret_cast<uint8_t *>(&prediction_pkt), sizeof(PredictionPacket));
            host_connected = true;
            last_packet_ms = millis();
            return static_cast<int>(prediction_pkt.header.type);
        }
        else {
                // consume all of the garbage bytes from this malformed packet
                while (udp.read() >= 0)
                {
                }
            return -1;
        }
    }
    return 0;
}


void send_client_check(WiFiUDP &udp)
{
    if (!udp.beginPacket(HOST_IP, UDP_PORT))  {
        return;
    }
    udp.write(reinterpret_cast<const uint8_t *>(&check), sizeof(CheckPacket));
    udp.endPacket();
    check.header.seq++;
}


// returns true if the client is connected to the host and false otherwise
bool is_host_connected()
{
    return host_connected;
}

// returns true if the client has not received a packet from the host within the timeout period and false otherwise. 
bool is_host_timed_out()
{
    return host_connected && (millis() - last_packet_ms >= HOST_TIMEOUT_MS);
}
