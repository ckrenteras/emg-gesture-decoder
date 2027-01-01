#include <WiFiUdp.h>
#include "wifi.h"
#include "protocol.h"
static bool hostConnected = false;
static constexpr int MAX_CLIENT_ATTEMPTS = 5;
uint32_t lastPacketMs = 0;

CheckPacket check {
    .header = {.type = PKT_CHECK, .seq = 0},
    .check = 0xFF
};

/*
 * Given an SSID and password, attempts to join the associated, existing access point.
 * Returns true if the connection is successful, false otherwise. 
 */
static bool joinAccessPoint(const char *ssid, const char *password)
{
    WiFi.begin(ssid, password);
    return WiFi.waitForConnectResult(10000) == WL_CONNECTED;
}

bool startClientNetwork(const char *ssid, const char *password, WiFiUDP &udp, uint16_t port) {
    bool accessPointJoined = false;
    hostConnected = false;
    for (int i = 0; i < MAX_CLIENT_ATTEMPTS; i++) {
        if (!accessPointJoined)
        {
            accessPointJoined = joinAccessPoint(ssid, password);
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

void stopClientNetwork(WiFiUDP &udp)
{
    udp.stop(); // close socket and flush unread packets
    WiFi.disconnect(); // turn off the network and reset radio
    hostConnected = false;
}

int pollPacket(WiFiUDP &udp, StatusPacket &statusPkt, PredictionPacket &predictionPkt) {
    int pktSize = 0;

    while ((pktSize = udp.parsePacket()) > 0) {
        if ((pktSize == static_cast<int>(sizeof(StatusPacket)))) {
            udp.read(reinterpret_cast<uint8_t *>(&statusPkt), sizeof(StatusPacket));
            hostConnected = true;
            lastPacketMs = millis();
            return static_cast<int>(statusPkt.header.type);
        }
        else if ((pktSize == static_cast<int>(sizeof(PredictionPacket)))) {
            udp.read(reinterpret_cast<uint8_t *>(&predictionPkt), sizeof(PredictionPacket));
            hostConnected = true;
            lastPacketMs = millis();
            return static_cast<int>(predictionPkt.header.type);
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


void sendClientCheck(WiFiUDP &udp)
{
    if (!udp.beginPacket(HOST_IP, UDP_PORT))  {
        return;
    }
    udp.write(reinterpret_cast<const uint8_t *>(&check), sizeof(CheckPacket));
    udp.endPacket();
    check.header.seq++;
}


// returns true if the client is connected to the host and false otherwise
bool isHostConnected()
{
    return hostConnected;
}

// returns true if the client has not received a packet from the host within the timeout period and false otherwise. 
bool isHostTimedOut()
{
    return hostConnected && (millis() - lastPacketMs >= HOST_TIMEOUT_MS);
}
