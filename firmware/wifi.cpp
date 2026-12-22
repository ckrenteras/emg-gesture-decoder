#include <SPI.h>
#include <WiFiNINA.h>
#include <WiFiUdp.h>
#include "wifi.h"
#include "secrets.h"
#include "protocol.h"

bool start_access_point(const char *ssid, const char *password)
{
    int status = WiFi.beginAP(ssid, password);
    return status == WL_AP_LISTENING;
}


bool start_host_net(const char *ssid, const char *password, WiFiUDP &udp, uint16_t port)
{
    bool accessPointReady = false;
    for (int i = 0; i < MAX_HOST_ATTEMPTS; i++)
    {
        if (!accessPointReady)
        {
            accessPointReady = start_access_point(ssid, password);
        }
        if (accessPointReady && udp.begin(port))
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

void stop_host_network(WiFiUDP &udp)
{
    udp.stop(); // close socket
    WiFi.end(); // turn off the network, reset radio
}

bool send_host_ptate(WiFiUDP &udp, const PredictionPacket &pkt)
{
    if (!clientConnected)
    {
        return false;
    }

    if (!udp.beginPacket(clientIP, clientPort))
    {
        return false;
    }

    udp.write(reinterpret_cast<const uint8_t *>(&pkt), sizeof(HostPacket));
    return udp.endPacket() == 1;
}
