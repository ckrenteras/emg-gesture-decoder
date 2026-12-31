#pragma once
#include <stdint.h>
#include <WiFi.h>

const uint16_t UDP_PORT = 4210;
static constexpr unsigned long CLIENT_TIMEOUT_MS = 3000; //drop client if unresponsive 3s
static constexpr unsigned long HOST_TIMEOUT_MS = 3000;
static constexpr unsigned long CLIENT_CHECK_MS = 1000;
static const char* AP_SSID = "emg_wifi";
static constexpr const char *HOST_IP_STR = "192.168.4.1";
inline const IPAddress HOST_IP(192, 168, 4, 1);

const int THUMB_PIN = 6; 
const int INDEX_PIN = 7; 
const int MIDDLE_PIN = 8; 
const int RING_PIN = 9;
const int PINKIE_PIN = 10;  

enum PacketType : uint8_t {
    PKT_CHECK = 0, // client sends check-in to host ~once per second so we don't drop functioning connections
    PKT_PREDICT = 1,
    PKT_STATUS = 2,
};

struct __attribute__((packed)) PacketHeader {
    uint8_t type;
    uint16_t seq;
}; // 3 Bytes

struct __attribute__((packed)) PredictionPacket {
    PacketHeader header;
    uint8_t gesture_id;
    uint8_t confidence;
};  // 5 Bytes

struct __attribute__((packed)) CheckPacket {
    PacketHeader header;
    uint8_t check;
};  // 4 Bytes


enum DeviceState : uint8_t {
    ST_CALIB_COUNTDOWN = 0,
    ST_CALIB_HOLD = 1,
    ST_RUNNING = 2,
    ST_ERROR = 3,
};

enum ErrorCode : uint8_t {
    ERR_NONE = 0,
};

struct __attribute__((packed)) StatusPacket {
    PacketHeader header;
    uint8_t state;
    uint8_t gesture_id;
    uint8_t countdown;
    uint8_t error;
};  // 7 Bytes

static_assert(sizeof(PacketHeader) == 3, "PacketHeader must be 3 bytes");
static_assert(sizeof(PredictionPacket) == 5, "PredictionPacket must be 5 bytes");
static_assert(sizeof(StatusPacket) == 7, "StatusPacket must be 7 bytes");
static_assert(sizeof(CheckPacket) == 4, "CheckPacket must be 4 bytes");