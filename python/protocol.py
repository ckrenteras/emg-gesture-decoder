import struct
from enum import IntEnum
from typing import NamedTuple


# ====== shared w/ firmware ======
UDP_PORT = 4210
HOST_IP = "192.168.4.1" # update

class PacketType(IntEnum):
    CHECK = 0
    PREDICT = 1
    STATUS = 2

CHECK_INTERVAL_MS = 1000 
CONNECTION_TIMEOUT_S = 2.0

HEADER = struct.Struct('<BH')
PREDICTION = struct.Struct('<BHBB')
STATUS = struct.Struct('<BHBBBB')
CHECK = struct.Struct('<BHB')
assert HEADER.size == 3
assert PREDICTION.size == 5
assert STATUS.size == 7
assert CHECK.size == 4

class DeviceState(IntEnum):
    CALIB_COUNTDOWN = 0
    CALIB_HOLD = 1
    RUNNING = 2
    ERROR = 3

class Prediction(NamedTuple):
    seq: int
    gesture_id: int
    confidence: float

class Status(NamedTuple):
    state: int
    gesture_id: int
    countdown: int
    error: int
    

def make_check():
    return CHECK.pack(PacketType.CHECK, 0, 0) # send 0xFFFF every second

def parse(data):
    """return prediction, staus or none (if unrecognized)"""
    if len(data) < HEADER.size:
        return None
    ptype, seq = HEADER.unpack_from(data)
    if ptype == PacketType.PREDICT and len(data) == PREDICTION.size:
        _, seq, gesture_id, confidence = PREDICTION.unpack(data)
        return Prediction(seq, gesture_id, confidence / 255) # lda returns fracs but it gets sent as a val 0-255 in packet
    if ptype == PacketType.STATUS and len(data) == STATUS.size:
        _, seq, state, gesture_id, countdown, error = STATUS.unpack(data)
        return Status(state, gesture_id, countdown, error)
    return None
