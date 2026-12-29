import json
import os
import socket
import tkinter as tk
import time
import protocol
from protocol import Prediction, Status, DeviceState

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models', 'v5')
CLASS_MAPPING_PATH = os.path.join(MODEL_DIR, 'class_mapping.json')

GESTURE_DISPLAY_MAPPING = {
    "rest": "Rest",
    "open_hand": "Open hand",
    "fist": "Fist",
    "three": "Three",
    "chaka": "Chaka",
}

last_packet_time = None

with open(CLASS_MAPPING_PATH) as f:
    class_mapping = json.load(f)

def gesture_name_for(gesture_id):
    gesture = class_mapping.get(str(gesture_id))
    if gesture is None:
        return f"Unknown ({gesture_id})"
    return GESTURE_DISPLAY_MAPPING.get(gesture, gesture)


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("", protocol.UDP_PORT))
    sock.setblocking(False)

    root = tk.Tk()
    root.title("Gesture Display")
    root.geometry("1200x800")
    root.configure(bg="black")
    frame = tk.Frame(root, bg='black')
    frame.place(relx=0.5, rely=0.5, anchor="center")
    main_label = tk.Label(frame, text="Waiting for Teensy...", font=("Helvetica", 90, "bold"),
                          bg="black", fg="white", wraplength=1100, justify="center")
    sub_label = tk.Label(frame, text="", font=("Helvetica", 40, "bold"), bg='black', fg='white')
    main_label.pack()
    sub_label.pack(pady=(20, 0))

    def show(main, sub=""):
        main_label.config(text=main)
        sub_label.config(text=sub)

    def send_check():
        try: 
            sock.sendto(protocol.make_check(), (protocol.HOST_IP, protocol.UDP_PORT))
        except OSError:
            pass # connection not established yet
        root.after(int(protocol.CHECK_INTERVAL_MS), send_check)
    def process_pkt(pkt):
        if (isinstance(pkt, protocol.Status)):
            gesture_name = gesture_name_for(pkt.gesture_id)
            match pkt.state:
                case DeviceState.CALIB_COUNTDOWN: # calib countdown
                    show(f'Next: {gesture_name}', str(pkt.countdown))
                case DeviceState.CALIB_HOLD: # calib hold
                    show(f'Hold: {gesture_name}', 'recording...')
                case DeviceState.RUNNING: 
                    pass # running—should just do to prediction packets at this point
                case DeviceState.ERROR: # error
                    show("Error", f"code {pkt.error}") # error cases to be added
        elif (isinstance(pkt, protocol.Prediction)):
            gesture_name = gesture_name_for(pkt.gesture_id)
            show(gesture_name, "")

    def poll():
        global last_packet_time
        try:
            while True:
                data, _ = sock.recvfrom(256)
                pkt = protocol.parse(data)
                if pkt is  None:
                    continue
                last_packet_time = time.monotonic()
                process_pkt(pkt)
        except BlockingIOError:
            pass
        # lost connection is detected here, on the laptop
        if last_packet_time is not None and time.monotonic() - last_packet_time > protocol.CONNECTION_TIMEOUT_S:
            show("Lost connection", "waiting for the Teensy...")
        root.after(20, poll)

    send_check()
    root.after(20, poll)
    root.mainloop()

if __name__ == "__main__":
    main()
